"""
© 2025–2026, Stefan Webb. Some Rights Reserved.

Except where otherwise noted, this work is licensed under a
Creative Commons Attribution-ShareAlike 4.0 International License
https://creativecommons.org/licenses/by-sa/4.0/deed.en

The mlx_audio backend of the STT-batch server, and the server timing the
words of a backend that times none.

The backend's tests replace the model with one that records its calls and
answers as mlx-audio's recognizers do; the server's tests use the stub
backend without word times and an aligner that spreads the words evenly.
No model is loaded: what each real model does is the vetting suite's
business (``vetting/``).
"""

import itertools
import json
import os
import sys
import threading
from types import SimpleNamespace

import numpy as np
import pydantic
import pytest
from test_stt_batch_align import Events, FakeAligner, _info

from named_pipes import models
from named_pipes.app import cli
from named_pipes.stt.pipeline import registry
from named_pipes.stt.pipeline.base import SAMPLE_RATE
from named_pipes.stt_batch import STTBatchConfig, STTBatchServer
from named_pipes.stt_batch import mlx_backend as mb
from named_pipes.stt_batch.backends import (
    BACKENDS,
    Capabilities,
    JobContext,
    Segment,
    TranscribeOptions,
)
from named_pipes.tools.client import ToolClient

sf = pytest.importorskip("soundfile")

_names = itertools.count()

QWEN = "mlx-community/Qwen3-ASR-0.6B-4bit"
COHERE = "mlx-community/cohere-transcribe-2.0-6bit"
GRANITE = "moonbox-dev/granite-speech-5.0-2b-MLX"
VIBEVOICE = "mlx-community/VibeVoice-ASR-4bit"


class _Ctx(JobContext):
    """Records every call, in order."""

    def __init__(self):
        self.cancel_event = threading.Event()
        self.calls: list[tuple] = []

    def progress(self, done_s, total_s):
        self.calls.append(("progress", done_s, total_s))

    def segment(self, seg: Segment):
        self.calls.append(("segment", seg))

    def failed(self, start, end, message):
        self.calls.append(("failed", start, end, message))

    def language(self, code):
        self.calls.append(("language", code))

    def segments(self) -> list[Segment]:
        return [c[1] for c in self.calls if c[0] == "segment"]


def _tone(seconds: float) -> np.ndarray:
    t = np.arange(int(seconds * SAMPLE_RATE)) / SAMPLE_RATE
    return (0.3 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)


def _silence(seconds: float) -> np.ndarray:
    return np.zeros(int(seconds * SAMPLE_RATE), np.float32)


#: Speech, a long pause, speech: two pieces with speech when cut at 2 s.
SIGNAL = np.concatenate([_tone(1.5), _silence(3.0), _tone(1.5), _silence(0.5)])


class _Model:
    """Stands in for an mlx-audio recognizer: ``generate`` answers *out*."""

    def __init__(self, out, **attrs):
        self._out = out
        self.calls: list[dict] = []
        for name, value in attrs.items():
            setattr(self, name, value)

    def generate(self, samples, **kwargs):
        self.calls.append({"seconds": len(samples) / SAMPLE_RATE, **kwargs})
        out = self._out
        return out(len(self.calls)) if callable(out) else out


def _backend(model_id: str, model, **options) -> mb.MLXAudioBackend:
    """The backend for *model_id*, loaded with *model* and the energy VAD."""
    backend = mb.MLXAudioBackend(model_id, {"vad": "energy", **options})
    backend._m = model
    backend._mx = SimpleNamespace(clear_cache=lambda: None)
    backend._vad = registry.build("vad", "energy")
    backend._vad.load()
    return backend


def _transcribe(backend, audio=SIGNAL, **options) -> _Ctx:
    ctx = _Ctx()
    backend.transcribe(
        audio, len(audio) / SAMPLE_RATE, TranscribeOptions(**options), ctx
    )
    return ctx


# ---------------------------------------------------------------------------
# The families: what each model is given and what is made of its answer
# ---------------------------------------------------------------------------


def test_a_model_is_placed_in_its_family_by_its_name():
    for model_id, family, word_times in (
        (QWEN, "qwen3-asr", False),
        (COHERE, "cohere-transcribe", True),
        (GRANITE, "granite-speech", False),
        (VIBEVOICE, "vibevoice-asr", False),
        ("someone/some-other-asr", "generic", False),
    ):
        backend = mb.MLXAudioBackend(model_id, {})
        assert backend.family.name == family
        assert backend.capabilities.word_times is word_times
    assert mb.MLXAudioBackend(COHERE, {}).languages == mb._COHERE_LANGUAGES
    assert mb.MLXAudioBackend(QWEN, {}).capabilities.language_detection
    assert BACKENDS["mlx_audio"] is mb.MLXAudioBackend


def test_qwen3_asr_gives_text_and_the_language_it_detected():
    model = _Model(SimpleNamespace(text=" Hello there. ", language=["English"]))
    backend = _backend(QWEN, model, max_piece_s=2)
    ctx = _transcribe(backend, vocabulary=["Ada"])
    segments = ctx.segments()
    # One call, and one segment, per piece with speech; silent pieces are skipped.
    assert len(model.calls) >= 2
    assert [s.text for s in segments] == ["Hello there."] * len(model.calls)
    assert sum(c["seconds"] for c in model.calls) < len(SIGNAL) / SAMPLE_RATE
    # No word times: the server's aligner will add them.
    assert all(s.words == [] for s in segments)
    assert all(s.language == "en" for s in segments)
    assert [c for c in ctx.calls if c[0] == "language"] == [("language", "en")]
    assert model.calls[0]["language"] is None  # detected, not told
    assert model.calls[0]["hotwords"] == ["Ada"]
    # Each segment covers its piece, in file time.
    assert segments[0].start == 0.0 and segments[1].start > segments[0].end


def test_a_language_the_client_gave_is_passed_on_and_kept():
    model = _Model(SimpleNamespace(text="Bonjour.", language=["French"]))
    ctx = _transcribe(_backend(QWEN, model), language="fr")
    assert model.calls[0]["language"] == "fr"
    assert ctx.segments()[0].language == "fr"


def test_cohere_transcribe_times_its_own_words_and_is_cut_into_sentences():
    words = [
        {"word": "Hello", "text": "Hello", "start": 0.1, "end": 0.4},
        {"word": "there.", "text": "there.", "start": 0.4, "end": 0.8},
        {"word": "Bye", "text": "Bye", "start": 1.0, "end": 1.2},
        {"word": "now.", "text": "now.", "start": 1.2, "end": 1.4},
    ]
    out = SimpleNamespace(
        text="Hello there. Bye now.",
        language="en",
        segments=[
            {"text": "Hello there. Bye now.", "start": 0.1, "end": 1.4, "words": words}
        ],
    )
    model = _Model(out)
    ctx = _transcribe(_backend(COHERE, model), audio=_tone(1.5))
    assert model.calls[0]["word_timestamps"] is True
    assert model.calls[0]["language"] == "en"  # it detects none: English unless told
    assert model.calls[0]["sample_rate"] == SAMPLE_RATE
    segments = ctx.segments()
    assert [s.text for s in segments] == ["Hello there.", "Bye now."]
    assert [(w.word, w.start, w.end) for w in segments[0].words] == [
        ("Hello", 0.1, 0.4),
        ("there.", 0.4, 0.8),
    ]
    assert (segments[1].start, segments[1].end) == (1.0, 1.4)


def test_granite_is_told_the_spoken_language_not_a_target_to_translate_to():
    model = _Model(SimpleNamespace(text="Guten Tag.", segments=[]), is_plus=False)
    ctx = _transcribe(_backend(GRANITE, model), audio=_tone(1.5), language="de")
    call = model.calls[0]
    assert call["source_language"] == "de" and "language" not in call
    assert call["punctuate"] is True and call["word_timestamps"] is False
    assert ctx.segments()[0].words == []


def test_vibevoice_segments_keep_their_times_and_lose_their_speakers():
    out = SimpleNamespace(
        text="",
        segments=[
            {"start": "0.2", "end": 0.9, "speaker_id": 0, "text": "Hello."},
            {"start": 0.9, "end": 1.0, "speaker_id": None, "text": "[Silence]"},
            {"start": 1.0, "end": 1.4, "speaker_id": 1, "text": "Hi."},
            {
                "start": 1.5,
                "end": 1.2,
                "speaker_id": 1,
                "text": "ends before it starts",
            },
            {"speaker_id": 1, "text": "no times"},
        ],
    )
    model = _Model(out)
    ctx = _transcribe(_backend(VIBEVOICE, model), audio=_tone(1.5))
    assert model.calls[0]["sampling_rate"] == SAMPLE_RATE
    segments = ctx.segments()
    assert [(s.text, s.start, s.end) for s in segments] == [
        ("Hello.", 0.2, 0.9),
        ("Hi.", 1.0, 1.4),
    ]
    # A marker of what is not speech, such as [Silence], is not transcript.
    assert not any("[" in s.text for s in segments)
    # Its speaker numbers start afresh in every piece: they are not used.
    assert all(s.speaker is None and s.words == [] for s in segments)


def test_times_stay_inside_the_piece_and_in_order():
    out = SimpleNamespace(
        text="",
        segments=[
            {"start": -1.0, "end": 0.5, "text": "early"},
            {"start": 0.2, "end": 99.0, "text": "late"},
        ],
    )
    segments = _transcribe(
        _backend(VIBEVOICE, _Model(out)), audio=_tone(1.5)
    ).segments()
    assert [(s.start, s.end) for s in segments] == [(0.0, 0.5), (0.2, 1.5)]


def test_a_piece_the_model_fails_on_is_reported_and_the_job_goes_on():
    def out(call):
        if call == 1:
            raise RuntimeError("out of memory")
        return SimpleNamespace(text="Second piece.", language=None)

    ctx = _transcribe(_backend(QWEN, _Model(out), max_piece_s=2))
    failed = [c for c in ctx.calls if c[0] == "failed"]
    assert len(failed) == 1 and failed[0][3] == "out of memory"
    assert [s.text for s in ctx.segments()] == ["Second piece."] * (len(ctx.segments()))
    assert len(ctx.segments()) >= 1
    assert ctx.calls[-1][0] == "progress"


def test_a_vocabulary_is_given_only_to_a_model_that_takes_one():
    model = _Model(SimpleNamespace(text="Hi.", language="en", segments=[]))
    _transcribe(_backend(COHERE, model), audio=_tone(1.5), vocabulary=["Ada"])
    assert "hotwords" not in model.calls[0]


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------


@pytest.fixture
def mlx(monkeypatch):
    """Stand-ins for mlx and mlx-audio. ``mlx.loaded``: what was asked for."""
    fake = SimpleNamespace(loaded=[], model=_Model(SimpleNamespace(text="")))

    def load(source, **kwargs):
        fake.loaded.append((source, kwargs))
        return fake.model

    core = SimpleNamespace(clear_cache=lambda: None)
    monkeypatch.setitem(sys.modules, "mlx", SimpleNamespace(core=core))
    monkeypatch.setitem(sys.modules, "mlx.core", core)
    monkeypatch.setitem(sys.modules, "mlx_audio", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "mlx_audio.stt", SimpleNamespace(load=load))
    monkeypatch.setattr(mb.sys, "platform", "darwin")
    monkeypatch.setattr(mb.platform, "machine", lambda: "arm64")
    return fake


def test_a_listed_model_is_loaded_at_its_pinned_revision(mlx):
    backend = mb.MLXAudioBackend(QWEN, {"vad": "energy"})
    backend.load()
    assert mlx.loaded == [(QWEN, {"revision": models.revision_of(QWEN)})]
    other = mb.MLXAudioBackend("someone/some-other-asr", {"vad": "energy"})
    other.load()
    assert mlx.loaded[-1] == ("someone/some-other-asr", {})


def test_a_streaming_recognizer_is_refused_when_it_is_loaded(mlx):
    mlx.model = _Model(SimpleNamespace(text=""), create_streaming_session=lambda: None)
    backend = mb.MLXAudioBackend("someone/a-streaming-asr", {"vad": "energy"})
    with pytest.raises(RuntimeError, match="streaming recognizer"):
        backend.load()


def test_a_build_is_fetched_alone_and_loaded_from_its_folder(
    mlx, monkeypatch, tmp_path
):
    fetched = []

    def snapshot_download(repo, allow_patterns=None, revision=None):
        fetched.append((repo, allow_patterns, revision))
        (tmp_path / "4bit").mkdir(exist_ok=True)
        (tmp_path / "4bit" / "config.json").write_text("{}")
        return str(tmp_path)

    monkeypatch.setitem(
        sys.modules,
        "huggingface_hub",
        SimpleNamespace(snapshot_download=snapshot_download),
    )
    backend = mb.MLXAudioBackend(GRANITE, {"vad": "energy", "build": "4bit"})
    backend.load()
    assert fetched == [(GRANITE, ["4bit/*"], models.revision_of(GRANITE))]
    assert mlx.loaded == [(str(tmp_path / "4bit"), {})]
    missing = mb.MLXAudioBackend(GRANITE, {"vad": "energy", "build": "2bit"})
    with pytest.raises(FileNotFoundError, match="no build '2bit'"):
        missing.load()


def test_the_family_is_settled_by_the_model_that_was_loaded(mlx):
    class Model(_Model):
        pass

    Model.__module__ = "mlx_audio.stt.models.cohere_asr_v2.cohere_asr_v2"
    mlx.model = Model(SimpleNamespace(text=""))
    backend = mb.MLXAudioBackend("someone/renamed-model", {"vad": "energy"})
    assert backend.family.name == "generic"
    backend.load()
    assert backend.family.name == "cohere-transcribe"
    assert backend.capabilities.word_times is True


def test_the_backend_needs_apple_silicon(monkeypatch):
    monkeypatch.setattr(mb.sys, "platform", "linux")
    with pytest.raises(RuntimeError, match="Apple silicon"):
        mb.MLXAudioBackend(QWEN, {}).load()


# ---------------------------------------------------------------------------
# The config: which models, which build, no streaming models
# ---------------------------------------------------------------------------


def refused(make) -> str:
    with pytest.raises(pydantic.ValidationError) as info:
        make()
    return str(info.value)


def test_cohere_transcribe_is_the_servers_default_on_macos(monkeypatch):
    monkeypatch.setattr(sys, "platform", "darwin")
    config = STTBatchConfig()
    assert config.backend == "mlx_audio" and config.model is None
    assert config.registry_entries()["model"].alias == "cohere-transcribe-2-6bit"
    assert mb.MLXAudioBackend(None, {}).model == COHERE
    # ... and the first stt-batch model the registry lists.
    assert models.entries("stt-batch", "model")[0].alias == "cohere-transcribe-2-6bit"
    monkeypatch.setattr(sys, "platform", "linux")
    assert STTBatchConfig().backend == "stub"


def test_the_backends_default_and_its_listed_models():
    config = STTBatchConfig(backend="mlx_audio")
    assert config.registry_entries()["model"].alias == "cohere-transcribe-2-6bit"
    by_alias = STTBatchConfig(backend="mlx_audio", model="qwen3-asr-0.6b")
    assert by_alias.model == QWEN
    assert "backend mlx_audio" in refused(
        lambda: STTBatchConfig(backend="mlx_audio", model="someone/other-asr")
    )
    # Each model is its backend's: Parakeet does not load Qwen3-ASR.
    refused(lambda: STTBatchConfig(backend="parakeet", model="qwen3-asr-0.6b"))


def test_only_the_listed_build_of_a_repository_is_loaded():
    config = STTBatchConfig(backend="mlx_audio", model="granite-speech-5-2b-4bit")
    assert config.model == GRANITE
    # The backend is told the folder, so only that folder is fetched.
    assert config.backend_options() == {"build": "4bit"}
    assert config.registry_entries()["model"].alias == "granite-speech-5-2b-4bit"
    # By repository, it is the same entry.
    by_repo = STTBatchConfig(backend="mlx_audio", model=GRANITE)
    assert by_repo.backend_options() == {"build": "4bit"}
    # The repository's other builds are not listed.
    for build in ("6bit", "8bit", "bf16", "fp16"):
        message = refused(
            lambda build=build: STTBatchConfig(
                backend="mlx_audio", model=GRANITE, backend_kwargs={"build": build}
            )
        )
        assert f"no build {build!r}" in message
    unlisted = STTBatchConfig(
        backend="mlx_audio",
        model=GRANITE,
        backend_kwargs={"build": "8bit"},
        allow_unvetted=True,
    )
    assert unlisted.registry_entries()["model"] is None
    assert unlisted.backend_options() == {"build": "8bit"}


def test_a_streaming_recognizer_is_refused_whatever_is_allowed():
    for model in (
        "mlx-community/Voxtral-Mini-4B-Realtime-6bit",
        "nvidia/nemotron-speech-streaming-en-0.6b",
    ):
        message = refused(
            lambda model=model: STTBatchConfig(
                backend="mlx_audio", model=model, allow_unvetted=True
            )
        )
        assert "streaming recognizer" in message and "offline models only" in message
    # Offline weights that the streaming server also runs, in chunks, are fine.
    STTBatchConfig(backend="parakeet", model="mlx-community/parakeet-tdt-0.6b-v3")


def test_a_build_is_installed_only_when_its_own_folder_is_there(tmp_path, monkeypatch):
    from named_pipes import installed as on_disk

    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path))
    entry = models.get("stt-batch", "model", "granite-speech-5-2b-4bit")
    snapshot = (
        tmp_path
        / "models--moonbox-dev--granite-speech-5.0-2b-MLX"
        / "snapshots"
        / entry.revision
    )
    # The repository is cached at the pinned revision, but with another build.
    (snapshot / "8bit").mkdir(parents=True)
    (snapshot / "8bit" / "model.safetensors").write_bytes(b"12345678")
    assert on_disk.installed(entry).state == "no"
    (snapshot / "4bit").mkdir()
    (snapshot / "4bit" / "model.safetensors").write_bytes(b"1234")
    here = on_disk.installed(entry)
    assert (here.state, here.size) == ("yes", 4)  # its own folder alone is counted


# ---------------------------------------------------------------------------
# The server times the words of a backend that times none
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def no_ffmpeg(monkeypatch):
    """Read WAV files with soundfile, so these tests never need ffmpeg."""
    monkeypatch.setattr("named_pipes.stt_batch.decode.find_ffmpeg", lambda: None)


@pytest.fixture
def talk(tmp_path):
    """A 7 s WAV file of quiet noise at 16 kHz."""
    path = tmp_path / "talk.wav"
    rng = np.random.default_rng(0)
    sf.write(path, (rng.standard_normal(7 * 16000) * 0.01).astype(np.float32), 16000)
    return str(path)


@pytest.fixture
def wordless(tmp_path, monkeypatch):
    """``wordless(aligner, info, **backend_kwargs)``: a server whose stub
    backend sends its four segments without word times."""
    pipes = tmp_path / "pipes"
    pipes.mkdir()
    monkeypatch.setenv("NAMED_PIPES_DIR", str(pipes))
    servers: list[STTBatchServer] = []

    def make(aligner=None, info=None, diarizer="pyannote", **backend_kwargs):
        capabilities = {"word_times": False, **backend_kwargs.pop("capabilities", {})}
        config = STTBatchConfig(
            name=f"t{os.getpid()}mlxa{next(_names)}",
            backend="stub",
            diarizer=diarizer,
            backend_kwargs={"capabilities": capabilities, **backend_kwargs},
            verbose=False,
        )
        server = STTBatchServer(
            config,
            aligner_factory=None if aligner is None else aligner.factory,
            aligner_info=info,
        )
        servers.append(server)
        server.listen()
        assert server.wait_until_ready(5)
        return server

    yield make
    for server in servers:
        server.close()


def _run(server, timeout: float = 5, **fields) -> tuple[dict, list[dict]]:
    """Run one transcribe job to its end: its last event and all its events."""
    with ToolClient(server.name) as client:
        events = Events(client)
        queued = client.request("transcribe", **fields)
        assert queued is not None and queued["event"] == "job_queued", queued
        end = events.end(queued["job_id"], timeout)
    server.wait_idle(5)
    return end, events.of(queued["job_id"])


def _doc(done: dict) -> dict:
    with open(done["files"]["json"], encoding="utf-8") as f:
        return json.load(f)


def test_the_aligner_times_every_word_of_a_wordless_backend(wordless, talk):
    aligner = FakeAligner()
    server = wordless(aligner, _info())
    done, events = _run(server, path=talk, language="en")
    assert done["event"] == "job_done", done
    doc = _doc(done)
    assert [s["text"] for s in doc["segments"]] == [
        "Hello and welcome.",
        "Thanks for having me.",
        "Shall we begin?",
        "Yes, let's start.",
    ]
    for seg in doc["segments"]:
        assert [w["word"] for w in seg["words"]] == seg["text"].split()
        assert seg["start"] == seg["words"][0]["start"]
        assert all(
            seg["start"] <= w["start"] <= w["end"] <= seg["end"] for w in seg["words"]
        )
        assert all(w["confidence"] is None for w in seg["words"])
    # One aligner call per segment, each over that segment's stretch of audio.
    assert [text for _, text in aligner.calls] == [s["text"] for s in doc["segments"]]
    assert [n / 16000 for n, _ in aligner.calls] == pytest.approx([1.4, 1.3, 1.3, 1.3])
    # One aligner process for the job, told the language, and stopped.
    assert aligner.languages == ["en"] and aligner.stops == 1
    assert sum(m["event"] == "segment" for m in events) == 4
    assert sorted(done["files"]) == ["json", "premiere", "srt", "txt", "vtt"]


def test_a_backend_that_times_its_words_never_starts_the_aligner(wordless, talk):
    aligner = FakeAligner()
    server = wordless(aligner, _info(), capabilities={"word_times": True})
    done, _ = _run(server, path=talk)
    assert done["event"] == "job_done", done
    assert aligner.calls == [] and aligner.languages == [] and aligner.stops == 0


def test_a_segment_the_aligner_fails_on_is_a_failed_span(wordless, talk):
    server = wordless(FakeAligner(fail_on=(1,)), _info())
    done, _ = _run(server, path=talk)
    assert done["event"] == "job_done", done
    doc = _doc(done)
    assert [s["text"] for s in doc["segments"]] == [
        "Hello and welcome.",
        "Shall we begin?",
        "Yes, let's start.",
    ]
    assert len(done["result"]["failed"]) == 1
    failed = done["result"]["failed"][0]
    assert failed["start"] == pytest.approx(1.6)
    assert "the words could not be timed" in failed["message"]


def test_the_job_fails_when_no_segment_can_be_timed(wordless, talk):
    server = wordless(FakeAligner(fail_on="all"), _info())
    done, _ = _run(server, path=talk)
    assert done["event"] == "error"
    assert "the words could not be timed" in done["message"]


def test_a_segment_longer_than_the_aligner_takes_is_a_failed_span(wordless, talk):
    aligner = FakeAligner()
    server = wordless(aligner, _info(max_audio_s=1.35))
    done, _ = _run(server, path=talk)
    assert done["event"] == "job_done", done
    # The first segment is 1.4 s; the others, 1.3 s, fit.
    assert len(done["result"]["failed"]) == 1
    assert (
        "more than aligner 'fake' takes at once"
        in done["result"]["failed"][0]["message"]
    )
    assert len(aligner.calls) == 3


def test_speakers_are_given_after_the_words_are_timed(wordless, talk):
    # The stub diarizer's turns are the stub backend's four, two speakers
    # taking turns; speakers are assigned word by word, so the words must
    # have their times by then.
    server = wordless(
        FakeAligner(), _info(), diarizer="stub", capabilities={"diarization": False}
    )
    done, _ = _run(server, timeout=20, path=talk, diarize=True)
    assert done["event"] == "job_done", done
    doc = _doc(done)
    assert [s["speaker"] for s in doc["segments"]] == ["S1", "S2", "S1", "S2"]
    assert doc["segments"][0]["text"] == "Hello and welcome."


def test_a_missing_aligner_package_refuses_the_request(wordless, talk):
    server = wordless(FakeAligner(), _info(requires=("no-such-package-xyz",)))
    with ToolClient(server.name) as client:
        answer = client.request("transcribe", path=talk)
    assert answer["event"] == "error"
    assert "does not time words" in answer["message"]
    assert "pip install no-such-package-xyz" in answer["message"]


def test_a_language_the_aligner_lacks_refuses_the_request(wordless, talk):
    server = wordless(FakeAligner(), _info(languages=("en", "fr")))
    with ToolClient(server.name) as client:
        answer = client.request("transcribe", path=talk, language="de")
        assert answer["event"] == "error"
        assert "aligner 'fake' does not support language 'de'" in answer["message"]
        assert client.request("transcribe", path=talk, language="fr")["event"] == (
            "job_queued"
        )
    server.wait_idle(5)


def test_list_components_reports_the_loaded_backends_own_capabilities(wordless):
    server = wordless(FakeAligner(), _info())
    with ToolClient(server.name) as client:
        backends = client.request("list_components")["components"]["backend"]
    assert backends["stub"]["capabilities"]["word_times"] is False
    assert backends["parakeet"]["capabilities"]["word_times"] is True
    assert backends["mlx_audio"]["capabilities"] == {
        **Capabilities(word_times=False).__dict__
    }


# ---------------------------------------------------------------------------
# cpipe
# ---------------------------------------------------------------------------


def test_cpipe_picks_the_backend_of_a_listed_model(tmp_path, monkeypatch):
    monkeypatch.setenv("NAMED_PIPES_DIR", str(tmp_path))
    made = {}

    class Server:
        def __init__(self, config):
            made["config"] = config

    monkeypatch.setattr("named_pipes.stt_batch.STTBatchServer", Server)
    common = {
        "verbose": False,
        "align": False,
        "tts_model": None,
        "tts_voice": None,
        "isolate": False,
        "no_speakers": False,
        "stt_overrides": None,
        "chat_overrides": None,
        "amt_backend": None,
    }
    cli._make_server("stt-batch", **common, stt_batch_model="cohere-transcribe-2-6bit")
    assert (made["config"].backend, made["config"].model) == ("mlx_audio", COHERE)
    cli._make_server(
        "stt-batch",
        **common,
        stt_batch_model="parakeet-v2",
        stt_batch_overrides={"aligner": "mms", "out_dir": "/abs/captions"},
    )
    config = made["config"]
    assert (config.backend, config.aligner, config.out_dir) == (
        "parakeet",
        "mms",
        "/abs/captions",
    )
