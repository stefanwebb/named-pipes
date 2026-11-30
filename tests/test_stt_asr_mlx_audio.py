"""Tests for the generic mlx-audio streaming adapter (``asr:nemotron-*``,
``asr:voxtral-mlx-audio``).

The first group drives the adapter with fake sessions (no MLX needed) to pin
down the stepping/stopping rules, tag stripping and EOS handling. The second
group runs real weights and skips unless mlx-audio is installed, the model is
already in the Hugging Face cache, and macOS ``say`` is available.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
import types

import numpy as np
import pytest
from _stt_timing_helpers import check_timings

from named_pipes.stt.asr._timing import CharTimeline, align_text, shift, slice_from
from named_pipes.stt.asr.mlx_audio import MLXAudioStreamingASR
from named_pipes.stt.pipeline import TokenTiming

# ---------------------------------------------------------------------------
# Fakes
# ---------------------------------------------------------------------------


class FakeNemotronStreamingSession:
    """Mimics NemotronStreamingSession's queues: one 160 ms chunk per step,
    one text piece per chunk, blanks for silence; budget-limited decode."""

    input_sample_rate = 16000
    CHUNK = 2560

    def __init__(self, script, **kwargs):
        self.kwargs = kwargs
        self.script = list(script)
        self.reset()

    def reset(self):
        self._audio = []
        self._encoded = []
        self._buf = np.zeros(0, np.float32)
        self._closed = False
        self._done = False
        self._chunks = 0
        self.steps = 0

    @property
    def done(self):
        return self._done

    def feed(self, samples):
        assert not self._closed
        self._audio.append(np.asarray(samples, np.float32))

    def close(self):
        self._closed = True

    def step(self, *, max_decode_tokens=4):
        self.steps += 1
        if not self._encoded and self._audio:
            self._buf = np.concatenate([self._buf, *self._audio])
            self._audio = []
            while self._buf.size >= self.CHUNK:
                self._buf = self._buf[self.CHUNK :]
                piece = (
                    self.script[self._chunks] if self._chunks < len(self.script) else ""
                )
                self._encoded.append(piece)
                self._chunks += 1
            # Like the real session, ingest moves only one chunk's worth per
            # step; re-queue the surplus to force several steps.
            if len(self._encoded) > 1:
                surplus = len(self._encoded) - 1
                self._buf = np.concatenate(
                    [np.zeros(surplus * self.CHUNK, np.float32), self._buf]
                )
                self._encoded = self._encoded[:1]
                self._chunks -= surplus
                self._audio = [self._buf]
                self._buf = np.zeros(0, np.float32)
        out = []
        while self._encoded:
            out.append(self._encoded.pop(0))
        if self._closed and not self._audio and not self._encoded:
            if self._buf.size:
                out.append("<tail>")
                self._buf = np.zeros(0, np.float32)
            self._done = True
        return [o for o in out if o]


class FakeModel:
    def __init__(self, script, session_cls=FakeNemotronStreamingSession):
        self.script = script
        self.session_cls = session_cls
        self.created = 0

    def create_streaming_session(self, *, transcription_delay_ms=None, language=None):
        self.created += 1
        return self.session_cls(
            self.script,
            transcription_delay_ms=transcription_delay_ms,
            language=language,
        )


@pytest.fixture
def fake_mlx_audio(monkeypatch):
    holder = {}

    def install(model):
        pkg = types.ModuleType("mlx_audio")
        stt = types.ModuleType("mlx_audio.stt")
        stt.load = lambda path, **kw: model
        pkg.stt = stt
        monkeypatch.setitem(sys.modules, "mlx_audio", pkg)
        monkeypatch.setitem(sys.modules, "mlx_audio.stt", stt)
        holder["model"] = model
        return model

    return install


def text_of(updates):
    return "".join(u.delta for u in updates)


# ---------------------------------------------------------------------------
# Adapter logic (no weights)
# ---------------------------------------------------------------------------


def test_accept_drains_all_complete_chunks(fake_mlx_audio):
    model = fake_mlx_audio(FakeModel(["<en-US>", "Hello", " world", "", " again"]))
    asr = MLXAudioStreamingASR("fake", transcription_delay_ms=160, language="en-US")
    asr.load()
    assert asr._kind == "nemotron"
    assert asr.latency_ms == 160
    s = asr._session
    assert s.kwargs == {"transcription_delay_ms": 160, "language": "en-US"}

    # 4 chunks in one accept: needs several steps, all must be drained now.
    ups = asr.accept(np.zeros(4 * 2560, np.float32))
    assert text_of(ups) == "Hello world"  # tag stripped, no leading space
    assert not s._audio and not s._encoded
    # Less than a chunk: no text, no spinning.
    steps = s.steps
    assert asr.accept(np.zeros(100, np.float32)) == []
    assert s.steps - steps <= 2
    ups = asr.accept(np.zeros(2560, np.float32))
    assert text_of(ups) == " again"
    ups = asr.flush()
    assert text_of(ups) == "<tail>"
    assert s.done

    # Session reused across utterances via reset().
    asr.reset()
    assert model.created == 1
    assert not asr._session.done


class FakeVoxtralStreamingSession(FakeNemotronStreamingSession):
    """Ends itself (EOS) after the scripted text runs out."""

    def _n_adapter(self):  # marks the voxtral code path
        return 0

    def step(self, *, max_decode_tokens=4):
        out = super().step(max_decode_tokens=max_decode_tokens)
        if self._chunks >= len(self.script):
            self._done = True
        return out


def test_mid_stream_eos_sets_eou_and_continues(fake_mlx_audio, monkeypatch):
    model = fake_mlx_audio(FakeModel([" Hi", " there"], FakeVoxtralStreamingSession))
    asr = MLXAudioStreamingASR("fake")
    monkeypatch.setattr(asr, "_has_pending_work", lambda s: None)  # generic rule
    asr.load()
    assert asr.emits_eou
    ups = asr.accept(np.zeros(2 * 2560, np.float32))
    assert text_of(ups) == "Hi there"
    assert ups[-1].eou
    # More audio after EOS: a fresh session continues the utterance text.
    ups = asr.accept(np.zeros(2560, np.float32))
    assert model.created == 2
    assert text_of(ups) == " Hi"


def test_tag_split_across_deltas(fake_mlx_audio):
    fake_mlx_audio(FakeModel(["<en", "-US>", " Bonjour"]))
    asr = MLXAudioStreamingASR("fake")
    asr.load()
    ups = asr.accept(np.zeros(3 * 2560, np.float32))
    assert text_of(ups) == "Bonjour"


def test_whitespace_collapsed_and_trailing_space_held(fake_mlx_audio):
    fake_mlx_audio(FakeModel(["The dog. ", " Please", " book. ", ""]))
    asr = MLXAudioStreamingASR("fake")
    asr.load()
    ups = asr.accept(np.zeros(4 * 2560, np.float32))
    ups += asr.flush()
    assert text_of(ups) == "The dog. Please book."


def test_unknown_session_options_are_dropped(fake_mlx_audio):
    fake_mlx_audio(FakeModel(["x"]))
    asr = MLXAudioStreamingASR("fake", transcription_delay_ms=80, max_tokens=99)
    asr.load()
    assert "max_tokens" not in asr._session.kwargs


# ---------------------------------------------------------------------------
# Token timings (no weights)
# ---------------------------------------------------------------------------


def test_char_timeline_maps_cleaned_text_to_source_tokens():
    tl = CharTimeline()
    for i, tok in enumerate(["<en-US>", " The", " qu", "ick", " ", " fox"]):
        tl.push(tok, i * 0.1, i * 0.1 + 0.08)
    tl.drop(7)  # "<en-US>" stripped by the adapter
    got = tl.take("The quick")
    assert [t.text for t in got] == ["The", " qu", "ick"]
    assert got[0].start == pytest.approx(0.1)
    rest = tl.take(" fox")  # the blank token " " carries no characters
    assert rest == [TokenTiming(" fox", 0.5, 0.58)]
    # Running dry reuses the last time instead of failing.
    assert tl.take("!") == [TokenTiming("!", 0.5, 0.58)]


def test_align_text_and_slice_from():
    toks = [(" Hello", 0.0, 0.2), (" wor", 0.3, 0.4), ("ld.", 0.4, 0.5)]
    got = align_text("Hello  world.", toks)
    assert "".join(t.text for t in got) == "Hello  world."
    assert [t.text for t in got] == ["Hello", "  wor", "ld."]
    assert slice_from(got, 5) == got[1:]
    assert slice_from(got, 9) == [TokenTiming("r", 0.3, 0.4), got[2]]
    assert shift(0.1, -0.3) == 0.0 and shift(2.0, 0.0, hi=1.5) == 1.5


def test_timed_tokens_follow_tag_stripping_and_whitespace(fake_mlx_audio):
    """Timings track the adapter's text cleaning exactly."""
    fake_mlx_audio(FakeModel(["<en-US>", " The dog. ", " Please", "", " book. "]))
    asr = MLXAudioStreamingASR("fake")
    asr.load()
    assert not asr.emits_timings  # fake session: no joint to tap
    asr.emits_timings = True  # drive the timed path with scripted times
    t = iter(range(100))

    def step_tokens(s, budget):
        k = next(t)
        return [
            (d, k * 0.08, k * 0.08 + 0.08) for d in s.step(max_decode_tokens=budget)
        ]

    asr._step_tokens = step_tokens
    ups = asr.accept(np.zeros(5 * 2560, np.float32)) + asr.flush()
    text, timings = check_timings(ups, audio_s=10.0)
    assert text == "The dog. Please book."
    assert timings[0].text == "The" and timings[0].start > 0  # tag's step dropped


# ---------------------------------------------------------------------------
# Real weights
# ---------------------------------------------------------------------------

SENTENCE = (
    "The quick brown fox jumps over the lazy dog. Please book a table for two at seven."
)


def _cached(repo: str, filename: str = "config.json") -> bool:
    try:
        from huggingface_hub import try_to_load_from_cache
    except ImportError:
        return False
    hit = try_to_load_from_cache(repo, filename)
    return isinstance(hit, str)


@pytest.fixture(scope="module")
def speech_wav(tmp_path_factory):
    if shutil.which("say") is None:
        pytest.skip("macOS `say` not available")
    path = tmp_path_factory.mktemp("speech") / "fox.wav"
    subprocess.run(
        [
            "say",
            "-o",
            str(path),
            "--file-format=WAVE",
            "--data-format=LEI16@16000",
            SENTENCE,
        ],
        check=True,
    )
    return path


def _words(text: str) -> set[str]:
    return {w.strip(".,!?").lower() for w in text.split()}


REAL = [
    ("nemotron-en", "nvidia/nemotron-speech-streaming-en-0.6b"),
    ("nemotron-3.5", "mlx-community/nemotron-3.5-asr-streaming-0.6b-8bit"),
    ("nemotron-unified", "mlx-community/nemotron-labs-unified-asr-0.6b-8bit"),
    ("voxtral-mlx-audio", "mlx-community/Voxtral-Mini-4B-Realtime-2602-4bit"),
]


TIMED = [r for r in REAL if r[0] != "voxtral-mlx-audio"]  # Voxtral: no timings


@pytest.mark.parametrize("name,repo", TIMED, ids=[n for n, _ in TIMED])
def test_real_model_token_timings(name, repo, speech_wav):
    pytest.importorskip("mlx_audio")
    if not _cached(repo, "model.safetensors") and not _cached(
        repo, "model.safetensors.index.json"
    ):
        pytest.skip(f"{repo} not in the Hugging Face cache")
    import gc

    import mlx.core as mx

    from named_pipes.stt.pipeline import build
    from named_pipes.stt.pipeline.audio_io import load_audio

    asr = build("asr", name)
    try:
        asr.load()
        assert asr.emits_timings
        audio = load_audio(str(speech_wav))
        ups = []
        for i in range(0, len(audio), 1280):
            ups += asr.accept(audio[i : i + 1280])
        ups += asr.flush()
        text, _ = check_timings(ups, len(audio) / 16000)
        assert {"quick", "fox", "dog"} <= _words(text)
    finally:
        asr.close()
        del asr
        gc.collect()
        mx.clear_cache()


@pytest.mark.parametrize("name,repo", REAL, ids=[n for n, _ in REAL])
def test_real_model_transcribes(name, repo, speech_wav):
    pytest.importorskip("mlx_audio")
    if not _cached(repo, "model.safetensors") and not _cached(
        repo, "model.safetensors.index.json"
    ):
        pytest.skip(f"{repo} not in the Hugging Face cache")
    from named_pipes.stt.pipeline import build
    from named_pipes.stt.pipeline.audio_io import load_audio

    asr = build("asr", name)
    try:
        asr.load()
        audio = load_audio(str(speech_wav))
        for utt in range(2):  # second pass checks reset()
            asr.reset()
            text = ""
            for i in range(0, len(audio), 1280):
                text += "".join(u.delta for u in asr.accept(audio[i : i + 1280]))
            text += "".join(u.delta for u in asr.flush())
            got = _words(text)
            for w in ("quick", "brown", "fox", "lazy", "dog", "table"):
                assert w in got, (utt, text)
    finally:
        # Each parameter loads a different 0.6-4B model: release this one
        # (and MLX's buffer cache) before the next is loaded.
        import gc

        import mlx.core as mx

        asr.close()
        del asr
        gc.collect()
        mx.clear_cache()
