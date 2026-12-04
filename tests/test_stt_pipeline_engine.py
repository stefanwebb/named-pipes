"""VoicePipeline engine behaviour with scripted components (no models, CI-runnable)."""

import numpy as np
import pytest

from named_pipes.stt.pipeline import (
    VAD,
    ASRUpdate,
    PipelineConfig,
    PipelineListener,
    StreamingASR,
    TurnDetector,
    VoicePipeline,
    registry,
)
from named_pipes.stt.pipeline.base import BufferedEnhancer, Denoiser, StreamResampler

SR = 16000
FRAME = 320  # 20 ms


class ScriptVAD(VAD):
    """Speech wherever the frame's mean is positive (signal encodes labels)."""

    frame_samples = FRAME

    def __init__(self):
        self.resets = 0

    def reset(self):
        self.resets += 1

    def __call__(self, frame):
        return 1.0 if float(np.mean(frame)) > 0.25 else 0.0


class CountingASR(StreamingASR):
    """Emits one word per 0.25 s of audio; flush emits a full stop."""

    def __init__(self, revise=False, eou_after=None):
        self.revise = revise
        self.eou_after = eou_after
        self.reset()

    def reset(self):
        self.n = 0
        self.words = 0
        self.received = 0

    def accept(self, audio):
        self.received += len(audio)
        self.n += len(audio)
        out = []
        while self.n >= SR // 4:
            self.n -= SR // 4
            self.words += 1
            if self.revise:
                out.append(ASRUpdate(text=" ".join(["w"] * self.words)))
            else:
                out.append(ASRUpdate(delta=" w"))
            if self.eou_after and self.words == self.eou_after:
                out.append(ASRUpdate(eou=True))
        return out

    def flush(self):
        return [ASRUpdate(delta=".")]


class FixedTurn(TurnDetector):
    """Returns scripted probabilities on successive predict() calls."""

    window_s = 2.0

    def __init__(self, probs):
        self.probs = list(probs)
        self.calls = []

    def predict(self, turn_audio, text):
        self.calls.append((len(turn_audio), text))
        return self.probs.pop(0) if self.probs else None


class Recorder(PipelineListener):
    def __init__(self):
        self.events = []

    def on_speech_start(self, abs_start):
        self.events.append(("start", abs_start))

    def on_token(self, delta):
        self.events.append(("token", delta))

    def on_text(self, text, revised):
        if revised:
            self.events.append(("revised", text))

    def on_pause(self, info):
        self.events.append(("pause", info))

    def on_resume(self):
        self.events.append(("resume",))

    def on_speech_end(self, info):
        self.events.append(("end", info))

    def ends(self):
        return [e[1] for e in self.events if e[0] == "end"]


def signal(*segments):
    """segments: (seconds, is_speech) → labelled constant signal."""
    return np.concatenate(
        [
            np.full(int(s * SR), 0.5 if sp else 0.0, dtype=np.float32)
            for s, sp in segments
        ]
    )


def make(turn=None, asr=None, **cfg):
    rec = Recorder()
    pipe = VoicePipeline(
        PipelineConfig(**cfg),
        rec,
        components={
            "vad": ScriptVAD(),
            "asr": asr or CountingASR(),
            "turn": turn or registry.build("turn", "silence"),
        },
    )
    return pipe, rec


def test_silence_endpointing_splits_turns_and_reports_metrics():
    pipe, rec = make(max_silence_ms=500, pre_roll_ms=100)
    stats = pipe.run_file(signal((0.5, 0), (1.0, 1), (1.0, 0), (1.0, 1), (1.0, 0)))
    ends = rec.ends()
    assert [e["reason"] for e in ends] == ["silence", "silence"]
    assert all(e["endpoint_ms"] == 500 for e in ends)
    # Pre-roll of 100 ms is included in the turn start.
    starts = [e[1] for e in rec.events if e[0] == "start"]
    assert starts[0] == pytest.approx(0.4, abs=0.03)
    assert ends[0]["text"].endswith(".")
    assert stats["turns"] == ends


def test_mid_turn_pause_does_not_split_transcript():
    turn = FixedTurn([0.1, 0.9])  # incomplete at first pause, complete at second
    pipe, rec = make(turn=turn, pause_ms=200, max_silence_ms=3000)
    pipe.run_file(signal((0.3, 0), (1.0, 1), (0.5, 0), (1.0, 1), (1.0, 0)))
    ends = rec.ends()
    assert len(ends) == 1
    assert ends[0]["reason"] == "turn_model"
    assert ends[0]["turn_prob"] == 0.9
    assert ends[0]["endpoint_ms"] == 200
    kinds = [e[0] for e in rec.events]
    assert kinds.index("pause") < kinds.index("resume") < kinds.index("end")
    # Text-aware detectors see the transcript so far.
    assert turn.calls[0][1].strip().startswith("w")
    # The turn window is capped at window_s.
    assert max(n for n, _ in turn.calls) <= 2.0 * SR


def test_turn_model_none_falls_back_to_max_silence():
    pipe, rec = make(turn=FixedTurn([None]), pause_ms=200, max_silence_ms=800)
    pipe.run_file(signal((0.2, 0), (1.0, 1), (1.5, 0)))
    assert [e["reason"] for e in rec.ends()] == ["silence"]
    assert rec.ends()[0]["endpoint_ms"] == 800


def test_asr_eou_ends_turn_immediately():
    pipe, rec = make(
        turn=registry.build("turn", "asr-eou"), asr=CountingASR(eou_after=2)
    )
    pipe.run_file(signal((0.2, 0), (2.0, 1), (1.5, 0)))
    ends = rec.ends()
    assert ends[0]["reason"] == "asr_eou"
    assert ends[0]["speech_ms"] < 1500  # closed while still speaking


def test_revising_recognizer_emits_tokens_for_extensions_and_revisions():
    class Reviser(CountingASR):
        def flush(self):
            return [ASRUpdate(text="completely different")]

    pipe, rec = make(asr=Reviser(revise=True), max_silence_ms=300)
    pipe.run_file(signal((0.2, 0), (1.0, 1), (0.5, 0)))
    tokens = [e[1] for e in rec.events if e[0] == "token"]
    assert tokens[0] == "w" and tokens[1] == " w"
    assert ("revised", "completely different") in rec.events
    assert rec.ends()[0]["text"] == "completely different"


def test_stream_end_closes_open_turn():
    pipe, rec = make()
    pipe.run_file(signal((0.2, 0), (1.0, 1)))
    assert [e["reason"] for e in rec.ends()] == ["stream_end"]


def test_max_turn_length():
    pipe, rec = make(max_turn_s=1.0)
    pipe.run_file(signal((0.1, 0), (2.5, 1), (1.5, 0)))
    assert rec.ends()[0]["reason"] == "max_length"


def test_denoiser_only_feeds_vad_path_by_default():
    class Zeroer(Denoiser):
        def process(self, audio):
            return np.zeros_like(audio)

    asr = CountingASR()
    rec = Recorder()
    # Denoiser silences the VAD path → no turns at all, ASR never fed.
    pipe = VoicePipeline(
        PipelineConfig(),
        rec,
        components={
            "vad": ScriptVAD(),
            "asr": asr,
            "turn": registry.build("turn", "silence"),
            "denoiser": Zeroer(),
        },
    )
    pipe.run_file(signal((1.0, 1), (1.5, 0)))
    assert rec.ends() == []


def test_isolator_output_reaches_asr():
    from named_pipes.stt.pipeline.base import Isolator

    class Halver(Isolator):
        def process(self, audio):
            return audio * 0.0 + 0.6  # constant "speech" everywhere

    rec = Recorder()
    pipe = VoicePipeline(
        PipelineConfig(max_turn_s=0),
        rec,
        components={
            "vad": ScriptVAD(),
            "asr": CountingASR(),
            "turn": registry.build("turn", "silence"),
            "isolator": Halver(),
        },
    )
    pipe.run_file(signal((1.0, 0)), trailing_silence_ms=0)
    assert len(rec.ends()) == 1  # isolator output, not raw input, drove the VAD


def test_call_soon_runs_on_next_feed_when_running():
    pipe, _ = make()
    pipe.load()
    calls = []
    pipe._running = True
    pipe.call_soon(lambda: calls.append(1))
    assert calls == []
    pipe.feed(np.zeros(FRAME, np.float32))
    assert calls == [1]
    pipe._running = False
    pipe.call_soon(lambda: calls.append(2))
    assert calls == [1, 2]


def test_buffered_enhancer_same_length_contract():
    class Ident(BufferedEnhancer, Denoiser):
        block_samples = 100

        def process_block(self, block):
            return block

    e = Ident()
    x = np.arange(1037, dtype=np.float32)
    out = np.concatenate([e.process(x[i : i + 37]) for i in range(0, len(x), 37)])
    assert len(out) == len(x)
    # Identity with exactly one block of delay.
    np.testing.assert_array_equal(out[100:], x[:-100])


def test_spectral_denoiser_same_length_and_reduces_noise():
    d = registry.build("denoiser", "spectral")
    d.load()
    rng = np.random.default_rng(0)
    noise = 0.05 * rng.standard_normal(SR * 2).astype(np.float32)
    outs = [d.process(noise[i : i + 1280]) for i in range(0, len(noise), 1280)]
    assert sum(len(o) for o in outs) == len(noise)
    out = np.concatenate(outs)
    assert np.std(out[SR:]) < 0.5 * np.std(noise[SR:])


def test_stream_resampler_rate():
    r = StreamResampler(16000, 48000)
    total = sum(len(r(np.zeros(n, np.float32))) for n in (100, 333, 1280, 7))
    assert abs(total - 3 * (100 + 333 + 1280 + 7)) <= 3


def test_registry_lists_every_kind_and_builds_baselines():
    cat = registry.catalogue()
    assert set(cat) == {"asr", "vad", "turn", "denoiser", "isolator", "aec", "aligner"}
    assert "voxtral" in cat["asr"] and "silero" in cat["vad"]
    vad = registry.build("vad", "energy")
    assert vad.name == "energy" and vad.frame_samples > 0
    with pytest.raises(ValueError, match="unknown vad"):
        registry.build("vad", "nope")


def test_sava_turn_requires_sava_vad():
    t = registry.build("turn", "sava")
    with pytest.raises(ValueError):
        t.bind(vad=None)


def test_bench_wer():
    from named_pipes.stt.bench import wer

    assert wer("Hello, world!", "hello world")[0] == 0.0
    assert wer("a b c d", "a x c")[0] == pytest.approx(0.5)


def test_stt_config_maps_legacy_keys():
    pytest.importorskip("sounddevice")
    from named_pipes.stt.server import STTConfig

    c = STTConfig(model_path="local/vox", temperature=0.3, vad_onset=3, vad_offset=40)
    assert c.asr_model == "local/vox"
    assert c.asr_options == {"temperature": 0.3}
    assert c.vad_onset_ms == 96
    assert c.max_silence_ms == 1280
    pc = c.pipeline_config()
    assert pc.asr_model == "local/vox" and not hasattr(pc, "align")
