"""© 2025–2026, Stefan Webb. Some Rights Reserved.

Except where otherwise noted, this work is licensed under a
Creative Commons Attribution-ShareAlike 4.0 International License
https://creativecommons.org/licenses/by-sa/4.0/deed.en

Catalogue of pipeline components.

Each entry maps a short name (used in ``STTConfig`` and on the wire) to a lazily
imported class plus metadata. Nothing heavy is imported until :func:`build` is
called, so listing components is free.

Every component class accepts ``model: str | None = None`` and arbitrary
``**options`` in its constructor; ``model=None`` selects ``default_model``.
"""

from __future__ import annotations

import importlib
from dataclasses import asdict, dataclass, field
from typing import Literal

Kind = Literal["asr", "vad", "turn", "denoiser", "isolator", "aec", "aligner"]


@dataclass(frozen=True)
class ComponentSpec:
    kind: Kind
    target: str  # "module.path:ClassName"
    default_model: str | None = None
    license: str = ""
    languages: str = ""
    runtime: str = ""  # e.g. "MLX (Metal GPU)", "ONNX Runtime (CPU)"
    description: str = ""
    #: Licence or deployment restrictions worth surfacing to the user.
    caution: str = ""
    #: Extra pip packages needed beyond the project's ``stt`` extra.
    requires: tuple[str, ...] = field(default_factory=tuple)
    #: Fixed constructor options (e.g. model variant) applied before user options.
    preset: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["requires"] = list(self.requires)
        return d


_MLX = "MLX (Metal GPU)"
_ORT = "ONNX Runtime (CPU)"

COMPONENTS: dict[str, ComponentSpec] = {}


def _add(name: str, spec: ComponentSpec) -> None:
    COMPONENTS[f"{spec.kind}:{name}"] = spec


# ---------------------------------------------------------------------------
# Streaming ASR
# ---------------------------------------------------------------------------

_add(
    "voxtral",
    ComponentSpec(
        kind="asr",
        target="named_pipes.stt.asr.voxtral:VoxtralASR",
        default_model="mlx-community/Voxtral-Mini-4B-Realtime-6bit",
        license="Apache-2.0",
        languages="13",
        runtime=_MLX + ", vendored",
        description="Voxtral Mini 4B Realtime — vendored incremental MLX decoder (default).",
    ),
)
_add(
    "voxtral-mlx-audio",
    ComponentSpec(
        kind="asr",
        target="named_pipes.stt.asr.mlx_audio:MLXAudioStreamingASR",
        default_model="mlx-community/Voxtral-Mini-4B-Realtime-2602-4bit",
        license="Apache-2.0",
        languages="13",
        runtime=_MLX + ", mlx-audio",
        description="Voxtral Mini 4B Realtime through mlx-audio's streaming session (480 ms default).",
        caution=(
            "~3.1 GB 4-bit + KV cache; needs an uncontended GPU; untested on a 16 GB Mac."
        ),
        requires=("mlx-audio",),
        preset={"transcription_delay_ms": 480},
    ),
)
_add(
    "nemotron-en",
    ComponentSpec(
        kind="asr",
        target="named_pipes.stt.asr.mlx_audio:MLXAudioStreamingASR",
        default_model="nvidia/nemotron-speech-streaming-en-0.6b",
        license="NVIDIA Open Model License",
        languages="English",
        runtime=_MLX + ", mlx-audio",
        description="Nemotron Speech Streaming EN 0.6B — cache-aware FastConformer-RNNT; 80/160/560/1120 ms.",
        caution=(
            "fp32 checkpoint: ~2.5 GB Metal memory, RTF ~0.24 at 160 ms; nemotron-3.5 is lighter and faster for English."
        ),
        requires=("mlx-audio",),
        preset={"transcription_delay_ms": 160},
    ),
)
_add(
    "nemotron-3.5",
    ComponentSpec(
        kind="asr",
        target="named_pipes.stt.asr.mlx_audio:MLXAudioStreamingASR",
        default_model="mlx-community/nemotron-3.5-asr-streaming-0.6b-8bit",
        license="OpenMDW-1.1",
        languages="40 locales",
        runtime=_MLX + ", mlx-audio",
        description="Nemotron 3.5 ASR Streaming 0.6B — multilingual cache-aware RNNT.",
        caution="OpenMDW-1.1: read the licence text before shipping.",
        requires=("mlx-audio",),
        preset={"transcription_delay_ms": 560},
    ),
)
_add(
    "nemotron-unified",
    ComponentSpec(
        kind="asr",
        target="named_pipes.stt.asr.mlx_audio:MLXAudioStreamingASR",
        default_model="mlx-community/nemotron-labs-unified-asr-0.6b-8bit",
        license="NVIDIA Open Model License",
        languages="25 European",
        runtime=_MLX + ", mlx-audio",
        description="Nemotron/Parakeet Unified 0.6B — buffered streaming, 160-2080 ms.",
        requires=("mlx-audio",),
        preset={"transcription_delay_ms": 560},
    ),
)
_add(
    "parakeet-unified",
    ComponentSpec(
        kind="asr",
        target="named_pipes.stt.asr.sherpa:SherpaParakeetUnifiedASR",
        default_model="nvidia/parakeet-unified-en-0.6b",
        license="NVIDIA Open Model License",
        languages="English",
        runtime=_ORT + ", sherpa-onnx",
        description="Parakeet Unified EN 0.6B — sherpa-onnx chunked streaming export (240/560/1120 ms), CPU.",
        requires=("sherpa-onnx",),
        preset={"chunk_ms": 560},
    ),
)
_add(
    "nemotron-streaming-sherpa",
    ComponentSpec(
        kind="asr",
        target="named_pipes.stt.asr.sherpa:SherpaOnlineASR",
        default_model="nemotron-speech-streaming-en-0.6b",
        license="NVIDIA Open Model License",
        languages="English",
        runtime=_ORT + ", sherpa-onnx",
        description="Nemotron Speech Streaming 0.6B via sherpa-onnx (80/160/560/1120 ms), CPU.",
        requires=("sherpa-onnx",),
        preset={"chunk_ms": 160},
    ),
)
_add(
    "nemotron-3.5-streaming",
    ComponentSpec(
        kind="asr",
        target="named_pipes.stt.asr.sherpa:SherpaOnlineASR",
        default_model="nemotron-3.5-asr-streaming-0.6b",
        license="OpenMDW-1.1",
        languages="English",
        runtime=_ORT + ", sherpa-onnx",
        description="Nemotron 3.5 ASR Streaming 0.6B via sherpa-onnx (80/160/320/560/1120 ms), CPU.",
        caution="OpenMDW-1.1: read the licence text before shipping.",
        requires=("sherpa-onnx",),
        preset={"chunk_ms": 560},
    ),
)
_add(
    "zipformer-en",
    ComponentSpec(
        kind="asr",
        target="named_pipes.stt.asr.sherpa:SherpaOnlineASR",
        default_model="zipformer-en",
        license="Apache-2.0",
        languages="English",
        runtime=_ORT + ", sherpa-onnx",
        description="icefall streaming Zipformer — tiny and fast; upper-case, no punctuation.",
        requires=("sherpa-onnx",),
    ),
)
_add(
    "kroko-en",
    ComponentSpec(
        kind="asr",
        target="named_pipes.stt.asr.sherpa:SherpaOnlineASR",
        default_model="kroko-en",
        license="Banafo Kroko licence (custom)",
        languages="English",
        runtime=_ORT + ", sherpa-onnx",
        description="Banafo Kroko streaming Zipformer — tiny, cased and punctuated.",
        caution="Custom licence: see the Banafo/Kroko-ASR model card.",
        requires=("sherpa-onnx",),
    ),
)
_add(
    "parakeet-eou",
    ComponentSpec(
        kind="asr",
        target="named_pipes.stt.asr.parakeet_eou:ParakeetEOUASR",
        default_model="nvidia/parakeet_realtime_eou_120m-v1",
        license="NVIDIA Open Model License",
        languages="English",
        runtime=_MLX + ", mlx-audio",
        description="Parakeet Realtime EOU 120M — 160 ms streaming with an end-of-utterance token.",
        caution=(
            "Lowercase, no punctuation; <EOU> may not fire on digital silence "
            "(falls back to max_silence_ms). torch + pyyaml needed for first conversion."
        ),
        requires=("mlx-audio", "torch", "pyyaml"),
    ),
)
_add(
    "moonshine-v2",
    ComponentSpec(
        kind="asr",
        target="named_pipes.stt.asr.moonshine:MoonshineV2ASR",
        default_model="medium",
        license="MIT",
        languages="English",
        runtime="Moonshine Voice (CPU)",
        description="Moonshine v2 Tiny/Small/Medium streaming (pass model=tiny|small|medium).",
        requires=("moonshine-voice",),
    ),
)
_add(
    "kyutai",
    ComponentSpec(
        kind="asr",
        target="named_pipes.stt.asr.kyutai:KyutaiASR",
        default_model="kyutai/stt-1b-en_fr-mlx",
        license="CC-BY-4.0",
        languages="EN+FR (1B) / EN (2.6B)",
        runtime=_MLX + ", moshi-mlx",
        description="Kyutai STT 1B/2.6B delayed-streams model (0.5 s / 2.5 s fixed delay).",
        caution=(
            "Install moshi-mlx with --no-deps (its pins are stale), or run a pinned venv "
            "as a worker via NAMED_PIPES_KYUTAI_PYTHON; 2.6B untested on 16 GB."
        ),
        requires=("moshi-mlx", "sentencepiece"),
    ),
)
_add(
    "parakeet-tdt",
    ComponentSpec(
        kind="asr",
        target="named_pipes.stt.asr.parakeet_tdt:ParakeetTDTASR",
        default_model="mlx-community/parakeet-tdt-0.6b-v3",
        license="CC-BY-4.0",
        languages="25 European (v3) / English (v2)",
        runtime=_MLX + ", parakeet-mlx",
        description="Parakeet TDT 0.6B v2/v3 chunked streaming (offline weights; revises text).",
        caution="Not natively streaming: chunked offline models roughly double WER vs batch.",
        requires=("parakeet-mlx",),
    ),
)

# ---------------------------------------------------------------------------
# VAD
# ---------------------------------------------------------------------------

_add(
    "silero",
    ComponentSpec(
        kind="vad",
        target="named_pipes.stt.vad.silero:SileroVAD",
        default_model="silero-vad 6.3",
        license="MIT",
        runtime="ONNX Runtime (CPU); PyTorch optional",
        description="Silero VAD v6 — 32 ms frames, best documented noise rejection (default).",
        requires=("silero-vad", "onnxruntime"),
    ),
)
_add(
    "silero-mlx",
    ComponentSpec(
        kind="vad",
        target="named_pipes.stt.vad.silero_mlx:SileroMLXVAD",
        default_model="silero-vad",
        license="MIT",
        runtime="MLX (CPU stream by default), mlx-audio",
        description="Silero VAD v6 weights on mlx-audio's MLX port (CPU stream; Metal is slower).",
        caution="'mlx-community/silero-vad' is Silero v5, not v6.",
        requires=("mlx-audio", "silero-vad"),
    ),
)
_add(
    "ten",
    ComponentSpec(
        kind="vad",
        target="named_pipes.stt.vad.ten:TenVAD",
        default_model="ten-vad",
        license="Apache-2.0 + non-compete clause",
        runtime="native C library (ten-vad); sherpa-onnx optional",
        description="TEN VAD — 10/16 ms frames, tiny footprint; weak in low-SNR babble.",
        caution="Licence bars deployments that compete with Agora's offerings.",
        requires=("ten-vad",),
    ),
)
_add(
    "firered",
    ComponentSpec(
        kind="vad",
        target="named_pipes.stt.vad.firered:FireRedVAD",
        default_model="FireRedTeam/FireRedVAD",
        license="Apache-2.0",
        runtime="NumPy (CPU)",
        description="FireRedVAD Stream-VAD — 10 ms causal frames.",
        requires=("fireredvad",),
    ),
)
_add(
    "sava",
    ComponentSpec(
        kind="vad",
        target="named_pipes.stt.vad.sava:SAVAVAD",
        default_model="inworld/sava",
        license="Apache-2.0",
        runtime="PyTorch (CPU)",
        description="Inworld SAVA — joint speech + end-of-turn probabilities, 40 ms frames.",
        caution="Default lookahead mode reports VAD transitions 120 ms late (mode='on_time' has no lag).",
        requires=("inworld-sava",),
    ),
)
_add(
    "marblenet",
    ComponentSpec(
        kind="vad",
        target="named_pipes.stt.vad.marblenet:MarbleNetVAD",
        default_model="nvidia/Frame_VAD_Multilingual_MarbleNet_v2.0",
        license="NVIDIA Open Model License",
        runtime="NumPy (CPU)",
        description="NVIDIA Frame-VAD MarbleNet v2.0 — 91.5K params, 20 ms frames.",
        caution="Non-causal model run on a 1.5 s sliding window; torch + pyyaml needed for first conversion.",
    ),
)
_add(
    "webrtc",
    ComponentSpec(
        kind="vad",
        target="named_pipes.stt.vad.webrtc:WebRTCVAD",
        default_model=None,
        license="BSD-3 (bindings MIT)",
        runtime="C (CPU)",
        description="WebRTC VAD — classic GMM baseline; many false alarms on noise.",
        requires=("webrtcvad-wheels",),
    ),
)
_add(
    "energy",
    ComponentSpec(
        kind="vad",
        target="named_pipes.stt.vad.energy:EnergyVAD",
        default_model=None,
        license="n/a",
        runtime="NumPy",
        description="Adaptive energy threshold — dependency-free baseline for tests.",
    ),
)

# ---------------------------------------------------------------------------
# End-of-turn
# ---------------------------------------------------------------------------

_add(
    "silence",
    ComponentSpec(
        kind="turn",
        target="named_pipes.stt.turn.basic:SilenceTurn",
        license="n/a",
        description="Silence-only endpointing: the turn ends after max_silence_ms (default).",
    ),
)
_add(
    "smart-turn",
    ComponentSpec(
        kind="turn",
        target="named_pipes.stt.turn.smart_turn:SmartTurn",
        default_model="pipecat-ai/smart-turn-v3",
        license="BSD-2-Clause",
        languages="23",
        runtime=_ORT,
        description="Smart Turn v3.2 — Whisper-Tiny encoder over the last 8 s; runs at each pause.",
        # fp32 is as fast as int8 on Apple Silicon with 4 threads (~14 ms) and
        # matches the MLX port; pass variant="cpu" for the int8 build.
        requires=("onnxruntime", "huggingface_hub"),
        preset={"variant": "gpu"},
    ),
)
_add(
    "smart-turn-mlx",
    ComponentSpec(
        kind="turn",
        target="named_pipes.stt.turn.smart_turn:SmartTurnMLX",
        default_model="mlx-community/smart-turn-v3",
        license="BSD-2-Clause",
        languages="23",
        runtime=_MLX + ", mlx-audio",
        description="Smart Turn v3.2 (fp32, from smart-turn-v3.2-gpu.onnx) via mlx-audio's MLX port; ~5 ms.",
        requires=("mlx-audio",),
    ),
)
_add(
    "turn-1-mini",
    ComponentSpec(
        kind="turn",
        target="named_pipes.stt.turn.turn1:Turn1Mini",
        default_model="p99lab/turn-1-mini",
        license="Apache-2.0",
        languages="English",
        runtime="ONNX Runtime (CPU); optional PyTorch backend",
        description="p99lab turn-1-mini v2 — 5.4M-param streaming end-of-turn (+ interruption via torch), 160 ms steps.",
        caution=(
            "Apache-2.0: keep the repo NOTICE (AMI/ICSI/otoSpeech CC BY 4.0 attributions); "
            "English only; backend='torch' (interruption output) needs the p99turn wheel from "
            "https://huggingface.co/p99lab/turn-1-mini/resolve/main/dist/p99turn-2.0.0-py3-none-any.whl"
        ),
        requires=("onnxruntime", "huggingface_hub"),
    ),
)
_add(
    "namo",
    ComponentSpec(
        kind="turn",
        target="named_pipes.stt.turn.namo:NamoTurn",
        default_model="videosdk-live/Namo-Turn-Detector-v1-English",
        license="Apache-2.0",
        languages="23 (one model per language + Multilingual)",
        runtime=_ORT,
        description="VideoSDK NAMO v1 — DistilBERT text end-of-turn classifier on the transcript.",
        caution="Text-only: inherits recognizer lag and errors; not scored on eot-bench.",
        requires=("onnxruntime", "tokenizers", "huggingface_hub"),
    ),
)
_add(
    "sava",
    ComponentSpec(
        kind="turn",
        target="named_pipes.stt.turn.basic:SAVATurn",
        license="Apache-2.0",
        description="Reads SAVA's per-frame turn-ended probability (requires vad=sava).",
    ),
)
_add(
    "asr-eou",
    ComponentSpec(
        kind="turn",
        target="named_pipes.stt.turn.basic:ASREOUTurn",
        license="n/a",
        description="Recognizer-integrated endpointing (e.g. asr=parakeet-eou); silence fallback.",
    ),
)

# ---------------------------------------------------------------------------
# Denoisers (feed VAD / turn path by default)
# ---------------------------------------------------------------------------

_add(
    "gtcrn",
    ComponentSpec(
        kind="denoiser",
        target="named_pipes.stt.enhance.sherpa:SherpaDenoiser",
        default_model="gtcrn_simple.onnx",
        license="MIT",
        runtime=_ORT + ", sherpa-onnx",
        description="GTCRN — 48K params, ~1-7% of a core at 16 kHz.",
        caution=(
            "Residual noise fluctuates; with vad='energy' it can stop endpointing — "
            "prefer silero/ten VAD or dpdfnet."
        ),
        requires=("sherpa-onnx",),
        preset={"arch": "gtcrn"},
    ),
)
_add(
    "dpdfnet",
    ComponentSpec(
        kind="denoiser",
        target="named_pipes.stt.enhance.sherpa:SherpaDenoiser",
        default_model="dpdfnet2.onnx",
        license="Apache-2.0",
        runtime=_ORT + ", sherpa-onnx",
        description="Ceva DPDFNet — DeepFilterNet2 encoder + dual-path RNN; strong at low SNR.",
        requires=("sherpa-onnx",),
        preset={"arch": "dpdfnet"},
    ),
)
_add(
    "dpdfnet-lite",
    ComponentSpec(
        kind="denoiser",
        target="named_pipes.stt.enhance.sherpa:SherpaDenoiser",
        default_model="dpdfnet_baseline.onnx",
        license="Apache-2.0",
        runtime=_ORT + ", sherpa-onnx",
        description="DPDFNet baseline — about half dpdfnet2's cost; weaker only in 0 dB babble.",
        requires=("sherpa-onnx",),
        preset={"arch": "dpdfnet"},
    ),
)
_add(
    "ulunas",
    ComponentSpec(
        kind="denoiser",
        target="named_pipes.stt.enhance.ulunas:ULUNASDenoiser",
        default_model="ulunas_stream_simple.onnx",
        license="MIT",
        runtime=_ORT,
        description="UL-UNAS — GTCRN successor, 0.8 MB streaming ONNX, 32 ms delay, RTF 0.04.",
        requires=("onnxruntime",),
    ),
)
_add(
    "hush",
    ComponentSpec(
        kind="denoiser",
        target="named_pipes.stt.enhance.hush:HushDenoiser",
        default_model="advanced_dfnet16k_model_best_onnx.tar.gz",
        license="Apache-2.0",
        runtime="Rust libweya_nc (CPU)",
        description="Weya Hush — primary-speaker denoiser, 20 ms delay, RTF 0.02.",
        caution=(
            "Downloads a prebuilt native library (SHA-256 pinned, macOS arm64 only; pass "
            "lib_path= elsewhere); favours the loudest talker, not an enrolled isolator."
        ),
    ),
)
_add(
    "rnnoise",
    ComponentSpec(
        kind="denoiser",
        target="named_pipes.stt.enhance.rnnoise:RNNoiseDenoiser",
        license="BSD-3-Clause",
        runtime="C (CPU), 48 kHz",
        description="RNNoise 0.2 — classic hybrid DSP/RNN suppressor (resamples 16↔48 kHz).",
        requires=("pyrnnoise",),
    ),
)
_add(
    "spectral",
    ComponentSpec(
        kind="denoiser",
        target="named_pipes.stt.enhance.spectral:SpectralGateDenoiser",
        license="n/a",
        runtime="NumPy",
        description="Streaming spectral gate — dependency-free baseline for tests.",
    ),
)

# ---------------------------------------------------------------------------
# Target-speaker isolation (feeds ASR and VAD)
# ---------------------------------------------------------------------------

_add(
    "voxlock",
    ComponentSpec(
        kind="isolator",
        target="named_pipes.stt.enhance.sherpa:SherpaVoxLockIsolator",
        default_model="voxlock",
        license="Apache-2.0",
        runtime=_ORT + ", sherpa-onnx",
        description="VoxLock — enrolls the talker from the call itself; 24 ms algorithmic latency.",
        caution=(
            "Passes audio through until ~3 s of the target is heard, then one ~0.6-1.1 s "
            "stall while it locks on; ~0.5 core per stream (RTF 0.48 on 1 thread). Locks "
            "onto whoever talks first — call enroll() if that may be a competitor."
        ),
        requires=("sherpa-onnx",),
    ),
)


# ---------------------------------------------------------------------------
# Forced aligners (server ``align=True`` and ``python -m named_pipes.stt.align``)
# ---------------------------------------------------------------------------

_add(
    "qwen3",
    ComponentSpec(
        kind="aligner",
        target="named_pipes.stt.align.qwen3:Qwen3Aligner",
        default_model="mlx-community/Qwen3-ForcedAligner-0.6B-4bit",
        license="Apache-2.0",
        languages="zh, en, yue, fr, de, it, ja, ko, pt, ru, es",
        runtime=_MLX + ", mlx-audio",
        description="Qwen3-ForcedAligner 0.6B, 4-bit — one forward pass, up to 300 s, 80 ms grid (default).",
        caution=(
            "Weak in noise: ends collapse and drift early (start MAE ~50 ms at 10 dB, "
            "~150 ms at 0 dB on synthetic clips); outliers are repaired, not prevented."
        ),
        requires=("mlx-audio",),
    ),
)
_add(
    "qwen3-8bit",
    ComponentSpec(
        kind="aligner",
        target="named_pipes.stt.align.qwen3:Qwen3Aligner",
        default_model="mlx-community/Qwen3-ForcedAligner-0.6B-8bit",
        license="Apache-2.0",
        languages="zh, en, yue, fr, de, it, ja, ko, pt, ru, es",
        runtime=_MLX + ", mlx-audio",
        description="Qwen3-ForcedAligner 0.6B, 8-bit — same timing accuracy as 4-bit in our tests.",
        caution="~0.3 GB more Metal memory than 4-bit for no measured accuracy gain.",
        requires=("mlx-audio",),
    ),
)
_add(
    "ctc-en",
    ComponentSpec(
        kind="aligner",
        target="named_pipes.stt.align.ctc:CTCAligner",
        default_model="facebook/wav2vec2-base-960h",
        license="Apache-2.0",
        languages="English",
        runtime="PyTorch (CPU); Viterbi via ctc-forced-aligner if installed, else NumPy",
        description="wav2vec2 CTC + Viterbi — commercially safe English aligner, noise-robust.",
        requires=("transformers", "torch"),
    ),
)
_add(
    "mms",
    ComponentSpec(
        kind="aligner",
        target="named_pipes.stt.align.ctc:CTCAligner",
        default_model="MahmoudAshraf/mms-300m-1130-forced-aligner",
        license="CC-BY-NC-4.0",
        languages="1,130 (romanised with uroman)",
        runtime="PyTorch (CPU); Viterbi via ctc-forced-aligner if installed, else NumPy",
        description="MMS-FA 300M — widest language coverage, most accurate and noise-robust here.",
        caution=(
            "Non-commercial licence (CC-BY-NC-4.0). ~2.5 GB peak RSS; ~40 ms per "
            "second of audio on CPU. Pass language (ISO code) for uroman and numbers."
        ),
        requires=("transformers", "torch", "uroman"),
        preset={"romanize": True},
    ),
)


# ---------------------------------------------------------------------------
# API
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Echo cancellation
# ---------------------------------------------------------------------------

_add(
    "kalman",
    ComponentSpec(
        kind="aec",
        target="named_pipes.stt.aec.canceller:KalmanEchoCanceller",
        license="n/a",
        runtime="NumPy",
        description=(
            "Frequency-domain Kalman echo canceller + residual suppressor; reads the "
            "far end from the TTS server's shared-memory playback ring. 16 ms delay."
        ),
        caution=(
            "Validated on simulated rooms only. Needs a TTS server that plays through "
            "the speakers on the same machine (aec_options={'reference': NAME} if it "
            "is not called 'tts')."
        ),
    ),
)


def spec(kind: Kind, name: str) -> ComponentSpec:
    try:
        return COMPONENTS[f"{kind}:{name}"]
    except KeyError:
        known = ", ".join(names(kind))
        raise ValueError(f"unknown {kind} component {name!r}; known: {known}") from None


def names(kind: Kind) -> list[str]:
    prefix = f"{kind}:"
    return [k[len(prefix) :] for k in COMPONENTS if k.startswith(prefix)]


def catalogue() -> dict[str, dict[str, dict]]:
    """``{kind: {name: spec_dict}}`` for every registered component."""
    out: dict[str, dict[str, dict]] = {}
    for key, s in COMPONENTS.items():
        kind, name = key.split(":", 1)
        out.setdefault(kind, {})[name] = s.to_dict()
    return out


def build(kind: Kind, name: str, model: str | None = None, **options):
    """Import and construct a component (does not call ``load()``)."""
    s = spec(kind, name)
    module_name, cls_name = s.target.split(":")
    cls = getattr(importlib.import_module(module_name), cls_name)
    kwargs = {**s.preset, **options}
    obj = cls(model=model or s.default_model, **kwargs)
    obj.name = name
    return obj
