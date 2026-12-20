"""© 2025–2026, Stefan Webb. Some Rights Reserved.

Except where otherwise noted, this work is licensed under a
Creative Commons Attribution-ShareAlike 4.0 International License
https://creativecommons.org/licenses/by-sa/4.0/deed.en

Smart Turn v3.x end-of-turn detectors (Daily / pipecat-ai).

Model
    Smart Turn v3.2 (January 2026): a Whisper-Tiny encoder (4 layers,
    d_model 384) with attention pooling and a small MLP head, ~8M parameters.
    It reads the raw waveform of the user's turn — no transcript — and returns
    P(turn complete). 23 languages. Weights, data and training code are
    BSD-2-Clause (https://github.com/pipecat-ai/smart-turn,
    https://huggingface.co/pipecat-ai/smart-turn-v3).

Inputs
    The last 8 s of the turn at 16 kHz, *including* the trailing silence the
    VAD has already seen. Shorter turns are zero-padded at the **front** (audio
    at the end of the vector), longer ones truncated from the front; the padded
    8 s waveform is normalised to zero mean / unit variance and turned into an
    80 x 800 Whisper log-mel (``WhisperFeatureExtractor(chunk_length=8)`` with
    ``do_normalize=True``), exactly as the official ``inference.py`` does. The
    feature code here is a NumPy port of that extractor; ``features=
    "transformers"`` uses the Hugging Face extractor itself (the tests check the
    two agree).

Cost
    One encoder pass per pause (the engine queries once per pause, at
    ``pause_ms``). Daily reports 12.6-94.8 ms on cloud CPUs; on Apple Silicon
    the int8 CPU build runs in a few ms after warm-up (see the report in the
    tests / ``describe()``), the MLX port in a few ms on the GPU.

Accuracy (eot-bench, English, false cut-offs at a 300 ms budget)
    Silence-only VAD 55.6%; Smart Turn v3.2 35.2%. Daily reports v3.2 cut
    misclassified short utterances by 40% versus v3.1 and added cafe/office
    noise to training. A modest gain over silence; turn-1-mini (22.6%,
    self-reported) is stronger on English.

Builds
    ``SmartTurn`` (ONNX Runtime, CPU): ``variant="cpu"`` (default) is the
    8 MB int8 ``smart-turn-v3.2-cpu.onnx``; ``variant="gpu"`` is the 32 MB fp32
    ``smart-turn-v3.2-gpu.onnx`` (≈1% more accurate per Daily). ``variant`` may
    also be a full file name in the repo (e.g. ``smart-turn-v3.0.onnx``) or
    ``model`` a local ``.onnx`` path.
    ``SmartTurnMLX`` (MLX, Metal): mlx-audio's port; ``mlx-community/
    smart-turn-v3`` is converted from ``smart-turn-v3.2-gpu.onnx`` (fp32), so it
    should track ``SmartTurn(variant="gpu")`` closely.

Caveats
    * Trained on human speech; synthetic TTS turns (macOS ``say``) are out of
      domain and give less separated scores.
    * Audio-only: it cannot know that "my number is five five five" needs more
      digits; it relies on prosody (pitch, lengthening, fillers).
    * It must be called after a pause, not mid-speech — the training data ends
      in silence. The engine guarantees that.
"""

from __future__ import annotations

import os
import time

import numpy as np

from named_pipes import models
from named_pipes.stt.pipeline.base import SAMPLE_RATE, TurnDetector

REPO = "pipecat-ai/smart-turn-v3"
MLX_REPO = "mlx-community/smart-turn-v3"
WINDOW_S = 8
N_SAMPLES = WINDOW_S * SAMPLE_RATE  # 128000
N_FFT = 400
HOP = 160
N_MELS = 80
N_FRAMES = N_SAMPLES // HOP  # 800

VARIANTS = {
    "cpu": "smart-turn-v3.2-cpu.onnx",  # int8, 8 MB
    "gpu": "smart-turn-v3.2-gpu.onnx",  # fp32, 32 MB
    "int8": "smart-turn-v3.2-cpu.onnx",
    "fp32": "smart-turn-v3.2-gpu.onnx",
}


# ---------------------------------------------------------------------------
# Feature extraction (matches transformers.WhisperFeatureExtractor(chunk_length=8))
# ---------------------------------------------------------------------------


def pad_or_truncate(audio: np.ndarray, n: int = N_SAMPLES) -> np.ndarray:
    """Keep the last ``n`` samples; zero-pad at the *start* if shorter."""
    audio = np.asarray(audio, dtype=np.float32).reshape(-1)
    if len(audio) > n:
        return audio[-n:]
    if len(audio) < n:
        return np.concatenate([np.zeros(n - len(audio), np.float32), audio])
    return audio


def _hz_to_mel_slaney(f):
    f = np.asarray(f, dtype=np.float64)
    min_log_hz, min_log_mel, logstep = 1000.0, 15.0, 27.0 / np.log(6.4)
    mel = 3.0 * f / 200.0
    return np.where(
        f >= min_log_hz,
        min_log_mel + np.log(np.maximum(f, 1e-10) / min_log_hz) * logstep,
        mel,
    )


def _mel_to_hz_slaney(m):
    m = np.asarray(m, dtype=np.float64)
    min_log_hz, min_log_mel, logstep = 1000.0, 15.0, np.log(6.4) / 27.0
    f = 200.0 * m / 3.0
    return np.where(
        m >= min_log_mel, min_log_hz * np.exp(logstep * (m - min_log_mel)), f
    )


def mel_filter_bank(
    n_freqs: int = N_FFT // 2 + 1,
    n_mels: int = N_MELS,
    sr: int = SAMPLE_RATE,
    fmax: float = 8000.0,
) -> np.ndarray:
    """Slaney-scale, Slaney-normalised triangular filters, shape ``(n_freqs, n_mels)``.

    Same construction as ``transformers.audio_utils.mel_filter_bank(...,
    norm="slaney", mel_scale="slaney")`` (and librosa's default).
    """
    fft_freqs = np.linspace(0, sr // 2, n_freqs)
    mel_pts = np.linspace(_hz_to_mel_slaney(0.0), _hz_to_mel_slaney(fmax), n_mels + 2)
    filt_freqs = _mel_to_hz_slaney(mel_pts)
    fdiff = np.diff(filt_freqs)
    slopes = filt_freqs[None, :] - fft_freqs[:, None]  # (n_freqs, n_mels+2)
    down = -slopes[:, :-2] / fdiff[:-1]
    up = slopes[:, 2:] / fdiff[1:]
    fb = np.maximum(0.0, np.minimum(down, up))
    enorm = 2.0 / (filt_freqs[2 : n_mels + 2] - filt_freqs[:n_mels])
    return fb * enorm[None, :]


_MEL = None
_WINDOW = None


def whisper_log_mel(audio: np.ndarray) -> np.ndarray:
    """Smart Turn input features ``(1, 80, 800)`` float32 from raw 16 kHz audio.

    Steps, as in the official ``inference.py``: last 8 s / front zero-pad →
    zero-mean unit-variance over the padded 8 s (``sqrt(var + 1e-7)``) →
    periodic Hann STFT (n_fft 400, hop 160, centred, reflect pad) → power →
    Slaney mel (80) → log10(max(., 1e-10)) → drop the last frame → floor at
    max - 8 → (x + 4) / 4.
    """
    global _MEL, _WINDOW
    if _MEL is None:
        _MEL = mel_filter_bank()
        _WINDOW = 0.5 - 0.5 * np.cos(
            2 * np.pi * np.arange(N_FFT) / N_FFT
        )  # periodic Hann
    x = pad_or_truncate(audio)
    x = (x - x.mean()) / np.sqrt(x.var() + 1e-7)
    x = np.pad(x.astype(np.float64), (N_FFT // 2, N_FFT // 2), mode="reflect")
    n_frames = 1 + (len(x) - N_FFT) // HOP  # 801
    idx = np.arange(N_FFT)[None, :] + HOP * np.arange(n_frames)[:, None]
    frames = x[idx] * _WINDOW[None, :]
    power = np.abs(np.fft.rfft(frames, n=N_FFT, axis=1)) ** 2  # (801, 201)
    mel = power @ _MEL  # (801, 80)
    log_spec = np.log10(np.maximum(mel, 1e-10)).T[:, :-1]  # (80, 800)
    log_spec = np.maximum(log_spec, log_spec.max() - 8.0)
    log_spec = (log_spec + 4.0) / 4.0
    return log_spec[None].astype(np.float32)


class _HFFeatures:
    """The official path: ``transformers.WhisperFeatureExtractor(chunk_length=8)``."""

    def __init__(self) -> None:
        from transformers import WhisperFeatureExtractor

        self.fe = WhisperFeatureExtractor(chunk_length=WINDOW_S)

    def __call__(self, audio: np.ndarray) -> np.ndarray:
        x = pad_or_truncate(audio)
        inputs = self.fe(
            x,
            sampling_rate=SAMPLE_RATE,
            return_tensors="np",
            padding="max_length",
            max_length=N_SAMPLES,
            truncation=True,
            do_normalize=True,
        )
        return inputs.input_features.astype(np.float32).reshape(1, N_MELS, N_FRAMES)


def _make_features(kind: str):
    if kind == "numpy":
        return whisper_log_mel
    if kind == "transformers":
        return _HFFeatures()
    raise ValueError(f"features must be 'numpy' or 'transformers', got {kind!r}")


# ---------------------------------------------------------------------------
# Detectors
# ---------------------------------------------------------------------------


class _SmartTurnBase(TurnDetector):
    window_s = float(WINDOW_S)
    poll_during_pause = False

    #: Turns shorter than this (seconds of audio) get ``None`` (no opinion).
    min_audio_s: float = 0.0

    def __init__(
        self,
        model: str | None = None,
        features: str = "numpy",
        min_audio_s: float = 0.0,
        **options,
    ):
        self.model = model
        self.features_kind = features
        self.min_audio_s = float(min_audio_s)
        self.options = options
        self._features = None
        self.last_prob: float | None = None
        self.last_latency_ms: float | None = None

    def _load_features(self) -> None:
        self._features = _make_features(self.features_kind)

    def _infer(self, feats: np.ndarray) -> float:  # pragma: no cover - abstract
        raise NotImplementedError

    def predict_audio(self, audio: np.ndarray) -> float:
        """P(turn complete) for a clip (the last 8 s are used)."""
        if self._features is None:
            raise RuntimeError(f"{type(self).__name__}.load() has not been called")
        t = time.perf_counter()
        p = float(self._infer(self._features(audio)))
        self.last_latency_ms = 1000.0 * (time.perf_counter() - t)
        self.last_prob = p
        return p

    def predict(self, turn_audio: np.ndarray, text: str) -> float | None:
        if len(turn_audio) < self.min_audio_s * SAMPLE_RATE or len(turn_audio) == 0:
            return None
        return self.predict_audio(turn_audio)

    def reset(self) -> None:
        self.last_prob = None

    def describe(self) -> dict:
        d = super().describe()
        d.update(
            window_s=self.window_s,
            features=self.features_kind,
            last_latency_ms=self.last_latency_ms,
        )
        return d


class SmartTurn(_SmartTurnBase):
    """Smart Turn v3.2 through ONNX Runtime on the CPU.

    Options:
        variant: ``"cpu"`` (int8, default) | ``"gpu"`` (fp32) | a file name in
            the repo, e.g. ``"smart-turn-v3.1-cpu.onnx"``.
        threads: ONNX Runtime intra-op threads (default 4; ``None`` = the ORT
            default, as in the official code; inter-op is always 1). On an M5:
            int8 35 ms at 1 thread, 15 ms at 4; fp32 24 ms / 14 ms.
        features: ``"numpy"`` (default, no extra deps) or ``"transformers"``.
        min_audio_s: return ``None`` for shorter turn windows (default 0).
        revision: Hugging Face revision to pin.

    ``model`` is a repo id (default ``pipecat-ai/smart-turn-v3``) or a local
    ``.onnx`` file.
    """

    def __init__(
        self,
        model: str | None = None,
        variant: str = "cpu",
        threads: int | None = 4,
        revision: str | None = None,
        **options,
    ):
        super().__init__(model or REPO, **options)
        self.variant = variant
        self.threads = threads
        self.revision = revision
        self._sess = None
        self._in = self._out = None
        self.model_path: str | None = None

    def load(self) -> None:
        if self._sess is not None:
            return
        import onnxruntime as ort

        if self.model and os.path.isfile(self.model):
            path = self.model
        else:
            from huggingface_hub import hf_hub_download

            fname = VARIANTS.get(self.variant, self.variant)
            repo = self.model or REPO
            # The revision option, else the one the model registry pins.
            revision = self.revision or models.revision_of(repo)
            path = hf_hub_download(repo, fname, revision=revision)
        so = ort.SessionOptions()
        so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        so.inter_op_num_threads = 1
        if self.threads:
            so.intra_op_num_threads = int(self.threads)
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self._sess = ort.InferenceSession(
            path, sess_options=so, providers=["CPUExecutionProvider"]
        )
        self._in = self._sess.get_inputs()[0].name
        self._out = self._sess.get_outputs()[0].name
        self.model_path = path
        self._load_features()
        # Warm-up so the first real pause doesn't pay graph initialisation.
        self._infer(self._features(np.zeros(SAMPLE_RATE, np.float32)))

    def _infer(self, feats: np.ndarray) -> float:
        # The exported graph ends in a sigmoid: the output is P(complete).
        out = self._sess.run([self._out], {self._in: feats})[0]
        return float(np.asarray(out).reshape(-1)[0])

    def close(self) -> None:
        self._sess = None

    def describe(self) -> dict:
        d = super().describe()
        d.update(
            runtime="onnxruntime",
            variant=self.variant,
            threads=self.threads,
            path=self.model_path,
        )
        return d


class SmartTurnMLX(_SmartTurnBase):
    """Smart Turn v3 through mlx-audio's MLX port (Metal GPU).

    ``model`` defaults to ``mlx-community/smart-turn-v3`` (converted from the
    fp32 ``smart-turn-v3.2-gpu.onnx``). Features are computed with the same
    NumPy Whisper front end as :class:`SmartTurn` (so both builds see identical
    input); ``features="mlx-audio"`` uses the port's own preprocessing instead
    (population-std normalisation and MLX log-mel; differs in the 4th-5th
    decimal). ``dtype="float16"`` runs the encoder in half precision.

    Must be called from the thread that runs the rest of the pipeline's MLX
    work (the engine guarantees one thread).
    """

    def __init__(self, model: str | None = None, dtype: str = "float32", **options):
        super().__init__(model or MLX_REPO, **options)
        self.dtype = dtype
        self._model = None
        self._mx = None

    def load(self) -> None:
        if self._model is not None:
            return
        import mlx.core as mx
        from mlx_audio.vad import load as load_vad

        self._mx = mx
        repo = self.model or MLX_REPO
        m = load_vad(repo, strict=True, **models.pin(repo))
        if type(m).__module__.split(".")[-1] != "smart_turn":
            raise ValueError(
                f"{self.model} did not load as a Smart Turn model (got {type(m).__name__})"
            )
        if self.dtype == "float16":
            m.set_dtype(mx.float16)
            m.dtype = mx.float16
        m.eval()
        self._model = m
        if self.features_kind == "mlx-audio":
            self._features = lambda a: np.asarray(
                m.prepare_input_features(np.asarray(a, np.float32))
            )[None]
        else:
            self._load_features()
        self._infer(self._features(np.zeros(SAMPLE_RATE, np.float32)))

    def _infer(self, feats: np.ndarray) -> float:
        mx = self._mx
        p = self._model(mx.array(feats))
        mx.eval(p)
        return float(np.asarray(p.astype(mx.float32)).reshape(-1)[0])

    def close(self) -> None:
        self._model = None

    def describe(self) -> dict:
        d = super().describe()
        d.update(runtime="mlx", dtype=self.dtype)
        return d
