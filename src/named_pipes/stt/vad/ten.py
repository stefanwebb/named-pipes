"""© 2025–2026, Stefan Webb. Some Rights Reserved.

Except where otherwise noted, this work is licensed under a
Creative Commons Attribution-ShareAlike 4.0 International License
https://creativecommons.org/licenses/by-sa/4.0/deed.en

TEN VAD (Agora / TEN Framework).

    LICENCE WARNING — NON-COMPETE CLAUSE. TEN VAD is "Apache 2.0 with
    additional conditions": you may not deploy it "in a way that competes with
    Agora's offerings and/or that allows others to compete with Agora's
    offerings, including without limitation enabling any third party to
    develop or deploy Applications", and only "solely for your benefit and the
    benefit of your direct End Users". Derivative works stay under the same
    terms. Downstream projects treat this as a commercial risk; get legal
    sign-off before shipping it in a product (in particular in any SDK,
    platform or voice-agent framework offered to third parties).
    https://github.com/TEN-framework/ten-vad/blob/main/LICENSE

* **Model**: TEN VAD — a small causal RNN on 40 log-mel bands plus a pitch
  feature (324 KB ONNX).
* **Frame (hop)**: 256 samples (16 ms, default) or 160 samples (10 ms) at
  16 kHz; option ``hop_ms`` = 16 or 10.
* **Source**: https://github.com/TEN-framework/ten-vad, PyPI ``ten-vad``;
  sherpa-onnx re-export ``ten-vad.onnx`` from
  https://github.com/k2-fsa/sherpa-onnx/releases/tag/asr-models.
* **Backends**:

  - ``backend="native"`` (default): the official ``ten-vad`` pip package
    (ctypes over Agora's prebuilt ``ten_vad`` library; a macOS universal
    framework ships in the wheel). Returns a real per-frame probability and
    computes the pitch feature the model was trained with.
  - ``backend="sherpa"``: ``sherpa_onnx.VadModel`` with ``TenVadModelConfig``.
    Its Python API exposes only ``is_speech()`` — a thresholded decision with
    its own hangover (run here with min speech/silence durations of 0) — so
    the output is binary 0/1 and ``vad_threshold`` has no effect (set the
    ``threshold`` option instead). sherpa also feeds **0 as the pitch
    feature**, which its own model metadata says "may degrade the
    performance". The model file is downloaded once to
    ``~/.cache/named_pipes/sherpa-onnx/ten-vad.onnx`` unless ``model`` is a
    path to an ``.onnx`` file.

Strengths (``Realtime ASR companion models.md``): tiny footprint and fine
10/16 ms granularity; roughly level with Silero on aggregate in the
independent LibriVAD study (AUC 0.917 vs 0.920).

Weaknesses: weaker on pure noise (0.42 on ESC-50 noise in Silero's wiki
against 0.87 for Silero v6; 0.93 vs 0.97 multi-domain ROC-AUC) and **near
chance in low-SNR babble** (AUC 0.509 at -5 dB). Its headline claim — faster
end-of-speech detection than Silero — has no third-party measurement behind
it, and the endpoint delay a user perceives is set by the pipeline's silence
window, not the 10-16 ms hop.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from named_pipes.stt.pipeline.base import VAD

_SHERPA_URL = (
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/ten-vad.onnx"
)


def _sherpa_model_path(model: str | None) -> str:
    if model and model.endswith(".onnx"):
        if not os.path.exists(model):
            raise FileNotFoundError(model)
        return model
    cache = (
        Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
        / "named_pipes"
        / "sherpa-onnx"
    )
    path = cache / "ten-vad.onnx"
    if not path.exists():
        import urllib.request

        cache.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".part")
        try:
            urllib.request.urlretrieve(_SHERPA_URL, tmp)
        except Exception as e:
            raise RuntimeError(
                f"could not download {_SHERPA_URL} ({e}); download it manually and pass "
                "model='/path/to/ten-vad.onnx' (the original TEN ONNX lacks the metadata sherpa needs)"
            ) from e
        tmp.rename(path)
    return str(path)


class TenVAD(VAD):
    """TEN VAD, 16 ms (or 10 ms) hops.

    Options:
        backend: ``"native"`` (default, real probabilities) or ``"sherpa"``
            (binary decisions, pitch feature zeroed).
        hop_ms: 16 (default) or 10.
        threshold: decision threshold passed to the backend; only affects the
            returned value for ``backend="sherpa"`` (native returns the raw
            probability, the engine applies ``vad_threshold``).
    """

    def __init__(
        self,
        model: str | None = None,
        backend: str = "native",
        hop_ms: int = 16,
        threshold: float = 0.5,
        num_threads: int = 1,
        **_options,
    ):
        if backend not in ("native", "sherpa"):
            raise ValueError(f"backend must be 'native' or 'sherpa', got {backend!r}")
        if hop_ms not in (10, 16):
            raise ValueError(f"TEN VAD hop_ms must be 10 or 16, got {hop_ms}")
        self.model = model
        self.backend = backend
        self.frame_samples = 16 * hop_ms
        self.threshold = float(threshold)
        self.num_threads = int(num_threads)
        self._impl = None
        self._loaded = False

    def load(self) -> None:
        if self._loaded:
            return
        if self.backend == "native":
            try:
                import ten_vad
            except ImportError as e:
                raise ImportError(
                    "TenVAD(backend='native') needs the ten-vad package: pip install ten-vad "
                    "(or use backend='sherpa' with sherpa-onnx)"
                ) from e
            self._ten_vad = ten_vad
        else:
            try:
                import sherpa_onnx
            except ImportError as e:
                raise ImportError(
                    "TenVAD(backend='sherpa') needs sherpa-onnx: pip install sherpa-onnx"
                ) from e
            self._sherpa = sherpa_onnx
            self._sherpa_path = _sherpa_model_path(self.model)
        self._loaded = True
        self.reset()

    def _make(self):
        if self.backend == "native":
            return self._ten_vad.TenVad(
                hop_size=self.frame_samples, threshold=self.threshold
            )
        so = self._sherpa
        cfg = so.VadModelConfig(
            ten_vad=so.TenVadModelConfig(
                model=self._sherpa_path,
                threshold=self.threshold,
                min_silence_duration=0.0,
                min_speech_duration=0.0,
                window_size=self.frame_samples,
            ),
            sample_rate=16000,
            num_threads=self.num_threads,
        )
        return so.VadModel.create(cfg)

    def reset(self) -> None:
        if not self._loaded:
            return
        if self.backend == "sherpa" and self._impl is not None:
            self._impl.reset()
        else:
            # The native library has no reset entry point: recreate the handle.
            self._impl = self._make()

    def __call__(self, frame: np.ndarray) -> float:
        if self._impl is None:
            raise RuntimeError("TenVAD.load() has not been called")
        frame = np.asarray(frame, dtype=np.float32).reshape(-1)
        if frame.shape[0] != self.frame_samples:
            raise ValueError(
                f"TenVAD expects {self.frame_samples}-sample frames, got {frame.shape[0]}"
            )
        if self.backend == "native":
            pcm = (np.clip(frame, -1.0, 1.0) * 32767.0).astype(np.int16)
            prob, _flag = self._impl.process(pcm)
            # The library reports -1.0 while it is still filling its analysis
            # window (first frame at the 10 ms hop).
            return min(max(float(prob), 0.0), 1.0)
        return 1.0 if self._impl.is_speech(frame) else 0.0

    def describe(self) -> dict:
        d = super().describe()
        d.update(backend=self.backend, binary=self.backend == "sherpa")
        return d
