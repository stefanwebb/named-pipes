"""© 2025–2026, Stefan Webb. Some Rights Reserved.

Except where otherwise noted, this work is licensed under a
Creative Commons Attribution-ShareAlike 4.0 International License
https://creativecommons.org/licenses/by-sa/4.0/deed.en

Silero VAD (v6.x) via the ``silero-vad`` pip package.

* **Model**: Silero VAD v6 (the weights bundled in the ``silero-vad`` wheel;
  6.3 at the time of writing — see :attr:`SileroVAD.version`).
* **Licence**: MIT.
* **Frame**: 512 samples (32 ms) at 16 kHz, fixed. The model also sees the
  previous 64 samples as context, which this wrapper carries between calls.
* **Source**: https://github.com/snakers4/silero-vad, PyPI ``silero-vad``.
* **Backends**: ``backend="onnx"`` (default) drives the bundled
  ``silero_vad.onnx`` with onnxruntime directly from NumPy — no torch tensors
  on the hot path. ``backend="torch"`` uses the TorchScript model exactly as
  ``torch.hub.load("snakers4/silero-vad", "silero_vad")`` did in
  ``voxtral/stream.py`` (``model(torch.from_numpy(chunk), 16000).item()`` and
  ``model.reset_states()``). Both give the same probabilities to ~1e-5 (the
  torch backend is bit-identical to ``torch.hub``). Measured on Apple Silicon:
  ~60-65 us per frame for onnx, ~70-75 us for torch. The onnx path never
  imports torch (importing the ``silero_vad`` package would, and would also
  call ``torch.set_num_threads(1)`` process-wide).

Strengths (``Realtime ASR companion models.md``): the best documented noise
rejection among small VADs — v6 raised accuracy on ESC-50 noise-only clips
from 0.61 (v5) to 0.87 — and the one with controlled evidence behind it (VAD
gating in front of Whisper cut hallucinations from 21.3% to 0.2%, against
12.5% for WebRTC). Sub-millisecond per 32 ms frame on one CPU thread.
Default VAD in Pipecat, LiveKit and faster-whisper.

Weaknesses: music with voice-like instruments and very high-pitched voices;
whispered speech is often dropped (whispered WER 10.1% -> 51.4% when gating
Whisper). Accuracy depends on feeding exactly the native 512-sample frame
with carried state — an independent benchmark saw AUC fall from 0.92 at
32 ms to 0.63 when driven at 20 ms — which is why ``frame_samples`` is fixed.

Caveats: 16 kHz only here (the model supports 8 kHz with 256-sample frames,
but the pipeline is 16 kHz). The first frame after :meth:`reset` sees zero
context, as upstream does.
"""

from __future__ import annotations

import numpy as np

from named_pipes.stt.pipeline.base import VAD

_CONTEXT = 64
_FRAME = 512


def _bundled_path(name: str) -> str:
    """Path of a model file inside the installed silero-vad wheel.

    Located via the import spec so that ``silero_vad/__init__`` (which imports
    torch and calls ``torch.set_num_threads(1)`` process-wide) is not run.
    """
    import importlib.util
    from pathlib import Path

    spec = importlib.util.find_spec("silero_vad")
    if spec is None or not spec.submodule_search_locations:
        raise ModuleNotFoundError("silero_vad")
    path = Path(next(iter(spec.submodule_search_locations))) / "data" / name
    if not path.exists():
        raise FileNotFoundError(f"{path} (is silero-vad >= 6 installed?)")
    return str(path)


class SileroVAD(VAD):
    """Silero VAD v6, 512-sample frames, ONNX Runtime or TorchScript backend.

    Options:
        backend: ``"onnx"`` (default) or ``"torch"``.
        opset: ONNX opset of the bundled model, 16 (default) or 15.
        num_threads: ONNX Runtime intra-op threads (default 1).
        torch_threads: if set, ``torch.set_num_threads`` for the torch
            backend (process-wide, so off by default).

    ``model`` may be a path to a custom ``.onnx`` / ``.jit`` file; any other
    value (e.g. the registry's informational ``"silero-vad v6"``) selects the
    weights bundled with the installed package.
    """

    frame_samples = _FRAME

    def __init__(
        self,
        model: str | None = None,
        backend: str = "onnx",
        opset: int = 16,
        num_threads: int = 1,
        torch_threads: int | None = None,
        **_options,
    ):
        if backend not in ("onnx", "torch"):
            raise ValueError(f"backend must be 'onnx' or 'torch', got {backend!r}")
        self.model = model
        self.backend = backend
        self.opset = int(opset)
        self.num_threads = int(num_threads)
        self.torch_threads = torch_threads
        self.version: str | None = None
        self._sess = None
        self._jit = None
        self._torch = None
        self._sr = np.array(16000, dtype=np.int64)
        self._state = np.zeros((2, 1, 128), dtype=np.float32)
        self._x = np.zeros((1, _CONTEXT + _FRAME), dtype=np.float32)

    # ------------------------------------------------------------------

    def _custom_path(self, suffix: str) -> str | None:
        m = self.model or ""
        return m if m.endswith(suffix) else None

    def load(self) -> None:
        if self._sess is not None or self._jit is not None:
            return
        try:
            from importlib.metadata import version

            self.version = version("silero-vad")
        except Exception:  # noqa: BLE001 - metadata is informational only
            self.version = None

        if self.backend == "onnx":
            try:
                import onnxruntime as ort
            except ImportError as e:  # pragma: no cover - env specific
                raise ImportError(
                    "SileroVAD(backend='onnx') needs onnxruntime: pip install onnxruntime"
                ) from e
            path = self._custom_path(".onnx")
            if path is None:
                name = (
                    "silero_vad.onnx"
                    if self.opset == 16
                    else f"silero_vad_16k_op{self.opset}.onnx"
                )
                try:
                    path = _bundled_path(name)
                except ModuleNotFoundError as e:
                    raise ImportError(
                        "SileroVAD needs the silero-vad package: pip install silero-vad"
                    ) from e
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = self.num_threads
            opts.inter_op_num_threads = 1
            self._sess = ort.InferenceSession(
                path, sess_options=opts, providers=["CPUExecutionProvider"]
            )
            self._feeds_sr = "sr" in {i.name for i in self._sess.get_inputs()}
        else:
            try:
                import torch
            except ImportError as e:  # pragma: no cover
                raise ImportError("SileroVAD(backend='torch') needs torch") from e
            self._torch = torch
            if self.torch_threads:
                torch.set_num_threads(int(self.torch_threads))
            path = self._custom_path(".jit")
            if path is None:
                try:
                    path = _bundled_path("silero_vad.jit")
                except ModuleNotFoundError as e:
                    raise ImportError(
                        "SileroVAD needs the silero-vad package: pip install silero-vad"
                    ) from e
            self._jit = torch.jit.load(path, map_location="cpu")
            self._jit.eval()
        self.reset()

    def reset(self) -> None:
        self._state = np.zeros((2, 1, 128), dtype=np.float32)
        self._x = np.zeros((1, _CONTEXT + _FRAME), dtype=np.float32)
        if self._jit is not None:
            self._jit.reset_states()

    def __call__(self, frame: np.ndarray) -> float:
        frame = np.asarray(frame, dtype=np.float32).reshape(-1)
        if frame.shape[0] != _FRAME:
            raise ValueError(
                f"SileroVAD expects {_FRAME}-sample frames, got {frame.shape[0]}"
            )
        if self._jit is not None:
            torch = self._torch
            with torch.no_grad():
                return float(self._jit(torch.from_numpy(frame.copy()), 16000).item())
        if self._sess is None:
            raise RuntimeError("SileroVAD.load() has not been called")
        # [context(64) | frame(512)]; the next context is this window's tail.
        x = self._x
        x[0, _CONTEXT:] = frame
        feeds = {"input": x, "state": self._state}
        if self._feeds_sr:
            feeds["sr"] = self._sr
        out, state = self._sess.run(None, feeds)
        self._state = state
        x[0, :_CONTEXT] = frame[-_CONTEXT:]
        return float(out[0, 0])

    def describe(self) -> dict:
        d = super().describe()
        d.update(backend=self.backend, version=self.version)
        return d
