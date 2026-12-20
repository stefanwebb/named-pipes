"""© 2025–2026, Stefan Webb. Some Rights Reserved.

Except where otherwise noted, this work is licensed under a
Creative Commons Attribution-ShareAlike 4.0 International License
https://creativecommons.org/licenses/by-sa/4.0/deed.en

Silero VAD ported to MLX, via mlx-audio.

* **Model**: Silero VAD (16 kHz branch) on ``mlx_audio.vad.models.silero_vad``.
  Two weight sources:

  - ``model="silero-vad"`` (this class's default): the **v6** weights bundled in
    the ``silero-vad`` wheel (``silero_vad/data/silero_vad_16k.safetensors``),
    re-laid-out for MLX at load time. Matches the ONNX v6 model to max
    |dp| 1e-5 on the MLX CPU stream (8e-3 on Metal) over our test scene.
  - ``model="mlx-community/silero-vad"`` (mlx-audio's own default): converted
    from ``onnx-community/silero-vad``, last updated December 2024, i.e. Silero
    **v5**. It differs from v6 by mean |dp| 0.058 (max 0.88) on the same
    scene. Note: on our *synthetic* scene (white/pink noise, harmonic tones) v5
    actually rejected the tones better (mean p 0.01 vs 0.20 for v6) at equal
    AUC; v6's documented gain is on real-world ESC-50 noise (0.61 -> 0.87), so
    A/B on in-domain audio before preferring either.
* **Licence**: MIT (Silero); mlx-audio is MIT.
* **Frame**: 512 samples (32 ms) at 16 kHz plus 64 samples of carried context,
  identical framing to :class:`named_pipes.stt.vad.silero.SileroVAD`.
* **Source**: https://github.com/Blaizzy/mlx-audio
  (``mlx_audio/vad/models/silero_vad``), https://huggingface.co/mlx-community/silero-vad.

Strengths/weaknesses are Silero's (see ``silero.py`` and ``Realtime ASR
companion models.md``): best documented noise rejection among small VADs,
weak on voice-like music, very high voices and whispers, and sensitive to
being driven at anything other than its native 32 ms frame.

Caveats: on a ~2 MB LSTM model the Metal dispatch and the GPU->CPU sync that
``float(prob)`` forces cost more than the arithmetic: measured ~600-700 us per
frame on Metal vs ~150 us on the MLX CPU stream (default) vs ~65 us for the
ONNX Runtime backend of ``silero``. The point of this variant is keeping the
stack in MLX (no onnxruntime/torch import), not speed. It must be
called from the pipeline thread only (MLX/Metal is not safe to drive from
several threads).
"""

from __future__ import annotations

import numpy as np

from named_pipes import models
from named_pipes.stt.pipeline.base import VAD

_FRAME = 512
_CONTEXT = 64
#: ``model`` values that select the v6 weights bundled with the silero-vad wheel.
_PIP_ALIASES = ("silero-vad", "silero-vad v6", "pip")


class SileroMLXVAD(VAD):
    """Silero VAD running on MLX.

    ``model``: ``"silero-vad"`` (also ``None``/``"pip"``) loads the v6 weights
    bundled in the ``silero-vad`` wheel into mlx-audio's network; anything else
    is a Hugging Face repo / local dir for ``mlx_audio.vad.load`` (e.g.
    ``"mlx-community/silero-vad"``, which is Silero **v5**).

    Option ``device``: ``"cpu"`` (default; MLX CPU stream, ~2x faster than
    Metal for a model this small) or ``"gpu"`` (Metal).
    """

    frame_samples = _FRAME

    def __init__(self, model: str | None = None, device: str = "cpu", **_options):
        self.model = model or "silero-vad"
        if device not in ("gpu", "cpu"):
            raise ValueError(f"device must be 'gpu' or 'cpu', got {device!r}")
        self.device = device
        self._net = None
        self._mx = None
        self._state = None
        self._context = None

    def load(self) -> None:
        if self._net is not None:
            return
        try:
            import mlx.core as mx
        except ImportError as e:
            raise ImportError(
                "SileroMLXVAD needs mlx-audio: pip install mlx-audio"
            ) from e
        self._mx = mx
        if self.model in _PIP_ALIASES:
            self._branch = self._load_pip_v6()
        else:
            try:
                from mlx_audio.vad import load as load_vad
            except ImportError as e:
                raise ImportError(
                    "SileroMLXVAD needs mlx-audio: pip install mlx-audio"
                ) from e
            net = load_vad(self.model, **models.pin(self.model))
            if not hasattr(net, "vad_16k"):
                raise ValueError(
                    f"{self.model!r} did not load as a Silero VAD model (got {type(net).__name__})"
                )
            self._branch = net.vad_16k
        self._net = self._branch
        self._dev = mx.cpu if self.device == "cpu" else mx.gpu
        self.reset()

    def _load_pip_v6(self):
        """Build the mlx-audio 16 kHz branch from the v6 safetensors that ship
        inside the ``silero-vad`` wheel (``silero_vad_16k.safetensors``)."""
        mx = self._mx
        try:
            from mlx_audio.vad.models.silero_vad import BranchConfig
            from mlx_audio.vad.models.silero_vad.silero_vad import SileroVADBranch
            from safetensors.numpy import load_file
        except ImportError as e:
            raise ImportError(
                "SileroMLXVAD(model='silero-vad') needs mlx-audio, safetensors and the "
                "silero-vad package (for its bundled v6 weights)"
            ) from e
        # Locate the file without importing silero_vad (its __init__ imports torch).
        import importlib.util
        from pathlib import Path

        spec = importlib.util.find_spec("silero_vad")
        path = None
        if spec is not None and spec.submodule_search_locations:
            path = (
                Path(next(iter(spec.submodule_search_locations)))
                / "data"
                / "silero_vad_16k.safetensors"
            )
        if path is None or not path.exists():
            raise ImportError(
                "SileroMLXVAD(model='silero-vad') needs the v6 weights from the silero-vad "
                "wheel (>= 6.3 ships silero_vad_16k.safetensors): pip install -U silero-vad. "
                "Or pass model='mlx-community/silero-vad' for the (v5) MLX conversion."
            )
        src = load_file(str(path))
        w = {}
        # PyTorch Conv1d is (out, in, k); MLX is (out, k, in).
        for k in ("conv1", "conv2", "conv3", "conv4", "final_conv"):
            w[f"{k}.weight"] = src[f"{k}.weight"].transpose(0, 2, 1)
            w[f"{k}.bias"] = src[f"{k}.bias"]
        w["stft_conv.weight"] = src["stft_conv.weight"].transpose(0, 2, 1)
        # Both use i, f, g, o gate order; MLX has a single fused bias.
        w["lstm.Wx"] = src["lstm_cell.weight_ih"]
        w["lstm.Wh"] = src["lstm_cell.weight_hh"]
        w["lstm.bias"] = src["lstm_cell.bias_ih"] + src["lstm_cell.bias_hh"]
        branch = SileroVADBranch(BranchConfig())
        branch.load_weights([(k, mx.array(v)) for k, v in w.items()], strict=True)
        mx.eval(branch.parameters())
        branch.eval()
        return branch

    def reset(self) -> None:
        self._state = None
        self._context = np.zeros(_CONTEXT, dtype=np.float32)

    def __call__(self, frame: np.ndarray) -> float:
        if self._net is None:
            raise RuntimeError("SileroMLXVAD.load() has not been called")
        frame = np.asarray(frame, dtype=np.float32).reshape(-1)
        if frame.shape[0] != _FRAME:
            raise ValueError(
                f"SileroMLXVAD expects {_FRAME}-sample frames, got {frame.shape[0]}"
            )
        mx = self._mx
        window = np.concatenate([self._context, frame])[None, :]
        with mx.stream(self._dev):
            prob, state = self._branch(mx.array(window), state=self._state)
            mx.eval(prob, state)
        self._state = state
        self._context = frame[-_CONTEXT:].copy()
        return float(prob.item())
