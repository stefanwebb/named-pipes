"""© 2025–2026, Stefan Webb. Some Rights Reserved.

Except where otherwise noted, this work is licensed under a
Creative Commons Attribution-ShareAlike 4.0 International License
https://creativecommons.org/licenses/by-sa/4.0/deed.en

FireRedVAD Stream-VAD (Xiaohongshu FireRedTeam).

* **Model**: ``Stream-VAD`` from ``FireRedTeam/FireRedVAD`` — a causal DFSMN
  (8 FSMN blocks, hidden 256, projection 128, 20-frame lookback, **no
  lookahead**; 0.57M params, 2.3 MB checkpoint) on 80-dim Kaldi fbank
  features with global CMVN.
* **Licence**: Apache-2.0 (weights and the ``fireredvad`` package). The
  NumPy forward pass below is a re-implementation of
  ``fireredvad/core/detect_model.py`` (Copyright 2026 Xiaohongshu, Apache-2.0)
  for the cached single-frame case.
* **Frame**: 10 ms hop (160 samples) over 25 ms windows. The first
  probability is available after 400 samples (the third call; calls before
  that return 0.0), and each probability describes the 25 ms window ending at
  the current sample, i.e. it is centred ~7.5 ms behind it.
* **Source**: https://github.com/FireRedTeam/FireRedVAD (PyPI ``fireredvad``),
  weights https://huggingface.co/FireRedTeam/FireRedVAD (``Stream-VAD/``).
* **Backends**: ``backend="numpy"`` (default) runs the network in NumPy with
  per-layer ring buffers — no torch on the hot path; ``backend="torch"`` calls
  ``fireredvad.core.detect_model.DetectModel`` with its own caches, exactly as
  ``FireRedStreamVad.detect_frame`` does. Both share the feature pipeline
  (``kaldi_native_fbank.OnlineFbank`` + the checkpoint's ``cmvn.ark``) and
  agree to ~1e-6. Loading the ``.pth.tar`` checkpoint needs torch once; the
  NumPy backend caches the converted weights under
  ``~/.cache/named_pipes/firered`` so later loads skip torch.

This returns the model's raw per-frame probability. Upstream's
``StreamVadPostprocessor`` (5-frame smoothing, threshold 0.3-0.5, min speech /
silence frames) is *not* applied — the engine does onset/offset logic.

Strengths (``Realtime ASR companion models.md``): strictly causal 10 ms
frames; FireRed's own tables lead (AUC 99.60 for the non-streaming model vs
97.99 for Silero on an unreleased 102-language set; 97.57% F1); a sibling
audio-event model separates speech, singing and music.

Weaknesses: rankings flip with the author — Silero's wiki puts the streaming
model at 0.93 multi-domain ROC-AUC and **0.39 on ESC-50 noise-only clips**
(Silero v6: 0.97 / 0.87), independent runs place it mid-pack, and a Rust
wrapper measured ~15x Silero's real-time factor. Upstream suggests a low
threshold (0.3-0.4); with the engine's default ``vad_threshold=0.5`` expect
more misses on quiet speech.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

import numpy as np

from named_pipes import models
from named_pipes.stt.pipeline.base import VAD

_HOP = 160
_WIN = 400
_SUBDIR = "Stream-VAD"


def _resolve_model_dir(model: str | None) -> Path:
    m = model or "FireRedTeam/FireRedVAD"
    p = Path(m).expanduser()
    if p.is_dir():
        return p / _SUBDIR if (p / _SUBDIR / "model.pth.tar").exists() else p
    from huggingface_hub import snapshot_download

    # A model the registry lists is always the revision it pins.
    snap = Path(snapshot_download(m, allow_patterns=[f"{_SUBDIR}/*"], **models.pin(m)))
    return snap / _SUBDIR


def _read_cmvn(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Kaldi global CMVN stats -> (means, inverse std), as fireredvad.CMVN."""
    import kaldiio

    stats = np.asarray(kaldiio.load_mat(str(path)), dtype=np.float64)
    dim = stats.shape[-1] - 1
    count = stats[0, dim]
    mean = stats[0, :dim] / count
    var = np.maximum(stats[1, :dim] / count - mean * mean, 1e-20)
    return mean.astype(np.float32), (1.0 / np.sqrt(var)).astype(np.float32)


def _load_weights(model_dir: Path) -> dict[str, np.ndarray]:
    ckpt = model_dir / "model.pth.tar"
    st = ckpt.stat()
    key = f"{ckpt.resolve()}:{st.st_size}:{int(st.st_mtime)}"
    npz = (
        Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
        / "named_pipes"
        / "firered"
        / f"{hashlib.sha1(key.encode()).hexdigest()[:16]}.npz"
    )
    if npz.exists():
        with np.load(npz) as z:
            return {k: z[k] for k in z.files}
    import argparse

    import torch

    # The checkpoint pickles its hyper-parameters as an argparse.Namespace;
    # allow just that instead of unpickling arbitrary objects.
    with torch.serialization.safe_globals([argparse.Namespace]):
        pkg = torch.load(str(ckpt), map_location="cpu", weights_only=True)
    args = pkg["args"]
    if getattr(args, "N2", 0) != 0:
        raise ValueError(
            "FireRedVAD checkpoint has lookahead (N2>0); only the causal Stream-VAD is supported"
        )
    w = {k: v.detach().float().numpy() for k, v in pkg["model_state_dict"].items()}
    w["__N1__"] = np.array(args.N1)
    w["__S1__"] = np.array(args.S1)
    try:
        npz.parent.mkdir(parents=True, exist_ok=True)
        np.savez(npz, **w)
    except OSError:
        pass
    return w


class _NumpyDFSMN:
    """Single-frame cached forward of fireredvad's DetectModel (causal only)."""

    def __init__(self, w: dict[str, np.ndarray]):
        n1 = int(w["__N1__"])
        if int(w["__S1__"]) != 1:
            raise ValueError("only lookback stride 1 is implemented")
        self.n1 = n1
        f32 = lambda a: np.ascontiguousarray(a, dtype=np.float32)
        self.W1, self.b1 = f32(w["dfsmn.fc1.0.weight"]), f32(w["dfsmn.fc1.0.bias"])
        self.W2, self.b2 = f32(w["dfsmn.fc2.0.weight"]), f32(w["dfsmn.fc2.0.bias"])
        # Depthwise lookback filters, (P, N1): tap k multiplies x[t - (N1-1) + k].
        filt = [f32(w["dfsmn.fsmn1.lookback_filter.weight"][:, 0, :])]
        self.blocks = []
        i = 0
        while f"dfsmn.fsmns.{i}.fc1.0.weight" in w:
            pre = f"dfsmn.fsmns.{i}."
            self.blocks.append(
                (
                    f32(w[pre + "fc1.0.weight"]),
                    f32(w[pre + "fc1.0.bias"]),
                    f32(w[pre + "fc2.weight"]),
                )
            )
            filt.append(f32(w[pre + "fsmn.lookback_filter.weight"][:, 0, :]))
            i += 1
        self.filt = np.stack(filt)  # (L, P, N1)
        self.Wd, self.bd = f32(w["dfsmn.dnns.0.weight"]), f32(w["dfsmn.dnns.0.bias"])
        if "dfsmn.dnns.3.weight" in w:
            raise ValueError("only M=1 DNN layer is implemented")
        self.Wo, self.bo = f32(w["out.weight"][0]), float(w["out.bias"][0])
        self.P = self.W2.shape[0]
        self.reset()

    def reset(self) -> None:
        # Per-FSMN-layer history of its inputs, oldest first, current last.
        self.buf = np.zeros((self.filt.shape[0], self.P, self.n1), dtype=np.float32)

    def _fsmn(self, layer: int, p: np.ndarray) -> np.ndarray:
        b = self.buf[layer]
        b[:, :-1] = b[:, 1:]
        b[:, -1] = p
        return p + np.einsum("pk,pk->p", self.filt[layer], b)

    def __call__(self, x: np.ndarray) -> float:
        h = np.maximum(self.W1 @ x + self.b1, 0.0)
        p = np.maximum(self.W2 @ h + self.b2, 0.0)
        m = self._fsmn(0, p)
        for li, (Wa, ba, Wb) in enumerate(self.blocks, start=1):
            h = np.maximum(Wa @ m + ba, 0.0)
            m = self._fsmn(li, Wb @ h) + m
        h = np.maximum(self.Wd @ m + self.bd, 0.0)
        z = float(self.Wo @ h) + self.bo
        return float(1.0 / (1.0 + np.exp(-z)))


class FireRedVAD(VAD):
    """FireRedVAD Stream-VAD, 10 ms causal frames.

    ``model``: HF repo id (default ``FireRedTeam/FireRedVAD``) or a local
    directory containing ``model.pth.tar`` + ``cmvn.ark`` (or the repo root).
    Options: ``backend`` = ``"numpy"`` (default) or ``"torch"``;
    ``torch_threads`` sets ``torch.set_num_threads`` (process-wide) for the
    torch backend — with torch's default intra-op pool, single-frame calls on
    this tiny network are dominated by thread wake-ups (measured ~30 ms/frame
    with 4 threads vs ~1.5 ms with 1, against ~70 us for NumPy).
    """

    frame_samples = _HOP

    def __init__(
        self,
        model: str | None = None,
        backend: str = "numpy",
        torch_threads: int | None = None,
        **_options,
    ):
        if backend not in ("numpy", "torch"):
            raise ValueError(f"backend must be 'numpy' or 'torch', got {backend!r}")
        self.model = model or "FireRedTeam/FireRedVAD"
        self.backend = backend
        self.torch_threads = torch_threads
        self._net = None
        self._fbank = None

    def load(self) -> None:
        if self._net is not None:
            return
        try:
            import kaldi_native_fbank as knf
            import kaldiio  # noqa: F401
        except ImportError as e:
            raise ImportError(
                "FireRedVAD needs kaldi-native-fbank and kaldiio: pip install fireredvad"
            ) from e
        self._knf = knf
        model_dir = _resolve_model_dir(self.model)
        for f in ("model.pth.tar", "cmvn.ark"):
            if not (model_dir / f).exists():
                raise FileNotFoundError(f"{model_dir / f} not found")
        self._mean, self._istd = _read_cmvn(model_dir / "cmvn.ark")
        opts = knf.FbankOptions()
        opts.frame_opts.samp_freq = 16000
        opts.frame_opts.frame_length_ms = 25
        opts.frame_opts.frame_shift_ms = 10
        opts.frame_opts.dither = 0.0
        opts.frame_opts.snip_edges = True
        opts.mel_opts.num_bins = 80
        self._fbank_opts = opts
        if self.backend == "numpy":
            self._net = _NumpyDFSMN(_load_weights(model_dir))
        else:
            try:
                import torch
                from fireredvad.core.detect_model import DetectModel
            except ImportError as e:
                raise ImportError(
                    "FireRedVAD(backend='torch') needs torch and fireredvad"
                ) from e
            self._torch = torch
            if self.torch_threads:
                torch.set_num_threads(int(self.torch_threads))  # process-wide!
            self._net = DetectModel.from_pretrained(str(model_dir))
            self._caches = None
        self.reset()

    def reset(self) -> None:
        if self._net is None:
            return
        self._fbank = self._knf.OnlineFbank(self._fbank_opts)
        self._next = 0  # next fbank frame index to consume (absolute)
        self._popped = 0  # frames discarded from the fbank's store
        self._last = 0.0
        if self.backend == "numpy":
            self._net.reset()
        else:
            self._caches = None

    def _infer(self, feat: np.ndarray) -> float:
        if self.backend == "numpy":
            return self._net(feat)
        torch = self._torch
        x = torch.from_numpy(feat)[None, None, :]
        prob, self._caches = self._net.forward(x, caches=self._caches)
        return float(prob.reshape(-1)[-1])

    def __call__(self, frame: np.ndarray) -> float:
        if self._net is None:
            raise RuntimeError("FireRedVAD.load() has not been called")
        frame = np.asarray(frame, dtype=np.float32).reshape(-1)
        if frame.shape[0] != _HOP:
            raise ValueError(
                f"FireRedVAD expects {_HOP}-sample frames, got {frame.shape[0]}"
            )
        # fireredvad feeds int16-scaled samples to the fbank.
        self._fbank.accept_waveform(16000, (frame * 32768.0).tolist())
        ready = self._fbank.num_frames_ready
        while self._next < ready:
            feat = np.asarray(self._fbank.get_frame(self._next), dtype=np.float32)
            feat = (feat - self._mean) * self._istd
            self._last = self._infer(feat.astype(np.float32))
            self._next += 1
        # Keep the fbank's frame store bounded (pop() counts are cumulative).
        if self._next - self._popped > 64:
            self._fbank.pop(self._next - self._popped)
            self._popped = self._next
        return self._last

    def describe(self) -> dict:
        d = super().describe()
        d.update(backend=self.backend, causal=True)
        return d
