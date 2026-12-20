"""© 2025–2026, Stefan Webb. Some Rights Reserved.

Except where otherwise noted, this work is licensed under a
Creative Commons Attribution-ShareAlike 4.0 International License
https://creativecommons.org/licenses/by-sa/4.0/deed.en

NVIDIA Frame-VAD Multilingual MarbleNet v2.0, re-implemented in NumPy.

* **Model**: ``nvidia/Frame_VAD_Multilingual_MarbleNet_v2.0`` — a MarbleNet
  (1-D time-channel separable conv) encoder, 6 Jasper blocks, plus a linear
  per-frame classifier; 91.5K parameters; trained on English, French, German,
  Mandarin, Russian and Spanish plus noise/music/non-speech sets.
* **Licence**: **NVIDIA Open Model License** (not OSI open source; commercial
  use allowed, with attribution and NVIDIA's terms — read it before shipping:
  https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-license/).
* **Frame**: 20 ms (320 samples) per output; features are 80-bin log-mel at a
  10 ms hop, the encoder's first block has stride 2.
* **Source**: https://huggingface.co/nvidia/Frame_VAD_Multilingual_MarbleNet_v2.0
  (``frame_vad_multilingual_marblenet_v2.0.nemo``).

Runtime. NeMo does not support macOS, so this module reads the ``.nemo``
archive directly (a tar of ``model_config.yaml`` + a torch ``state_dict``),
takes the exact STFT window and mel filterbank NeMo stored in the checkpoint
(``preprocessor.featurizer.window`` / ``.fb``), folds BatchNorm into the 1x1
convs and runs the network in NumPy — no NeMo, no ONNX export. Reading the
``.ckpt`` needs torch once; the converted arrays are cached as ``.npz`` (under
``~/.cache/named_pipes/marblenet``) so later loads skip torch. The front end
mirrors NeMo's ``FilterbankFeatures`` (pre-emphasis 0.97, centred STFT
n_fft 512 / win 400 / hop 160 with zero padding, power spectrum, log(x +
2^-24), no normalisation, no dither at inference); its features match
``torch.stft`` + the stored filterbank to 7e-5, and given the same features the
logits match the community ONNX export ``TigreGotico/frame-vad-marblenet-onnx``
(whose weights are the official ones) to 1.4e-6. Beware
``quangnd58/frame-vad-multilingual-marblenet-v2-onnx``: none of its weights
match the HF ``.nemo`` checkpoint (logits differ by up to 2.6).

Streaming. MarbleNet is **not causal**: its symmetric kernels see about
±1.4 s. NeMo runs it offline over whole files. Here every call appends 20 ms,
computes the two new mel frames incrementally, re-runs the encoder over a
sliding window of ``context_ms`` of history (default 1500 ms) and returns the
output ``lookahead_ms`` behind the newest frame (default 0). Frames newer than
the audio are zero-padded exactly as NeMo pads the end of a file, so with
``lookahead_ms=0`` the newest output is judged without right context and is
less reliable than offline numbers; ``lookahead_ms=100``-``200`` trades that
much added latency (all VAD transitions arrive late, like SAVA's lookahead)
for accuracy. Even at 0 there is 6 ms of inherent lag: the newest 20 ms
output depends on a mel frame centred 10 ms before the end of the audio.

Strengths (``Realtime ASR companion models.md``): tiny (91.5K params),
multilingual, trained with heavy noise/music augmentation, 20 ms frames.
Weaknesses: no head-to-head benchmark against Silero/TEN has been published;
the date is not on the model card; the licence is NVIDIA's own; and the
sliding-window streaming used here costs far more per frame than a recurrent
VAD (the whole window is recomputed every 20 ms).
"""

from __future__ import annotations

import hashlib
import os
import tarfile
from pathlib import Path

import numpy as np

from named_pipes import models
from named_pipes.stt.pipeline.base import VAD

_HOP = 160
_FRAME = 320  # 2 mel hops per output frame
_NFFT = 512
_LOG_GUARD = 2.0**-24
_BN_EPS = 1e-3  # NeMo JasperBlock BatchNorm1d eps
_NEMO_FILE = "frame_vad_multilingual_marblenet_v2.0.nemo"


def _cache_dir() -> Path:
    return (
        Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
        / "named_pipes"
        / "marblenet"
    )


def _resolve_nemo(model: str | None) -> Path:
    m = model or "nvidia/Frame_VAD_Multilingual_MarbleNet_v2.0"
    p = Path(m).expanduser()
    if p.is_file():
        return p
    if p.is_dir():
        cands = sorted(p.glob("*.nemo"))
        if not cands:
            raise FileNotFoundError(f"no .nemo file in {p}")
        return cands[0]
    from huggingface_hub import hf_hub_download

    # A model the registry lists is always the revision it pins.
    return Path(hf_hub_download(m, _NEMO_FILE, **models.pin(m)))


def _convert(nemo: Path) -> dict[str, np.ndarray]:
    """Read the .nemo archive -> BN-folded NumPy arrays (needs torch, yaml)."""
    import io

    import torch
    import yaml

    with tarfile.open(nemo) as tar:
        members = {Path(m.name).name: m for m in tar.getmembers() if m.isfile()}
        cfg = yaml.safe_load(tar.extractfile(members["model_config.yaml"]).read())
        sd = torch.load(
            io.BytesIO(tar.extractfile(members["model_weights.ckpt"]).read()),
            map_location="cpu",
            weights_only=True,
        )
    sd = {
        k: v.float().numpy()
        for k, v in sd.items()
        if not k.endswith("num_batches_tracked")
    }
    pre = cfg["preprocessor"]
    if int(pre.get("n_fft", 512)) != _NFFT or float(pre["window_stride"]) != 0.01:
        raise ValueError(f"unexpected preprocessor config: {pre}")
    norm = pre.get("normalize")
    if norm not in (None, "None", "NA", "", False):
        raise ValueError(f"feature normalisation {norm!r} is not implemented")

    def bn(prefix):
        s = sd[prefix + ".weight"] / np.sqrt(sd[prefix + ".running_var"] + _BN_EPS)
        return s, sd[prefix + ".bias"] - sd[prefix + ".running_mean"] * s

    out: dict[str, np.ndarray] = {
        "window": sd["preprocessor.featurizer.window"],
        "fb": sd["preprocessor.featurizer.fb"][0],
        "dec_w": sd["decoder.layer0.weight"],
        "dec_b": sd["decoder.layer0.bias"],
    }
    blocks = cfg["encoder"]["jasper"]
    meta = []
    for bi, b in enumerate(blocks):
        pre_ = f"encoder.encoder.{bi}."
        k, stride, dil = int(b["kernel"][0]), int(b["stride"][0]), int(b["dilation"][0])
        sep = bool(b.get("separable", False))
        idx = 0
        for r in range(int(b["repeat"])):
            if sep:
                dw = sd[f"{pre_}mconv.{idx}.conv.weight"][:, 0, :]  # (C, k)
                pw = sd[f"{pre_}mconv.{idx + 1}.conv.weight"][:, :, 0]  # (O, C)
                s, sh = bn(f"{pre_}mconv.{idx + 2}")
                out[f"b{bi}r{r}_dw"] = dw
                idx += 3
            else:
                pw = sd[f"{pre_}mconv.{idx}.conv.weight"][:, :, 0]
                if k != 1:
                    raise ValueError("only 1x1 non-separable blocks are implemented")
                s, sh = bn(f"{pre_}mconv.{idx + 1}")
                idx += 2
            out[f"b{bi}r{r}_pw"] = pw * s[:, None]
            out[f"b{bi}r{r}_b"] = sh
            idx += 2  # activation + dropout between repeats
        has_res = bool(b.get("residual", False))
        if has_res:
            rw = sd[f"{pre_}res.0.0.conv.weight"][:, :, 0]
            s, sh = bn(f"{pre_}res.0.1")
            out[f"b{bi}_res_w"] = rw * s[:, None]
            out[f"b{bi}_res_b"] = sh
        meta.append([k, stride, dil, int(sep), int(b["repeat"]), int(has_res)])
    out["meta"] = np.array(meta, dtype=np.int64)
    return {
        k: np.ascontiguousarray(v, dtype=np.float32 if k != "meta" else np.int64)
        for k, v in out.items()
    }


def _load_arrays(nemo: Path) -> dict[str, np.ndarray]:
    st = nemo.stat()
    key = hashlib.sha1(
        f"{nemo.resolve()}:{st.st_size}:{int(st.st_mtime)}".encode()
    ).hexdigest()[:16]
    npz = _cache_dir() / f"{key}.npz"
    if npz.exists():
        with np.load(npz) as z:
            return {k: z[k] for k in z.files}
    arrays = _convert(nemo)
    try:
        npz.parent.mkdir(parents=True, exist_ok=True)
        np.savez(npz, **arrays)
    except OSError:
        pass
    return arrays


class _Encoder:
    """MarbleNet encoder + decoder on a [80, T] log-mel window (NumPy)."""

    def __init__(self, a: dict[str, np.ndarray]):
        self.a = a
        self.meta = [tuple(int(x) for x in row) for row in a["meta"]]

    @staticmethod
    def _dwconv(x: np.ndarray, w: np.ndarray, stride: int, dil: int) -> np.ndarray:
        k = w.shape[1]
        pad = dil * (k - 1) // 2
        xp = np.pad(x, ((0, 0), (pad, pad)))
        win = np.lib.stride_tricks.sliding_window_view(xp, dil * (k - 1) + 1, axis=1)
        if dil > 1:
            win = win[:, :, ::dil]
        if stride > 1:
            win = win[:, ::stride, :]
        return np.einsum("ctk,ck->ct", win, w, optimize=True)

    def logits(self, mel: np.ndarray) -> np.ndarray:
        a = self.a
        x = mel
        for bi, (_k, stride, dil, sep, repeat, has_res) in enumerate(self.meta):
            inp = x
            h = x
            for r in range(repeat):
                if sep:
                    h = self._dwconv(
                        h, a[f"b{bi}r{r}_dw"], stride if r == 0 else 1, dil
                    )
                h = a[f"b{bi}r{r}_pw"] @ h + a[f"b{bi}r{r}_b"][:, None]
                if r < repeat - 1:
                    h = np.maximum(h, 0.0)
            if has_res:
                h = h + a[f"b{bi}_res_w"] @ inp + a[f"b{bi}_res_b"][:, None]
            x = np.maximum(h, 0.0)
        return (a["dec_w"] @ x + a["dec_b"][:, None]).T  # (T', 2)


class MarbleNetVAD(VAD):
    """NVIDIA Frame-VAD MarbleNet v2.0, 20 ms frames, sliding-window streaming.

    Options:
        context_ms: history kept in the encoder window (default 1500).
        lookahead_ms: how far behind the newest 20 ms frame the returned
            probability is taken, multiple of 20 (default 0).
    """

    frame_samples = _FRAME

    def __init__(
        self,
        model: str | None = None,
        context_ms: int = 1500,
        lookahead_ms: int = 0,
        **_options,
    ):
        if lookahead_ms % 20 or lookahead_ms < 0:
            raise ValueError("lookahead_ms must be a non-negative multiple of 20")
        self.model = model or "nvidia/Frame_VAD_Multilingual_MarbleNet_v2.0"
        self.lookahead = lookahead_ms // 20
        self.context = max(1, int(context_ms) // 20)
        self._enc = None

    def load(self) -> None:
        if self._enc is not None:
            return
        arrays = _load_arrays(_resolve_nemo(self.model))
        self._enc = _Encoder(arrays)
        self._fb = arrays["fb"]  # (80, 257)
        w = np.zeros(_NFFT, dtype=np.float32)
        win = arrays["window"]
        off = (_NFFT - len(win)) // 2  # torch.stft centres a short window
        w[off : off + len(win)] = win
        self._win512 = w
        self._half = len(win) // 2  # 200: samples either side of a frame centre
        self.reset()

    def reset(self) -> None:
        self._last_x = 0.0
        # Pre-emphasised samples; index 0 of the buffer is absolute sample _y0.
        self._y = np.zeros(0, dtype=np.float32)
        self._y0 = 0
        self._n = 0  # total samples received
        self._t = 0  # next mel frame index to compute
        self._mel: list[np.ndarray] = []
        self._mel0 = 0  # absolute index of _mel[0] (kept even)

    def _mel_frame(self, t: int) -> np.ndarray:
        c = t * _HOP
        lo, hi = c - _NFFT // 2, c + _NFFT // 2
        seg = np.zeros(_NFFT, dtype=np.float32)
        a, b = max(lo, self._y0), min(hi, self._y0 + len(self._y))
        if b > a:
            seg[a - lo : b - lo] = self._y[a - self._y0 : b - self._y0]
        spec = np.fft.rfft(seg * self._win512)
        power = spec.real**2 + spec.imag**2
        return np.log(self._fb @ power + _LOG_GUARD).astype(np.float32)

    def __call__(self, frame: np.ndarray) -> float:
        if self._enc is None:
            raise RuntimeError("MarbleNetVAD.load() has not been called")
        x = np.asarray(frame, dtype=np.float32).reshape(-1)
        if x.shape[0] != _FRAME:
            raise ValueError(
                f"MarbleNetVAD expects {_FRAME}-sample frames, got {x.shape[0]}"
            )
        y = np.empty_like(x)
        y[0] = x[0] - 0.97 * self._last_x
        y[1:] = x[1:] - 0.97 * x[:-1]
        self._last_x = float(x[-1])
        self._y = np.concatenate([self._y, y])
        self._n += len(x)
        # A centred frame t is complete once samples up to t*hop + half exist.
        while self._t * _HOP + self._half <= self._n:
            self._mel.append(self._mel_frame(self._t))
            self._t += 1
        keep = _NFFT  # samples needed for the next frames
        if len(self._y) > keep + _FRAME:
            drop = len(self._y) - keep
            self._y = self._y[drop:]
            self._y0 += drop
        max_mel = 2 * (self.context + self.lookahead + 1)
        if len(self._mel) > max_mel:
            drop = len(self._mel) - max_mel
            drop += drop % 2  # keep the window aligned to output frame pairs
            del self._mel[:drop]
            self._mel0 += drop
        if not self._mel:
            return 0.0
        mel = np.stack(self._mel, axis=1)
        logits = self._enc.logits(mel)
        i = max(0, logits.shape[0] - 1 - self.lookahead)
        z = logits[i]
        return float(1.0 / (1.0 + np.exp(z[0] - z[1])))

    def describe(self) -> dict:
        d = super().describe()
        d.update(lookahead_ms=20 * self.lookahead, context_ms=20 * self.context)
        return d
