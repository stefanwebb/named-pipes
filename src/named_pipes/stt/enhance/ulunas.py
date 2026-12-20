"""© 2025–2026, Stefan Webb. Some Rights Reserved.

Except where otherwise noted, this work is licensed under a
Creative Commons Attribution-ShareAlike 4.0 International License
https://creativecommons.org/licenses/by-sa/4.0/deed.en

UL-UNAS streaming denoiser (ONNX Runtime, CPU).

Model: UL-UNAS — ultra-lightweight U-Net found by architecture search, the
successor to GTCRN from the same group (Rong et al., IEEE TASLP 2026,
arXiv 2503.00340). MIT licence (code and the DNS3-trained checkpoint, both in
https://github.com/Xiaobin-Rong/ul-unas). The frame-wise streaming ONNX export
(``ulunas_stream_simple.onnx``, 0.8 MB, added February 2026) takes one
257-bin STFT frame plus three flat state caches and returns a masked frame.

Native rate 16 kHz; 512-point periodic-Hann STFT with a 256-sample hop,
matching the reference ``torch.stft``/``torch.istft`` pipeline (window-squared
overlap-add normalisation). Delay 32 ms (16 ms block + 16 ms window
overlap), measured by cross-correlation. Cost on an Apple Silicon CPU (one
ORT thread): ~3.0 ms per 80 ms chunk (RTF ~0.04).

Evidence: the paper reports better PESQ/DNSMOS than GTCRN at similar
complexity on DNS3 (self-reported; no ASR results). On synthetic tests here
it lands between GTCRN and DPDFNet: SI-SDR +12.3/+10.5/+8.7 dB in white noise
at 0/5/10 dB, +3.0/+4.2/+3.8 dB in babble; it removes stationary noise for an
energy VAD but lets pink-noise bursts through. As with every generic denoiser, keep it on
the VAD/turn path, not in front of the recognizer.

The ONNX file is downloaded from the authors' GitHub repository pinned to
commit ``00f7c70`` and cached under ``~/.cache/named_pipes/models/ulunas``;
``model=`` accepts a local path.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from named_pipes import models
from named_pipes.stt.enhance._download import cache_root, download, fetch
from named_pipes.stt.pipeline.base import BufferedEnhancer, Denoiser

COMMIT = "00f7c700da43d38347f30a6ccebd86fcbc798e07"
URL = (
    f"https://raw.githubusercontent.com/Xiaobin-Rong/ul-unas/{COMMIT}"
    "/ulunas_onnx/onnx_models/{name}"
)
FILES = ("ulunas_stream_simple.onnx", "ulunas_stream.onnx")
N_FFT = 512
HOP = 256


class ULUNASDenoiser(BufferedEnhancer, Denoiser):
    block_samples = HOP

    def __init__(self, model: str | None = None, num_threads: int = 1, **_options):
        self.model = model or FILES[0]
        self.num_threads = int(num_threads)
        self._sess = None
        # torch.hann_window(512) is periodic.
        self.window = (0.5 - 0.5 * np.cos(2 * np.pi * np.arange(N_FFT) / N_FFT)).astype(
            np.float32
        )
        w2 = self.window**2
        self._env = (w2[:HOP] + w2[HOP:]).astype(np.float32)  # OLA normaliser for a hop
        self.delay_ms = 1000.0 * N_FFT / 16000
        super().__init__()
        self._reset_dsp()

    def resolve_model(self) -> Path:
        p = Path(str(self.model)).expanduser()
        if p.is_file():
            return p
        if self.model not in FILES:
            raise ValueError(
                f"unknown UL-UNAS model {self.model!r}; use {FILES} or a local path"
            )
        # A file the model registry lists comes from the address it gives and
        # is checked against its SHA-256; the other export is not.
        listed = models.download(f"ulunas/{self.model}")
        if listed is not None:
            return fetch(listed)
        return download(
            URL.format(name=self.model), cache_root() / "ulunas" / self.model
        )

    def load(self) -> None:
        if self._sess is not None:
            return
        import onnxruntime as ort

        so = ort.SessionOptions()
        so.intra_op_num_threads = self.num_threads
        so.inter_op_num_threads = 1
        so.log_severity_level = 3
        self._sess = ort.InferenceSession(
            str(self.resolve_model()),
            sess_options=so,
            providers=["CPUExecutionProvider"],
        )
        self._cache_shapes = {
            i.name: [d if isinstance(d, int) else 1 for d in i.shape]
            for i in self._sess.get_inputs()
            if i.name != "mix"
        }
        self._reset_dsp()

    def _reset_dsp(self) -> None:
        self._frame = np.zeros(N_FFT, dtype=np.float32)
        self._ola = np.zeros(N_FFT, dtype=np.float32)
        shapes = getattr(self, "_cache_shapes", {})
        self._caches = {k: np.zeros(s, dtype=np.float32) for k, s in shapes.items()}

    def reset(self) -> None:
        super().reset()
        self._reset_dsp()

    def process(self, audio: np.ndarray) -> np.ndarray:
        if self._sess is None:
            self.load()
        return super().process(audio)

    def process_block(self, block: np.ndarray) -> np.ndarray:
        self._frame = np.concatenate([self._frame[HOP:], block])
        spec = np.fft.rfft(self._frame * self.window)
        mix = np.stack([spec.real, spec.imag], -1).astype(np.float32)[None, :, None, :]
        outs = self._sess.run(None, {"mix": mix, **self._caches})
        enh = outs[0][0, :, 0, :]
        self._caches = {
            "conv_cache": outs[1],
            "tfa_cache": outs[2],
            "inter_cache": outs[3],
        }
        y = np.fft.irfft(enh[:, 0] + 1j * enh[:, 1], n=N_FFT).astype(np.float32)
        self._ola += y * self.window
        out = self._ola[:HOP] / self._env
        self._ola = np.concatenate([self._ola[HOP:], np.zeros(HOP, np.float32)])
        return out.astype(np.float32)
