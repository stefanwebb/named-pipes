"""© 2025–2026, Stefan Webb. Some Rights Reserved.

Except where otherwise noted, this work is licensed under a
Creative Commons Attribution-ShareAlike 4.0 International License
https://creativecommons.org/licenses/by-sa/4.0/deed.en

RNNoise streaming denoiser (Xiph, BSD-3-Clause) via ``pyrnnoise``.

Model: RNNoise 0.2 — Valin's hybrid DSP/GRU suppressor (22 Bark-band gains
plus a pitch comb filter). Weights are compiled into the C library, so nothing
is downloaded. ``pyrnnoise`` (Apache-2.0 binding, ships prebuilt
``librnnoise`` for macOS arm64/x86-64, Linux and Windows) is used only for its
library; frames go straight to ``rnnoise_process_frame`` through ctypes, which
avoids the binding's ffmpeg/``audiolab`` resampling graph.

Native rate 48 kHz, 480-sample (10 ms) frames. The 16 kHz pipeline signal is
upsampled x3 and the output decimated x3 with a 97-tap windowed-sinc
low-pass (pure NumPy, streaming state), so each 160-sample block maps to
exactly one RNNoise frame. Delay = 10 ms block buffering + 20 ms RNNoise
analysis window (measured by cross-correlation) + 2 x 1 ms filter group delay
= 32 ms.

Cost on an Apple Silicon CPU: ~0.55 ms per 10 ms frame including the
resampling (~4.4 ms per 80 ms chunk, RTF ~0.055). ``last_speech_prob`` exposes
RNNoise's own per-frame voice probability. Synthetic tests: SI-SDR
+9.7/+7.3/+3.8 dB in white noise at 0/5/10 dB, ~0 to +2 dB in babble; it
colours clean speech noticeably (16 dB SI-SDR on clean input, vs 30-39 dB
for GTCRN/DPDFNet); energy-VAD triggers on non-speech noise fell from ~55% of
frames to ~6-7%.

Research: RNNoise is the long-standing open baseline (Pipecat ships it); it is
clearly weaker than 2025-26 models (DPDFNet, GTCRN/UL-UNAS) on non-stationary
noise and babble, and nothing below 8 kHz is lost by working at 16 kHz since
the recognizer never sees the upper band anyway. As with every generic
denoiser, keep it on the VAD/turn path, not in front of the recognizer.
"""

from __future__ import annotations

import contextlib
import ctypes
import importlib.util
import os
import platform

import numpy as np

from named_pipes.stt.pipeline.base import BufferedEnhancer, Denoiser

RN_RATE = 48000
RN_FRAME = 480
UP = RN_RATE // 16000
N_TAPS = 97


def _lowpass(
    n_taps: int = N_TAPS, cutoff_hz: float = 7600.0, sr: int = RN_RATE
) -> np.ndarray:
    """Windowed-sinc FIR low-pass (Blackman), unit DC gain."""
    m = np.arange(n_taps) - (n_taps - 1) / 2.0
    fc = cutoff_hz / sr
    h = 2 * fc * np.sinc(2 * fc * m) * np.blackman(n_taps)
    return (h / h.sum()).astype(np.float64)


class _StreamFIR:
    def __init__(self, h: np.ndarray):
        self.h = h
        self.reset()

    def reset(self) -> None:
        self._hist = np.zeros(len(self.h) - 1, dtype=np.float64)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        buf = np.concatenate([self._hist, x.astype(np.float64)])
        self._hist = buf[-(len(self.h) - 1) :]
        return np.convolve(buf, self.h, mode="valid")


def _load_lib():
    """Return pyrnnoise's ctypes ``librnnoise`` handle."""
    try:
        from pyrnnoise.rnnoise import lib

        return lib
    except ImportError as e:
        # pyrnnoise/__init__ pulls in audiolab/av; fall back to the bare library.
        spec = importlib.util.find_spec("pyrnnoise")
        if spec is None or not spec.submodule_search_locations:
            raise ImportError(
                "RNNoise needs the 'pyrnnoise' package: pip install pyrnnoise"
            ) from e
        d = next(iter(spec.submodule_search_locations))
        name = {"Darwin": "librnnoise.dylib", "Windows": "rnnoise.dll"}.get(
            platform.system(), "librnnoise.so"
        )
        lib = ctypes.CDLL(os.path.join(d, name))
        lib.rnnoise_create.argtypes = [ctypes.c_void_p]
        lib.rnnoise_create.restype = ctypes.c_void_p
        lib.rnnoise_destroy.argtypes = [ctypes.c_void_p]
        lib.rnnoise_process_frame.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
        ]
        lib.rnnoise_process_frame.restype = ctypes.c_float
        lib.rnnoise_get_frame_size.restype = ctypes.c_int
        return lib


class RNNoiseDenoiser(BufferedEnhancer, Denoiser):
    """RNNoise at 48 kHz behind a 16 kHz same-length interface.

    Options: ``mix`` (0-1, default 0) blends this much of the unprocessed
    48 kHz frame back in, a crude attenuation limit for when RNNoise eats
    quiet speech.
    """

    block_samples = RN_FRAME // UP  # 160 samples = 10 ms at 16 kHz

    def __init__(self, model: str | None = None, mix: float = 0.0, **_options):
        self.model = model or "rnnoise-0.2 (built into pyrnnoise)"
        self.mix = float(mix)
        self._lib = None
        self._state = None
        self._h = _lowpass()
        self._up = _StreamFIR(self._h)
        self._down = _StreamFIR(self._h)
        self.last_speech_prob: float | None = None
        group_delay_ms = 2 * 1000.0 * ((N_TAPS - 1) / 2) / RN_RATE
        self.delay_ms = 1000.0 * self.block_samples / 16000 + 20.0 + group_delay_ms
        super().__init__()
        self._in48 = np.zeros(RN_FRAME, dtype=np.float32)
        self._out48 = np.zeros(RN_FRAME, dtype=np.float32)
        self._dry_hist = np.zeros(2 * RN_FRAME, dtype=np.float64)

    def load(self) -> None:
        if self._lib is None:
            self._lib = _load_lib()
            if self._lib.rnnoise_get_frame_size() != RN_FRAME:
                raise RuntimeError("unexpected RNNoise frame size")
        if self._state is None:
            self._state = self._lib.rnnoise_create(None)

    def reset(self) -> None:
        super().reset()
        self._up.reset()
        self._down.reset()
        self._dry_hist = np.zeros(2 * RN_FRAME, dtype=np.float64)
        if self._state is not None and self._lib is not None:
            self._lib.rnnoise_destroy(self._state)
            self._state = self._lib.rnnoise_create(None)

    def close(self) -> None:
        if self._state is not None and self._lib is not None:
            self._lib.rnnoise_destroy(self._state)
        self._state = None

    def __del__(self):  # pragma: no cover - best effort
        with contextlib.suppress(Exception):
            self.close()

    def process(self, audio: np.ndarray) -> np.ndarray:
        if self._state is None:
            self.load()
        return super().process(audio)

    def process_block(self, block: np.ndarray) -> np.ndarray:
        up = np.zeros(RN_FRAME, dtype=np.float64)
        up[::UP] = block * UP  # zero-stuff; x3 restores passband gain
        x48 = self._up(up) * 32768.0
        self._in48[:] = x48
        p = self._lib.rnnoise_process_frame(
            self._state,
            self._out48.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            self._in48.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        self.last_speech_prob = float(p)
        y48 = self._out48.astype(np.float64)
        if self.mix > 0:
            # Align the dry frame with RNNoise's 20 ms (960-sample) output delay.
            dry = np.concatenate([self._dry_hist, x48])
            y48 = (1 - self.mix) * y48 + self.mix * dry[:RN_FRAME]
            self._dry_hist = dry[RN_FRAME:]
        y = self._down(y48 / 32768.0)[::UP]
        return np.clip(y, -1.0, 1.0).astype(np.float32)
