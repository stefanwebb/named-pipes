"""© 2025–2026, Stefan Webb. Some Rights Reserved.

Except where otherwise noted, this work is licensed under a
Creative Commons Attribution-ShareAlike 4.0 International License
https://creativecommons.org/licenses/by-sa/4.0/deed.en

Hush (Weya AI) primary-speaker denoiser via the Weya NC native library.

Model: Hush — DeepFilterNet3 architecture (~1.8M parameters, 8 MB) retrained
on 10,000+ hours where 60% of samples carry a competing talker at 12-24 dB
SIR, so it also attenuates *quieter* background voices. Apache-2.0
(https://huggingface.co/weya-ai/hush, https://github.com/pulp-vision/Hush).
It is a denoiser that favours the dominant talker, not an enrolled
target-speaker isolator: a competing voice at similar level (0 dB SIR) is
mostly kept.

Runtime: Weya's prebuilt Rust library ``libweya_nc`` (DeepFilterNet's
``libdf`` + tract, C ABI) loads the ONNX bundle
``advanced_dfnet16k_model_best_onnx.tar.gz``. Native 16 kHz, 320-point FFT,
160-sample (10 ms) hop, no lookahead. Delay 20 ms (10 ms block buffering +
10 ms STFT overlap), measured by cross-correlation. Cost on an Apple Silicon
CPU: ~1.8 ms per 80 ms chunk (RTF ~0.02); loading ~0.5 s. Synthetic tests:
SI-SDR +11.6/+7.6/+2.2 dB in white noise at 0/5/10 dB (it plateaus around
12 dB and colours clean speech: 16 dB SI-SDR on clean input), +3.4/+4.2/+1.6
dB in babble; with one competing talker at 10 dB SIR +1.4 dB, at 0 dB SIR it
makes things worse (VoxLock: +10 to +14 dB).

Evidence: VoxLock's model card measures Hush at 12.09% WER on the Krisp Voice
Isolation Benchmark (unprocessed 23.21%, VoxLock 4.95%) and 33.00% on AMI
(unprocessed 33.03%) — i.e. useful against quiet background voices, no help
against close competing talkers.

Weights and library are downloaded from the authors' repositories pinned to
fixed revisions, and the native library's SHA-256 is checked before it is
loaded. Only macOS arm64 is pinned here; pass ``lib_path=`` for a library you
built from ``native/weya_nc_build`` (or for Linux/Windows) and ``model=`` for
a local bundle. ``atten_lim_db`` (default 100 = unlimited) caps suppression.
"""

from __future__ import annotations

import contextlib
import ctypes
import hashlib
import platform
from pathlib import Path

import numpy as np

from named_pipes.stt.enhance._download import cache_root, download
from named_pipes.stt.pipeline.base import BufferedEnhancer, Denoiser

HF_REVISION = "a55d932cbf6344d284ac985f21e7f6e5bc4d38a5"
GH_COMMIT = "9f6414e91461a8f4bdf9840c0cdcdcb7da986339"
BUNDLE = "advanced_dfnet16k_model_best_onnx.tar.gz"
BUNDLE_URL = f"https://huggingface.co/weya-ai/hush/resolve/{HF_REVISION}/onnx/{BUNDLE}"
BUNDLE_SHA256 = "45632ccaa82b71bb743d6caa7c78e983fe2f2790a3af7f6ec48e6ed7ba085df6"
LIBS = {
    # (system, machine): (file, sha256)
    ("Darwin", "arm64"): (
        "libweya_nc.dylib",
        "4bcd38634000d456ad68db4b6ff97fe4a462542aa65ac5f910fbf374ca33fbaa",
    ),
}
LIB_URL = f"https://raw.githubusercontent.com/pulp-vision/Hush/{GH_COMMIT}/deployment/lib/{{name}}"
FRAME = 160


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class HushDenoiser(BufferedEnhancer, Denoiser):
    block_samples = FRAME

    def __init__(
        self,
        model: str | None = None,
        lib_path: str | None = None,
        atten_lim_db: float = 100.0,
        **_options,
    ):
        self.model = model or BUNDLE
        self.lib_path = lib_path
        self.atten_lim_db = float(atten_lim_db)
        self._lib = None
        self._model_h = None
        self._sess = None
        self.delay_ms = 2 * 1000.0 * FRAME / 16000
        super().__init__()
        self._x = np.zeros(FRAME, dtype=np.float32)
        self._y = np.zeros(FRAME, dtype=np.float32)

    def _resolve(self) -> tuple[Path, Path]:
        root = cache_root() / "hush"
        p = Path(str(self.model)).expanduser()
        if p.is_file():
            bundle = p
        elif self.model == BUNDLE:
            bundle = download(BUNDLE_URL, root / BUNDLE)
            if _sha256(bundle) != BUNDLE_SHA256:
                bundle.unlink()
                raise RuntimeError("Hush model bundle failed its SHA-256 check")
        else:
            raise FileNotFoundError(f"Hush model bundle not found: {self.model}")
        if self.lib_path:
            lib = Path(self.lib_path).expanduser()
            if not lib.is_file():
                raise FileNotFoundError(f"libweya_nc not found: {lib}")
            return bundle, lib
        key = (platform.system(), platform.machine())
        if key not in LIBS:
            raise RuntimeError(
                f"no pinned libweya_nc for {key}; build it from pulp-vision/Hush and pass lib_path="
            )
        name, sha = LIBS[key]
        lib = download(LIB_URL.format(name=name), root / name)
        if _sha256(lib) != sha:
            lib.unlink()
            raise RuntimeError(
                "libweya_nc failed its SHA-256 check; refusing to load it"
            )
        return bundle, lib

    def load(self) -> None:
        if self._sess is not None:
            return
        bundle, libp = self._resolve()
        lib = ctypes.CDLL(str(libp))
        lib.weya_nc_model_load_from_path.argtypes = [ctypes.c_char_p]
        lib.weya_nc_model_load_from_path.restype = ctypes.c_void_p
        lib.weya_nc_model_free.argtypes = [ctypes.c_void_p]
        lib.weya_nc_model_free.restype = None
        lib.weya_nc_session_create.argtypes = [
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_float,
        ]
        lib.weya_nc_session_create.restype = ctypes.c_void_p
        lib.weya_nc_session_free.argtypes = [ctypes.c_void_p]
        lib.weya_nc_session_free.restype = None
        lib.weya_nc_get_frame_length.argtypes = [ctypes.c_void_p]
        lib.weya_nc_get_frame_length.restype = ctypes.c_size_t
        lib.weya_nc_reset.argtypes = [ctypes.c_void_p]
        lib.weya_nc_reset.restype = None
        lib.weya_nc_process_frame.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
        ]
        lib.weya_nc_process_frame.restype = ctypes.c_float
        self._lib = lib
        self._model_h = lib.weya_nc_model_load_from_path(str(bundle).encode())
        if not self._model_h:
            raise RuntimeError(f"libweya_nc could not load {bundle}")
        self._sess = lib.weya_nc_session_create(
            self._model_h, 16000, ctypes.c_float(self.atten_lim_db)
        )
        if not self._sess:
            raise RuntimeError("libweya_nc could not create a session")
        n = int(lib.weya_nc_get_frame_length(self._sess))
        if n != FRAME:
            raise RuntimeError(f"unexpected Hush frame length {n}")

    def reset(self) -> None:
        super().reset()
        if self._sess is not None:
            self._lib.weya_nc_reset(self._sess)

    def close(self) -> None:
        if self._lib is not None:
            if self._sess:
                self._lib.weya_nc_session_free(self._sess)
            if self._model_h:
                self._lib.weya_nc_model_free(self._model_h)
        self._sess = None
        self._model_h = None

    def __del__(self):  # pragma: no cover - best effort
        with contextlib.suppress(Exception):
            self.close()

    def process(self, audio: np.ndarray) -> np.ndarray:
        if self._sess is None:
            self.load()
        return super().process(audio)

    def process_block(self, block: np.ndarray) -> np.ndarray:
        self._x[:] = block
        self._lib.weya_nc_process_frame(
            self._sess,
            self._x.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            self._y.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        return self._y.copy()
