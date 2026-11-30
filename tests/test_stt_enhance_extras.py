"""UL-UNAS (ONNX Runtime) and Hush (Weya NC library) denoisers.

Skip unless the runtime is installed and the files are already cached
(``ULUNASDenoiser().load()`` / ``HushDenoiser().load()`` download them, or set
NAMED_PIPES_TEST_DOWNLOAD=1). Speech comes from macOS ``say``.
"""

import platform

import numpy as np
import pytest
from _stt_enhance_helpers import (
    SR,
    TARGET_TEXT,
    aligned_si_sdr,
    cached,
    say,
    si_sdr,
    stream,
    white,
    xcorr_lag,
)

from named_pipes.stt.enhance._download import cache_root
from named_pipes.stt.pipeline.audio_io import mix_at_snr


@pytest.fixture(scope="module")
def target(tmp_path_factory):
    return say(TARGET_TEXT, "Samantha", tmp_path_factory.mktemp("say"))


def _ulunas():
    pytest.importorskip("onnxruntime")
    from named_pipes.stt.enhance.ulunas import ULUNASDenoiser

    cached(
        cache_root() / "ulunas" / "ulunas_stream_simple.onnx", "ULUNASDenoiser().load()"
    )
    d = ULUNASDenoiser()
    d.load()
    return d


def _hush():
    if (platform.system(), platform.machine()) != ("Darwin", "arm64"):
        pytest.skip("pinned libweya_nc is macOS arm64 only")
    from named_pipes.stt.enhance.hush import HushDenoiser

    cached(cache_root() / "hush" / "libweya_nc.dylib", "HushDenoiser().load()")
    cached(
        cache_root() / "hush" / "advanced_dfnet16k_model_best_onnx.tar.gz",
        "HushDenoiser().load()",
    )
    d = HushDenoiser()
    d.load()
    return d


@pytest.mark.parametrize(
    "make,delay_ms", [(_ulunas, 32.0), (_hush, 20.0)], ids=["ulunas", "hush"]
)
def test_contract_delay_and_gain(make, delay_ms, target):
    d = make()
    assert d.delay_ms == pytest.approx(delay_ms)
    y = stream(d, target)
    assert len(y) == len(target)
    assert abs(xcorr_lag(y, target) - d.delay_ms * SR / 1000) <= 1
    d.reset()
    x = mix_at_snr(target, white(len(target)), 0.0)
    y = stream(d, x, sizes=1280)
    gain = aligned_si_sdr(d, y, target) - si_sdr(x, target)
    assert gain > 8.0, f"SI-SDR gain only {gain:.1f} dB"
    d.reset()
    n = 0.05 * white(2 * SR)
    yn = stream(d, n, sizes=1280)
    assert np.sqrt(np.mean(yn[SR:] ** 2)) < 0.2 * np.sqrt(np.mean(n[SR:] ** 2))
    d.close()
