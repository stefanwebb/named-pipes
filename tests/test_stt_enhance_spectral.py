"""Spectral-gate baseline: the Enhancer same-length contract (weight-free, CI-runnable)."""

import numpy as np
import pytest
from _stt_enhance_helpers import SR, stream, white, xcorr_lag

from named_pipes.stt.enhance.spectral import SpectralGateDenoiser
from named_pipes.stt.pipeline import registry


def _speechlike(n: int) -> np.ndarray:
    """Amplitude-modulated harmonic complex — loud, bursty, not stationary."""
    t = np.arange(n) / SR
    f0 = 140 + 30 * np.sin(2 * np.pi * 0.7 * t)
    phase = 2 * np.pi * np.cumsum(f0) / SR
    x = sum(np.sin(k * phase) / k for k in range(1, 12))
    env = (np.sin(2 * np.pi * 2.5 * t) > 0).astype(np.float64) * 0.9 + 0.1
    return (0.2 * x * env).astype(np.float32)


@pytest.mark.parametrize("chunk", [None, 1, 80, 160, 1280, 4097])
def test_same_length_for_any_chunking(chunk):
    d = SpectralGateDenoiser()
    d.load()
    x = white(SR * 2) * 0.05
    y = stream(d, x, sizes=chunk)
    assert len(y) == len(x)
    assert np.all(np.isfinite(y))


def test_empty_chunk_returns_empty():
    d = SpectralGateDenoiser()
    assert len(d.process(np.zeros(0, np.float32))) == 0


def test_delay_matches_reported_delay_ms():
    d = SpectralGateDenoiser(floor=1.0)  # gain floor 1 => near-identity filter
    x = _speechlike(SR * 3)
    y = stream(d, x)
    assert xcorr_lag(y, x) == round(d.delay_ms * SR / 1000)


def test_reset_restarts_stream_identically():
    d = SpectralGateDenoiser()
    x = _speechlike(SR) + 0.02 * white(SR)
    a = stream(d, x, sizes=320)
    d.reset()
    b = stream(d, x, sizes=320)
    np.testing.assert_allclose(a, b, atol=1e-6)


def test_chunking_does_not_change_output():
    x = _speechlike(SR) + 0.02 * white(SR)
    a = stream(SpectralGateDenoiser(), x, sizes=1280)
    b = stream(SpectralGateDenoiser(), x)  # random sizes
    np.testing.assert_allclose(a, b, atol=1e-5)


def test_reduces_stationary_noise():
    d = SpectralGateDenoiser()
    d.load()
    noise = white(SR * 2) * 0.05
    out = stream(d, noise, sizes=1280)
    assert np.std(out[SR:]) < 0.5 * np.std(noise[SR:])


def test_registry_builds_spectral():
    d = registry.build("denoiser", "spectral")
    assert isinstance(d, SpectralGateDenoiser)
    assert d.name == "spectral"
    assert d.describe()["delay_ms"] == d.delay_ms
