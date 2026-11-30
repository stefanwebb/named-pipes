"""RNNoise (pyrnnoise) denoiser. Skips when pyrnnoise is not installed."""

import numpy as np
import pytest
from _stt_enhance_helpers import (
    SR,
    TARGET_TEXT,
    aligned_si_sdr,
    say,
    si_sdr,
    stream,
    white,
    xcorr_lag,
)

from named_pipes.stt.enhance import rnnoise as rn
from named_pipes.stt.pipeline.audio_io import mix_at_snr


def test_resampling_chain_is_transparent():
    """The x3 FIR up/down chain alone (no RNNoise) must not colour the signal."""
    h = rn._lowpass()
    up, down = rn._StreamFIR(h), rn._StreamFIR(h)
    t = np.arange(SR) / SR
    x = (0.3 * np.sin(2 * np.pi * 440 * t) + 0.2 * np.sin(2 * np.pi * 3100 * t)).astype(
        np.float32
    )
    out = []
    for i in range(0, SR, 160):
        z = np.zeros(480)
        z[::3] = x[i : i + 160] * 3
        out.append(down(up(z))[::3])
    y = np.concatenate(out)
    d = (rn.N_TAPS - 1) // 3  # two half-filters of 48 samples at 48 kHz = 32 at 16 kHz
    assert si_sdr(y[d:], x[: len(y) - d]) > 35.0


@pytest.fixture(scope="module")
def denoiser():
    pytest.importorskip("pyrnnoise")
    d = rn.RNNoiseDenoiser()
    d.load()
    yield d
    d.close()


def test_contract_and_noise_only(denoiser):
    denoiser.reset()
    x = 0.05 * white(2 * SR)
    for chunk in (None, 1, 160, 1280):
        denoiser.reset()
        y = stream(denoiser, x, sizes=chunk)
        assert len(y) == len(x)
    assert np.sqrt(np.mean(y[SR:] ** 2)) < 0.3 * np.sqrt(np.mean(x[SR:] ** 2))
    assert (
        denoiser.last_speech_prob is not None
        and 0.0 <= denoiser.last_speech_prob <= 1.0
    )


def test_delay_and_snr_gain(denoiser, tmp_path_factory):
    s = say(TARGET_TEXT, "Samantha", tmp_path_factory.mktemp("say"))
    denoiser.reset()
    y = stream(denoiser, s)
    assert abs(xcorr_lag(y, s) - denoiser.delay_ms * SR / 1000) <= 1
    denoiser.reset()
    x = mix_at_snr(s, white(len(s)), 0.0)
    y = stream(denoiser, x, sizes=1280)
    assert aligned_si_sdr(denoiser, y, s) - si_sdr(x, s) > 5.0
