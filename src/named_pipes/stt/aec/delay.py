"""© 2025–2026, Stefan Webb. Some Rights Reserved.

Except where otherwise noted, this work is licensed under a
Creative Commons Attribution-ShareAlike 4.0 International License
https://creativecommons.org/licenses/by-sa/4.0/deed.en

Bulk delay estimation between the far-end reference and the microphone.

Timestamps from two audio devices line the streams up to within tens of
milliseconds at best (and are far worse over Bluetooth). The adaptive filter
only spans so much, so the echo's actual delay is measured from the audio
itself with a phase-transform cross-correlation (GCC-PHAT): whitening both
spectra makes the correlation peak sharp for speech and insensitive to the
room's colouring.
"""

from __future__ import annotations

import numpy as np


def estimate_delay(
    mic: np.ndarray,
    far: np.ndarray,
    far_lead: int,
    max_lag: int,
    sample_rate: int = 16000,
) -> tuple[int, float]:
    """Find the lag at which ``far`` best explains ``mic``.

    ``far`` starts ``far_lead`` samples before ``mic`` does (so lags down to
    ``-(len(far) - far_lead - len(mic))`` and up to ``far_lead`` can be
    searched). Returns ``(lag, confidence)``: the echo in ``mic`` is ``far``
    delayed by ``lag`` samples (negative: the reference is late). Lags are
    limited to ``[-max_neg, max_lag]`` by the data given. ``confidence`` is the
    peak's height over the correlation's typical level; above ~8 is a clear
    peak.
    """
    n = len(far)
    size = 1 << int(np.ceil(np.log2(n + len(mic))))
    M = np.fft.rfft(mic, size)
    F = np.fft.rfft(far, size)
    cross = M * np.conj(F)
    mag = np.abs(cross)
    # Speech band only, and no weight where there is no far-end energy.
    freqs = np.fft.rfftfreq(size, 1.0 / sample_rate)
    band = (freqs >= 200.0) & (freqs <= 3800.0)
    fmag = np.abs(F)
    band &= fmag > 0.05 * (np.sqrt(np.mean(fmag[band] ** 2)) + 1e-12)
    w = np.zeros_like(mag)
    w[band] = 1.0 / (mag[band] + 1e-12)
    c = np.fft.irfft(cross * w, size)
    # c[k]: mic[t] against far[t - k], with far's own lead removed below.
    neg = n - far_lead - len(mic)  # how far the reference extends past mic's end
    lo, hi = -min(neg, max_lag), min(far_lead, max_lag)
    lags = np.arange(lo, hi + 1)
    vals = c[(lags - far_lead) % size]
    k = int(np.argmax(vals))
    level = float(np.sqrt(np.mean(vals**2))) + 1e-12
    return int(lags[k]), float(vals[k]) / level
