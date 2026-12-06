"""Echo-cancellation building blocks: resampler, delay estimator, Kalman
filter and residual suppressor (NumPy only, CI-runnable)."""

import numpy as np
import pytest
from _stt_aec_helpers import SR, db, echo_of, resample_exact, room, voice, white

from named_pipes.stt.aec.delay import estimate_delay
from named_pipes.stt.aec.kalman import PartitionedKalmanFilter
from named_pipes.stt.aec.resample import SincInterpolator
from named_pipes.stt.aec.suppressor import ResidualEchoSuppressor

# ---------------------------------------------------------------------------
# SincInterpolator
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("rate", [24000, 48000, 44100, 22050])
def test_interpolator_matches_an_ideal_resampler(rate):
    x = voice(2.0, seed=3, sr=rate)
    ideal = resample_exact(x, rate, SR)
    it = SincInterpolator(rate, SR)
    n = SR  # one second from the middle
    first = 8000 * it.ratio
    lo, hi = it.span(first, n)
    y = it(x[lo:hi], lo, first, n)
    assert y.dtype == np.float32 and len(y) == n
    assert db(y - ideal[8000 : 8000 + n]) - db(ideal[8000 : 8000 + n]) < -45


def test_interpolator_removes_what_the_microphone_cannot_hear():
    """A 10 kHz tone played at 24 kHz is above 16 kHz audio's range; it must not
    fold back into the reference as a 6 kHz tone."""
    rate = 24000
    tone = np.sin(2 * np.pi * 10000 * np.arange(rate) / rate).astype(np.float32)
    it = SincInterpolator(rate, SR)
    lo, hi = it.span(3000.0, 8000)
    assert db(it(tone[lo:hi], lo, 3000.0, 8000)) < db(tone) - 50


def test_interpolator_is_stateless_any_stretch_can_be_read_again():
    rate = 24000
    x = voice(1.0, seed=4, sr=rate)
    it = SincInterpolator(rate, SR)
    first, n = 1500.0, 4000
    lo, hi = it.span(first, n)
    whole = it(x[lo:hi], lo, first, n)
    parts = []
    for i in range(0, n, 1000):
        f = first + i * it.ratio
        a, b = it.span(f, 1000)
        parts.append(it(x[a:b], a, f, 1000))
    np.testing.assert_array_equal(whole, np.concatenate(parts))


def test_interpolator_fractional_positions():
    """Half-sample positions land between the samples of a slow ramp."""
    x = np.linspace(0.0, 1.0, 2000, dtype=np.float32)
    it = SincInterpolator(SR, SR)
    lo, hi = it.span(500.5, 100)
    y = it(x[lo:hi], lo, 500.5, 100)
    np.testing.assert_allclose(y, (x[500:600] + x[501:601]) / 2, atol=1e-4)


# ---------------------------------------------------------------------------
# estimate_delay
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("lag", [0, 37, 2000, -900])
def test_delay_estimate_finds_the_echo(lag):
    far = voice(4.0, seed=1)
    h = room(seed=2, delay=0)
    echo = echo_of(far, h) + white(len(far), 9, 0.001)
    window, lead, ahead = SR, 4000, 1600
    end = 3 * SR
    mic = echo[end - window : end]
    # A reference that is ``lag`` samples early (negative: late).
    ref = np.roll(far, -lag)
    got, confidence = estimate_delay(
        mic, ref[end - window - lead : end + ahead], lead, lead
    )
    assert got == lag
    assert confidence > 15


def test_delay_estimate_is_not_confident_without_an_echo():
    far = voice(3.0, seed=1)
    other = voice(3.0, seed=7)  # the user talking; nothing to do with far
    window, lead = SR, 4000
    end = 2 * SR
    _, confidence = estimate_delay(
        other[end - window : end], far[end - window - lead : end + 1600], lead, lead
    )
    assert confidence < 8


# ---------------------------------------------------------------------------
# PartitionedKalmanFilter
# ---------------------------------------------------------------------------


def run_filter(f, far, mic):
    m = f.block
    e = np.zeros_like(mic)
    y = np.zeros_like(mic)
    for i in range(0, len(mic) - m + 1, m):
        e[i : i + m], y[i : i + m] = f.step(far[i : i + m], mic[i : i + m])
    return e, y


def misalignment_db(f, h):
    w = f.impulse_response()
    h = np.pad(h, (0, max(0, len(w) - len(h))))[: len(w)]
    return db(w - h) - db(h)


def short_room(f, seed=2):
    """A path that fits inside the filter, so its error can be measured."""
    return room(seed=seed, taps=f.taps, rt60=0.08)


def test_filter_learns_the_echo_path():
    f = PartitionedKalmanFilter(block=128, partitions=8)
    h = short_room(f)
    far = white(SR * 4, 1, 0.1)
    noise = white(len(far), 2, 0.001)
    e, _ = run_filter(f, far, echo_of(far, h) + noise)
    assert misalignment_db(f, h) < -30
    echo = echo_of(far, h)
    assert db(echo[-SR:]) - db((e - noise)[-SR:]) > 30  # echo return loss enhancement


def test_filter_converges_within_a_second_on_speech():
    f = PartitionedKalmanFilter(block=128, partitions=8)
    h = short_room(f)
    far = voice(3.0, seed=1)
    echo = echo_of(far, h)
    e, _ = run_filter(f, far, echo + white(len(far), 2, 0.001))
    assert db(echo[SR : 2 * SR]) - db(e[SR : 2 * SR]) > 15
    assert db(echo[2 * SR :]) - db(e[2 * SR :]) > 20


def test_filter_survives_the_user_talking_over_the_echo():
    """Double talk: the near end must neither be cancelled nor wreck the path."""
    f = PartitionedKalmanFilter(block=128, partitions=8)
    h = short_room(f)
    far = voice(8.0, seed=1)
    echo = echo_of(far, h)
    near = np.zeros_like(far)
    near[3 * SR : 6 * SR] = voice(3.0, seed=5, level=0.1)  # as loud as the echo
    e, _ = run_filter(f, far, echo + near + white(len(far), 2, 0.001))
    before = db(echo[2 * SR : 3 * SR]) - db(e[2 * SR : 3 * SR])
    # While the user talks, the echo is still being removed ...
    resid = (e - near)[3 * SR : 6 * SR]
    assert db(echo[3 * SR : 6 * SR]) - db(resid) > before - 8
    # ... and afterwards the filter is as good as it was, at once.
    assert db(echo[6 * SR : 7 * SR]) - db(e[6 * SR : 7 * SR]) > before - 3


@pytest.mark.parametrize("gain", [0.05, 0.5, 5.0])
def test_filter_converges_whatever_the_echo_level(gain):
    """Loudspeaker volume and microphone gain are unknown: the prior scales
    with the level it measures, from 26 dB below the far end to 14 dB above."""
    f = PartitionedKalmanFilter(block=128, partitions=24)
    far = voice(4.0, seed=1)
    far[:SR] = 0.0
    echo = echo_of(far, room(seed=2, gain=gain))
    e, _ = run_filter(f, far, echo + white(len(far), 2, 0.0002))
    assert db(echo[2 * SR : 3 * SR]) - db(e[2 * SR : 3 * SR]) > 15
    assert db(echo[3 * SR :]) - db(e[3 * SR :]) > 20


def test_filter_stays_shut_when_there_is_no_echo():
    """Headphones: the far end plays, the microphone holds only the user.
    Nothing may be learnt from that, and nothing subtracted."""
    f = PartitionedKalmanFilter(block=128, partitions=24)
    far = voice(8.0, seed=1)
    near = np.zeros_like(far)
    near[3 * SR : 6 * SR] = voice(3.0, seed=5, level=0.05)
    mic = near + white(len(far), 2, 0.001)
    _, y = run_filter(f, far, mic)
    talk = slice(3 * SR, 6 * SR)
    assert db(y[talk]) < db(near[talk]) - 15
    assert f.p_cap < 0.05  # far below the prior a real echo would get


def test_filter_notices_a_path_change():
    """Covariance matching: a converged filter re-opens when the room changes."""
    far = voice(10.0, seed=1)
    half = len(far) // 2
    results = {}
    for match in (True, False):
        f = PartitionedKalmanFilter(block=128, partitions=8, match=match)
        h1, h2 = short_room(f, seed=2), room(seed=8, delay=90, taps=f.taps, rt60=0.08)
        echo = np.concatenate([echo_of(far, h1)[:half], echo_of(far, h2)[half:]])
        e, _ = run_filter(f, far, echo + white(len(far), 2, 0.001))
        after = slice(half + SR, half + 3 * SR)  # 1-3 s after the change
        results[match] = db(echo[after]) - db(e[after])
    assert results[True] > 15
    assert results[True] > results[False] + 3


def test_filter_shift_moves_the_modelled_path():
    f = PartitionedKalmanFilter(block=64, partitions=4)
    w = np.zeros(f.taps, np.float32)
    w[50], w[120] = 1.0, -0.5
    f.set_impulse_response(w)
    np.testing.assert_allclose(f.impulse_response(), w, atol=1e-6)
    f.shift(30)  # the far end now arrives 30 samples later
    expect = np.zeros_like(w)
    expect[20], expect[90] = 1.0, -0.5
    np.testing.assert_allclose(f.impulse_response(), expect, atol=1e-6)
    f.shift(-30)
    np.testing.assert_allclose(f.impulse_response(), w, atol=1e-6)


def test_filter_far_history_can_be_reloaded():
    """After a re-alignment the far-end history is rebuilt, not replayed."""
    far = white(4000, 3, 0.1)
    mic = white(4000, 4, 0.1)
    a = PartitionedKalmanFilter(block=64, partitions=4)
    run_filter(a, far[:1920], mic[:1920])
    b = PartitionedKalmanFilter(block=64, partitions=4)
    b.H, b.P = a.H.copy(), a.P.copy()
    b.load_far(far[:1920])
    ea, ya = a.step(far[1920:1984], mic[1920:1984], adapt=False)
    eb, yb = b.step(far[1920:1984], mic[1920:1984], adapt=False)
    np.testing.assert_allclose(ya, yb, atol=1e-5)
    np.testing.assert_allclose(ea, eb, atol=1e-5)


# ---------------------------------------------------------------------------
# ResidualEchoSuppressor
# ---------------------------------------------------------------------------


def run_suppressor(s, e, y, model=None):
    m = s.block
    out = np.zeros_like(e)
    zero = np.zeros(m + 1, np.float32)
    for i in range(0, len(e) - m + 1, m):
        out[i : i + m] = s.step(
            e[i : i + m], y[i : i + m], zero if model is None else model
        )
    return np.concatenate([out[m:], np.zeros(m, np.float32)])  # undo the delay


def test_suppressor_is_transparent_while_the_far_end_is_silent():
    s = ResidualEchoSuppressor(block=128)
    e = voice(2.0, seed=5)
    out = run_suppressor(s, e, np.zeros_like(e))
    n = len(e) - 2 * 128
    np.testing.assert_allclose(out[128:n], e[128:n], atol=1e-6)
    assert s.gain == 1.0


def test_suppressor_removes_leftover_echo_and_keeps_the_user():
    s = ResidualEchoSuppressor(block=128, comfort_noise=False)
    y = voice(8.0, seed=1)  # what the linear filter removed
    leftover = 0.05 * echo_of(y, room(seed=4, delay=3, rt60=0.05, gain=1.0))  # -26 dB
    near = np.zeros_like(y)
    near[5 * SR : 7 * SR] = voice(2.0, seed=5, level=0.05)
    noise = white(len(y), 6, 0.0005)
    out = run_suppressor(s, leftover + near + noise, y)
    far_only = slice(2 * SR, 4 * SR)
    assert db(leftover[far_only]) - db(out[far_only]) > 12
    talk = slice(5 * SR + 2000, 7 * SR - 2000)
    assert abs(db(out[talk]) - db(near[talk])) < 2.0  # the user is still there


def band_db(x, lo=300.0, hi=2500.0):
    """Level inside the band the synthetic voice occupies."""
    spec = np.abs(np.fft.rfft(x)) ** 2
    f = np.fft.rfftfreq(len(x), 1.0 / SR)
    return float(10 * np.log10(spec[(f >= lo) & (f <= hi)].sum() / len(x) ** 2 + 1e-20))


def test_suppressor_comfort_noise_keeps_the_room_tone():
    """Removed echo is replaced by noise at the room's level, not by a hole."""
    y = voice(6.0, seed=1)
    y[: 2 * SR] = 0.0  # two seconds of room tone before the agent speaks
    leftover = 0.03 * y  # about as loud as the room's own noise
    noise = white(len(y), 6, 0.002)
    quiet, filled = (
        run_suppressor(
            ResidualEchoSuppressor(block=128, comfort_noise=c), leftover + noise, y
        )
        for c in (False, True)
    )
    busy = slice(3 * SR, 6 * SR)
    room_tone = band_db(noise[busy])
    assert band_db(quiet[busy]) < room_tone - 6  # the gate swallows the noise too
    assert abs(band_db(filled[busy]) - room_tone) < 3
