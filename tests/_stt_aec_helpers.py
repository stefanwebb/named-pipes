"""Shared helpers for the tests/test_stt_aec_*.py suites (not collected).

Everything is synthetic and seeded: no audio files, no audio devices, no
models. A "voice" is noise shaped like speech (formant-ish spectrum, syllable
envelope, pauses), which excites an adaptive filter the way speech does. A
"room" is a direct path plus an exponentially decaying tail.
"""

from __future__ import annotations

import numpy as np

SR = 16000


def voice(
    seconds: float, seed: int = 0, sr: int = SR, level: float = 0.1
) -> np.ndarray:
    """Speech-shaped noise: bursts of ~200 ms with short gaps, 100-3500 Hz."""
    rng = np.random.default_rng(seed)
    n = int(seconds * sr)
    spec = np.fft.rfft(rng.standard_normal(n))
    f = np.fft.rfftfreq(n, 1.0 / sr)
    shape = np.exp(-(((f - 600.0) / 900.0) ** 2)) + 0.3 * np.exp(
        -(((f - 2200.0) / 700.0) ** 2)
    )
    shape[f < 100.0] = 0.0
    x = np.fft.irfft(spec * shape, n)
    t = np.arange(n) / sr
    rate = 4.0 + rng.uniform(-0.5, 0.5)
    env = np.clip(np.sin(2 * np.pi * rate * t + rng.uniform(0, 6.28)) + 0.6, 0.0, 1.0)
    env *= np.clip(np.sin(2 * np.pi * 0.45 * t + rng.uniform(0, 6.28)) + 0.9, 0.0, 1.0)
    x = x * env
    return (x * level / (np.sqrt(np.mean(x**2)) + 1e-12)).astype(np.float32)


def room(
    seed: int = 0,
    delay: int = 40,
    taps: int = 2400,
    rt60: float = 0.2,
    direct_to_reverb_db: float = 6.0,
    gain: float = 0.5,
) -> np.ndarray:
    """Loudspeaker-to-microphone impulse response at 16 kHz."""
    rng = np.random.default_rng(seed)
    h = np.zeros(taps, dtype=np.float64)
    h[delay] = 1.0
    t = np.arange(taps - delay - 1) / SR
    tail = rng.standard_normal(len(t)) * np.exp(-6.9 * t / rt60)
    tail *= 10 ** (-direct_to_reverb_db / 20) / np.sqrt(np.sum(tail**2))
    h[delay + 1 :] = tail
    return (gain * h).astype(np.float32)


def echo_of(far: np.ndarray, h: np.ndarray) -> np.ndarray:
    n = len(far)
    size = 1 << int(np.ceil(np.log2(n + len(h))))
    return np.fft.irfft(np.fft.rfft(far, size) * np.fft.rfft(h, size), size)[:n].astype(
        np.float32
    )


def white(n: int, seed: int = 1, level: float = 1.0) -> np.ndarray:
    return (np.random.default_rng(seed).standard_normal(n) * level).astype(np.float32)


def db(x) -> float:
    return float(10 * np.log10(np.mean(np.asarray(x, np.float64) ** 2) + 1e-20))


def si_sdr(est: np.ndarray, ref: np.ndarray) -> float:
    a = float(np.dot(est, ref) / (np.dot(ref, ref) + 1e-12))
    t = a * ref
    e = est - t
    return float(10 * np.log10(np.dot(t, t) / (np.dot(e, e) + 1e-12)))


def span(x: np.ndarray, start_s: float, end_s: float) -> np.ndarray:
    return x[int(start_s * SR) : int(end_s * SR)]


def stream(
    aec, mic: np.ndarray, sizes=1280, seed: int = 0, t0: float = 0.0
) -> np.ndarray:
    """Feed ``mic`` through ``aec.process`` in chunks; undo its reported delay."""
    rng = np.random.default_rng(seed)
    out, i = [], 0
    while i < len(mic):
        n = int(sizes) if sizes else int(rng.integers(1, 3000))
        chunk = mic[i : i + n]
        y = aec.process(chunk, capture_time=t0 + i / SR)
        assert isinstance(y, np.ndarray) and y.dtype == np.float32
        assert len(y) == len(chunk)
        out.append(y)
        i += n
    y = np.concatenate(out)
    d = round(aec.delay_ms * SR / 1000)
    return np.concatenate([y[d:], np.zeros(d, np.float32)])


def resample_exact(x: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    """Ideal band-limited resample of a whole signal (FFT; independent of the
    interpolator under test)."""
    n_out = int(round(len(x) * sr_out / sr_in))
    spec = np.fft.rfft(x)
    out = np.zeros(n_out // 2 + 1, dtype=complex)
    k = min(len(spec), len(out))
    out[:k] = spec[:k]
    return (np.fft.irfft(out, n_out) * (n_out / len(x))).astype(np.float32)


class RingSession:
    """A simulated TTS process playing ``far`` through a loudspeaker.

    Mimics ``SpeakerPlayer``: the audio callback for block ``k`` runs at
    ``t0 + k * block / rate``, writes the block to the ring and stamps it with
    the time it reaches the loudspeaker, ``latency`` later. ``reported`` is
    the latency the (possibly wrong) driver claims. Time is simulated: call
    :meth:`advance` with "now" before reading.
    """

    def __init__(
        self,
        path: str,
        far: np.ndarray,
        rate: int = 24000,
        block: int = 1024,
        latency: float = 0.032,
        reported: float | None = None,
        t0: float = 1000.0,
        seconds: float = 10.0,
    ):
        from named_pipes.pipes.ring import SharedAudioRing

        self.far = np.asarray(far, dtype=np.float32)
        self.rate, self.block, self.t0 = rate, block, t0
        self.latency = latency
        self.reported = latency if reported is None else reported
        self.ring = SharedAudioRing.create(path, rate, seconds=seconds)
        self.written = 0  # blocks

    def advance(self, now: float) -> None:
        """Run every audio callback that is due by ``now``."""
        while self.t0 + self.written * self.block / self.rate <= now:
            k = self.written
            block = np.zeros(self.block, dtype=np.float32)
            chunk = self.far[k * self.block : (k + 1) * self.block]
            block[: len(chunk)] = chunk
            when = self.t0 + k * self.block / self.rate
            self.ring.write(block, play_time=when + self.reported)
            self.written += 1

    def heard(self, n: int, mic_t0: float | None = None) -> np.ndarray:
        """What the loudspeaker emits, on a 16 kHz grid that starts at
        ``mic_t0`` (default: the session's ``t0``)."""
        mic_t0 = self.t0 if mic_t0 is None else mic_t0
        far16 = resample_exact(self.far, self.rate, SR)
        shift = int(round((self.t0 + self.latency - mic_t0) * SR))
        out = np.zeros(n, dtype=np.float32)
        lo, hi = max(shift, 0), min(shift + len(far16), n)
        if hi > lo:
            out[lo:hi] = far16[lo - shift : hi - shift]
        return out

    def close(self) -> None:
        self.ring.close()


def run_live(
    aec,
    mic: np.ndarray,
    session,
    *,
    chunk: int = 1280,
    mic_t0=None,
    delivery: float = 0.005,
    on_chunk=None,
) -> np.ndarray:
    """Drive ``aec`` the way the microphone loop does, against a simulated
    playback session. Chunk ``j`` is captured over ``chunk`` samples and
    processed ``delivery`` seconds after its last sample."""
    mic_t0 = session.t0 if mic_t0 is None else mic_t0
    out = []
    for i in range(0, len(mic), chunk):
        block = mic[i : i + chunk]
        captured = mic_t0 + i / SR
        now = captured + len(block) / SR + delivery
        if on_chunk is not None:
            session = on_chunk(i, now, session) or session
        session.advance(now)
        out.append(aec.process(block, capture_time=captured))
    y = np.concatenate(out)
    d = round(aec.delay_ms * SR / 1000)
    return np.concatenate([y[d:], np.zeros(d, np.float32)])
