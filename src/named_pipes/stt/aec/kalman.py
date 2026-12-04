"""© 2025–2026, Stefan Webb. Some Rights Reserved.

Except where otherwise noted, this work is licensed under a
Creative Commons Attribution-ShareAlike 4.0 International License
https://creativecommons.org/licenses/by-sa/4.0/deed.en

Partitioned-block frequency-domain Kalman filter for echo cancellation.

The loudspeaker-to-microphone path is modelled as an FIR filter of
``partitions * block`` taps, held as ``partitions`` short filters in the
frequency domain (overlap-save, FFT size ``2 * block``). Each coefficient is a
Kalman state: alongside its value ``H`` the filter tracks ``P``, how uncertain
it still is. The step size is the Kalman gain

    K = P·X* / (Σ P·|X|² + Ψ_near)

so it adapts fast while the path is unknown (large ``P``), settles as it
converges, and backs off by itself when the microphone holds something the
far-end signal does not explain (``Ψ_near``: the user talking, room noise).
That is what makes it usable for barge-in, where the user speaks over the
agent, without a separate double-talk detector.

Reference: G. Enzner and P. Vary, "Frequency-domain adaptive Kalman filter for
acoustic echo control in hands-free telephones", Signal Processing 86 (2006);
F. Kuech, E. Mabande and G. Enzner, "State-space architecture of the
partitioned-block-based acoustic echo controller", ICASSP 2014.
"""

from __future__ import annotations

import numpy as np


class PartitionedKalmanFilter:
    """Linear echo canceller core. Feed it one block at a time.

    Args:
        block: samples per block (the hop); the FFT size is twice this.
        partitions: number of blocks the modelled echo path spans.
        forget: state transition factor ``A`` per block of far-end activity.
            Below 1 it lets the filter follow a slowly changing path.
        p_init: largest coefficient uncertainty ever assumed (prior variance
            of a path coefficient, as a power gain).
        prior_scale: the uncertainty is limited to this multiple of the
            microphone-to-far-end power ratio, which bounds how large the
            echo path can be. The filter then starts from a prior that fits
            the loudness of the echo it actually faces, whatever the gains of
            the loudspeaker and microphone. And a quiet microphone under a
            loud far end (the user wears headphones) leaves the filter almost
            shut, so what little it hears there — the user — is not cancelled.
        near_smooth: recursive smoothing of the near-end spectrum estimate.
        step_size: scale of the coefficient update.
        learn: how much one block is allowed to reduce ``P``. The textbook
            value is 1, which assumes every block is new evidence; successive
            blocks of speech are far from independent, and with 1 the filter
            grows sure of itself long before it has converged (seconds of
            echo at the start of an utterance). 0.5 follows the published
            partitioned-block formulations.
        match: covariance matching. A Kalman filter that has converged
            stops listening: when the path then changes (someone moves the
            laptop, turns the volume up), it explains the new echo as
            near-end sound and takes seconds to recover. Residual echo is
            coherent with the echo estimate and near-end speech is not, so
            the filter measures that coherence and raises ``P`` when it sees
            more residual echo than its own uncertainty predicts.
    """

    def __init__(
        self,
        block: int = 128,
        partitions: int = 16,
        forget: float = 0.9995,
        p_init: float = 100.0,
        prior_scale: float = 0.5,
        near_smooth: float = 0.6,
        match: bool = True,
        match_smooth: float = 0.95,
        match_threshold: float = 0.1,
        match_gain: float = 4.0,
        step_size: float = 1.0,
        learn: float = 0.5,
    ):
        self.block = int(block)
        self.partitions = int(partitions)
        self.bins = self.block + 1
        self.forget = float(forget)
        self.p_init = float(p_init)
        self.prior_scale = float(prior_scale)
        self.calibration = 60  # far-active blocks during which the prior may rise
        self.near_smooth = float(near_smooth)
        self.match = bool(match)
        self.match_smooth = float(match_smooth)
        self.match_threshold = float(match_threshold)
        self.match_gain = float(match_gain)
        self.step_size = float(step_size)
        self.learn = float(learn)
        self.reset()

    @property
    def taps(self) -> int:
        return self.block * self.partitions

    def reset(self) -> None:
        n, k = self.partitions, self.bins
        self.H = np.zeros((n, k), dtype=np.complex64)
        self.P = np.full((n, k), self.p_init, dtype=np.float32)
        self._p_far = 0.0
        self._p_mic = 0.0
        self._seen = 0
        #: Current ceiling on ``P`` (see ``prior_scale``).
        self.p_cap = self.p_init
        self._x = np.zeros(2 * self.block, dtype=np.float32)
        self.X = np.zeros((n, k), dtype=np.complex64)
        self.X2 = np.zeros((n, k), dtype=np.float32)
        self._near = np.zeros(k, dtype=np.float32)
        self._pad = np.zeros(2 * self.block, dtype=np.float32)
        self._ypad = np.zeros(2 * self.block, dtype=np.float32)
        self._s_ey = np.zeros(k, dtype=np.complex64)
        self._s_yy = np.zeros(k, dtype=np.float32)
        self._s_ee = np.zeros(k, dtype=np.float32)
        self._s_pred = np.zeros(k, dtype=np.float32)
        #: Share of the error's power that is coherent with the echo estimate.
        self.coherent_share = 0.0
        #: Expected power spectrum of the echo the filter has not removed yet
        #: (from the last :meth:`step`), in the scaling of a ``2 * block`` FFT.
        self.residual_psd = np.zeros(k, dtype=np.float32)

    def soften(self) -> None:
        """Mark the coefficients as uncertain again (after the path moved)."""
        self.P[:] = self.p_cap

    def restart(self) -> None:
        """Drop the modelled path and start learning again; keeps the far-end
        history and the level statistics."""
        self.H[:] = 0.0
        self.P[:] = self.p_cap
        self._s_ey[:] = 0.0
        self._s_yy[:] = 0.0

    def _update_cap(self, x: np.ndarray, d: np.ndarray) -> None:
        """Bound ``P`` by what the signal levels allow the echo path to be."""
        px = float(np.dot(x, x))
        if px <= 1e-9 * self.block:
            return
        pd = float(np.dot(d, d))
        # A plain average at first, then a moving one over ~125 blocks (1 s).
        self._seen += 1
        w = max(1.0 / self._seen, 0.008)
        self._p_far += w * (px - self._p_far)
        self._p_mic += w * (pd - self._p_mic)
        # The floor (-60 dBFS) keeps the ratio sane for the first, nearly
        # empty block of an utterance, where it would otherwise be noise
        # divided by almost nothing.
        floor = 1e-6 * self.block
        cap = self.prior_scale * self._p_mic / (self._p_far + floor)
        cap = float(min(max(cap, 1e-10), self.p_init))
        if self._seen <= self.calibration:
            # Still calibrating: ``P`` is the ceiling times how much has been
            # learnt, and follows it both ways. The echo of a far end that has
            # just started has not reached the microphone yet, so the first
            # ratios are too low.
            self.P *= np.float32(cap / self.p_cap)
        else:
            # Afterwards the ceiling only limits. A rising ratio is as likely
            # the user speaking, and must not re-open a filter that has settled.
            np.minimum(self.P, cap, out=self.P)
        self.p_cap = cap

    # ------------------------------------------------------------------
    # Far-end history
    # ------------------------------------------------------------------

    def push_far(self, x: np.ndarray) -> None:
        """Advance the far-end history by one block without filtering."""
        m = self.block
        self._x[:m] = self._x[m:]
        self._x[m:] = x
        self.X[1:] = self.X[:-1]
        self.X2[1:] = self.X2[:-1]
        spec = np.fft.rfft(self._x).astype(np.complex64)
        self.X[0] = spec
        self.X2[0] = spec.real**2 + spec.imag**2

    def load_far(self, history: np.ndarray) -> None:
        """Rebuild the far-end history from its last ``taps + block`` samples."""
        m = self.block
        need = self.taps + m
        h = np.zeros(need, dtype=np.float32)
        tail = np.asarray(history, dtype=np.float32)[-need:]
        if tail.size:
            h[-tail.size :] = tail
        self._x[:] = 0.0
        self.X[:] = 0.0
        self.X2[:] = 0.0
        self._x[m:] = h[:m]
        for i in range(1, self.partitions + 1):
            self.push_far(h[i * m : (i + 1) * m])

    # ------------------------------------------------------------------
    # Filtering
    # ------------------------------------------------------------------

    def step(
        self, x: np.ndarray, d: np.ndarray, adapt: bool = True
    ) -> tuple[np.ndarray, np.ndarray]:
        """Process one block.

        ``x`` is the far-end block, ``d`` the microphone block. Returns
        ``(e, y)``: the microphone with the estimated echo removed, and that
        echo estimate.
        """
        m = self.block
        self.push_far(x)
        y = np.fft.irfft((self.H * self.X).sum(axis=0), n=2 * m)[m:].astype(np.float32)
        e = d - y
        self._pad[m:] = e
        E = np.fft.rfft(self._pad).astype(np.complex64)
        E2 = E.real**2 + E.imag**2
        s = self.near_smooth
        # Never below the current frame: the first block of a talk-over must
        # not be normalised by the quiet that came before it.
        self._near = np.maximum(s * self._near + (1.0 - s) * E2, E2)
        if adapt:
            self._update_cap(x, d)
        PX2 = self.P * self.X2
        resid = PX2.sum(axis=0)
        # Half of a 2·block frame is zero-padded, so E carries half the power
        # of an unwindowed frame.
        self.residual_psd = 0.5 * resid
        if not adapt:
            return e, y
        if self.match and self._match_covariance(y, E, E2):
            PX2 = self.P * self.X2
            resid = PX2.sum(axis=0)
        mu = self.P / (resid + 2.0 * self._near + 1e-10)
        # Gradient constraint: each partition is ``block`` taps long.
        g = np.fft.irfft(mu * np.conj(self.X) * E, n=2 * m, axis=1)
        g[:, m:] = 0.0
        a = self.forget
        self.H = (a * (self.H + self.step_size * np.fft.rfft(g, axis=1))).astype(
            np.complex64
        )
        a2 = a * a
        self.P = (
            a2 * (1.0 - self.learn * mu * self.X2) * self.P
            + (1.0 - a2) * (self.H.real**2 + self.H.imag**2)
        ).astype(np.float32)
        np.maximum(self.P, 1e-12, out=self.P)
        return e, y

    def _match_covariance(self, y: np.ndarray, E: np.ndarray, E2: np.ndarray) -> bool:
        self._ypad[self.block :] = y
        Y = np.fft.rfft(self._ypad).astype(np.complex64)
        lam = self.match_smooth
        self._s_ey = lam * self._s_ey + (1.0 - lam) * (E * np.conj(Y))
        self._s_yy = lam * self._s_yy + (1.0 - lam) * (Y.real**2 + Y.imag**2)
        self._s_ee = lam * self._s_ee + (1.0 - lam) * E2
        self._s_pred = lam * self._s_pred + (1.0 - lam) * self.residual_psd
        # Share of the error's power that the echo estimate predicts linearly.
        # Summed over all bins, because one bin's coherence is far too noisy:
        # unrelated signals look ``1 / frames`` coherent by chance.
        total = float(self._s_ee.sum()) + 1e-12
        coherent = float(
            ((self._s_ey.real**2 + self._s_ey.imag**2) / (self._s_yy + 1e-12)).sum()
        )
        frames = (1.0 + lam) / (1.0 - lam)
        measured = coherent / total - 1.5 / frames
        predicted = float(self._s_pred.sum()) / total
        self.coherent_share = max(measured, 0.0)
        # Only when the estimate is a real part of the picture. With no echo at
        # all (headphones) it is tiny, anything it correlates with is the
        # user's voice, and opening the filter up would cancel that instead.
        if float(self._s_yy.sum()) < 0.05 * total:
            return False
        # ``measured`` is a lower bound (only the coherent part), so aim above it.
        if measured > self.match_threshold and predicted < self.match_gain * measured:
            boost = min(self.match_gain * measured / (predicted + 1e-9), 2.0)
            self.P *= np.float32(boost)
            np.minimum(self.P, self.p_cap, out=self.P)
            return True
        return False

    # ------------------------------------------------------------------
    # Introspection and re-alignment
    # ------------------------------------------------------------------

    def impulse_response(self) -> np.ndarray:
        """The modelled echo path as ``taps`` time-domain coefficients."""
        w = np.fft.irfft(self.H, n=2 * self.block, axis=1)[:, : self.block]
        return w.reshape(-1).astype(np.float32)

    def set_impulse_response(self, w: np.ndarray) -> None:
        m = self.block
        frames = np.zeros((self.partitions, 2 * m), dtype=np.float32)
        frames[:, :m] = np.asarray(w, dtype=np.float32).reshape(self.partitions, m)
        self.H = np.fft.rfft(frames, axis=1).astype(np.complex64)

    def shift(self, samples: int) -> None:
        """Re-express the path after the far-end signal was delayed by
        ``samples`` (negative: advanced). Coefficients that fall off the ends
        are dropped; the caller should also reload the far-end history."""
        if samples == 0:
            return
        w = self.impulse_response()
        out = np.zeros_like(w)
        if abs(samples) < len(w):
            if samples > 0:
                out[: len(w) - samples] = w[samples:]
            else:
                out[-samples:] = w[: len(w) + samples]
        self.set_impulse_response(out)
