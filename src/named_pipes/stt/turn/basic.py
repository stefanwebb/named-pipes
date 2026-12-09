"""© 2025–2026, Stefan Webb. Some Rights Reserved.

Except where otherwise noted, this work is licensed under a
Creative Commons Attribution-ShareAlike 4.0 International License
https://creativecommons.org/licenses/by-sa/4.0/deed.en

Model-free end-of-turn policies.

* ``SilenceTurn`` — no opinion; the engine closes the turn at ``max_silence_ms``.
  This is the 55.6%-false-cut-off-at-300-ms baseline from eot-bench.
* ``ASREOUTurn`` — closes the turn as soon as the recognizer emits an
  end-of-utterance signal (Parakeet Realtime EOU's ``<EOU>`` token, median
  160 ms), with silence as the fallback.
* ``SAVATurn`` — reads the turn-ended probability Inworld SAVA computes
  alongside speech probability every 40 ms (requires ``vad="sava"``).
"""

from __future__ import annotations

import logging

import numpy as np

from named_pipes.stt.pipeline.base import VAD, ASRUpdate, StreamingASR, TurnDetector

log = logging.getLogger(__name__)


class SilenceTurn(TurnDetector):
    window_s = 0.0

    def __init__(self, model: str | None = None, **_options):
        self.model = model

    def predict(self, turn_audio: np.ndarray, text: str) -> float | None:
        return None


class ASREOUTurn(TurnDetector):
    """End the turn on the recognizer's own end-of-utterance signal.

    ``immediate=True`` (default) closes the turn the moment the EOU arrives,
    even before the VAD reports a pause. With ``immediate=False`` the EOU is
    remembered and the turn closes at the next ``pause_ms`` silence.
    """

    window_s = 0.0

    def __init__(self, model: str | None = None, immediate: bool = True, **_options):
        self.model = model
        self.immediate = immediate
        self._eou = False
        self._asr: StreamingASR | None = None

    def bind(self, *, vad=None, asr=None) -> None:
        self._asr = asr
        if asr is not None and not getattr(asr, "emits_eou", False):
            log.warning(
                "asr-eou: %s does not emit EOU; falling back to silence-only endpointing",
                type(asr).__name__,
            )

    def reset(self) -> None:
        self._eou = False

    def on_asr_update(self, update: ASRUpdate, text: str) -> bool:
        if update.eou:
            self._eou = True
            return self.immediate
        return False

    def predict(self, turn_audio: np.ndarray, text: str) -> float | None:
        return 1.0 if self._eou else None


class SAVATurn(TurnDetector):
    """Turn-ended probability from Inworld SAVA's joint head."""

    window_s = 0.0
    poll_during_pause = True

    def __init__(self, model: str | None = None, **_options):
        self.model = model
        self._vad: VAD | None = None

    def bind(self, *, vad=None, asr=None) -> None:
        self._vad = vad
        if vad is None or not hasattr(vad, "last_turn_prob"):
            raise ValueError("turn='sava' requires vad='sava'")

    def predict(self, turn_audio: np.ndarray, text: str) -> float | None:
        return getattr(self._vad, "last_turn_prob", None)
