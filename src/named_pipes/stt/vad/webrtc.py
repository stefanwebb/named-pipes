"""© 2025–2026, Stefan Webb. Some Rights Reserved.

Except where otherwise noted, this work is licensed under a
Creative Commons Attribution-ShareAlike 4.0 International License
https://creativecommons.org/licenses/by-sa/4.0/deed.en

WebRTC VAD baseline via ``webrtcvad-wheels``.

* **Model**: the GMM-based voice activity detector from Google's WebRTC
  (``common_audio/vad``), Python bindings from the ``webrtcvad-wheels`` fork of
  ``py-webrtcvad`` (prebuilt wheels incl. macOS arm64; same ``webrtcvad``
  import name).
* **Licence**: BSD-3-Clause (WebRTC); bindings MIT.
* **Frame**: 10, 20 or 30 ms (160/320/480 samples at 16 kHz); option
  ``frame_ms``, default 30.
* **Source**: https://github.com/daanzu/py-webrtcvad-wheels, PyPI
  ``webrtcvad-wheels``.

Output is a hard decision, mapped to probability 1.0 (speech) or 0.0 — so
``vad_threshold`` has no effect, and ROC/AUC figures for this VAD reflect a
single operating point. ``aggressiveness`` (0-3, default 3) trades misses for
false alarms.

Strengths: microseconds per frame, no weights, no dependencies beyond a tiny C
extension; a long-standing reference point.

Weaknesses (``Realtime ASR companion models.md``): many false alarms on
non-speech. In the controlled Whisper study, WebRTC gating left 12.5%
hallucinations and 68.3% WER on padded clips, against 0.2% / 8.0% with Silero
— the gap that shows VAD false-alarm rate, not the mere presence of a gate,
drives the benefit. Stationary broadband noise and music trigger it readily.
Use it as a lower bound in A/B runs, not in production.
"""

from __future__ import annotations

import numpy as np

from named_pipes.stt.pipeline.base import SAMPLE_RATE, VAD


class WebRTCVAD(VAD):
    def __init__(
        self,
        model: str | None = None,
        aggressiveness: int = 3,
        frame_ms: int = 30,
        **_options,
    ):
        if frame_ms not in (10, 20, 30):
            raise ValueError(
                f"WebRTC VAD supports 10, 20 or 30 ms frames, got {frame_ms}"
            )
        if not 0 <= int(aggressiveness) <= 3:
            raise ValueError(f"aggressiveness must be 0-3, got {aggressiveness}")
        self.model = model
        self.aggressiveness = int(aggressiveness)
        self.frame_samples = SAMPLE_RATE * frame_ms // 1000
        self._vad = None

    def load(self) -> None:
        if self._vad is not None:
            return
        try:
            import webrtcvad
        except ImportError as e:
            raise ImportError(
                "WebRTCVAD needs webrtcvad-wheels: pip install webrtcvad-wheels"
            ) from e
        self._webrtcvad = webrtcvad
        self._vad = webrtcvad.Vad(self.aggressiveness)

    def reset(self) -> None:
        # The C VAD adapts its noise/speech GMMs over time; a fresh instance is
        # the only way to clear that state.
        if self._vad is not None:
            self._vad = self._webrtcvad.Vad(self.aggressiveness)

    def __call__(self, frame: np.ndarray) -> float:
        if self._vad is None:
            raise RuntimeError("WebRTCVAD.load() has not been called")
        frame = np.asarray(frame, dtype=np.float32).reshape(-1)
        if frame.shape[0] != self.frame_samples:
            raise ValueError(
                f"WebRTCVAD expects {self.frame_samples}-sample frames, got {frame.shape[0]}"
            )
        pcm = (np.clip(frame, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()
        return 1.0 if self._vad.is_speech(pcm, SAMPLE_RATE) else 0.0

    def describe(self) -> dict:
        d = super().describe()
        d.update(aggressiveness=self.aggressiveness, binary=True)
        return d
