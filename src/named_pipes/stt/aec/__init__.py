"""© 2025–2026, Stefan Webb. Some Rights Reserved.

Except where otherwise noted, this work is licensed under a
Creative Commons Attribution-ShareAlike 4.0 International License
https://creativecommons.org/licenses/by-sa/4.0/deed.en
"""

"""Acoustic echo cancellation: removes the agent's own voice from the microphone."""

from named_pipes.stt.aec.canceller import KalmanEchoCanceller
from named_pipes.stt.aec.reference import ArrayReference, Reference, RingReference

__all__ = ["ArrayReference", "KalmanEchoCanceller", "Reference", "RingReference"]
