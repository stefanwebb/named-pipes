"""© 2025–2026, Stefan Webb. Some Rights Reserved.

Except where otherwise noted, this work is licensed under a
Creative Commons Attribution-ShareAlike 4.0 International License
https://creativecommons.org/licenses/by-sa/4.0/deed.en

Inworld SAVA — joint streaming speech and end-of-turn detection.

* **Model**: SAVA ("semantic acoustic voice activity"), released 18 November
  2026: 128-bin log-mel front end, a 3x Mamba-2 + 1x sliding-window attention
  trunk (hidden 512) and two attention heads — a speech head with an on-time
  and a 3-frame **lookahead** readout, and an end-of-turn head (horizons 0, 5,
  10, 20 frames) conditioned on the previous frame's on-time speech
  probability. 25.5M parameters (51 MB safetensors). Default weights
  ``inworld/sava`` (pinned revision + SHA-256 inside the package).
* **Licence**: Apache-2.0 (code and weights).
* **Frame**: 640 samples (40 ms) at 16 kHz.
* **Source**: https://github.com/inworld-ai/sava, PyPI ``inworld-sava``
  (``from inworld import sava``), https://huggingface.co/inworld/sava.
  Runs on PyTorch (CPU). An unofficial ONNX export exists
  (``Binu30/sava-onnx``; its streaming graph exposes only the lookahead speech
  output) but is not used here.

Lookahead and lag. The lookahead readout emitted at frame ``t`` judges frame
``t - 3`` — its verdict arrives **120 ms after the audio**, and the first three
values after :meth:`reset` are the no-speech floor (~1e-13). The engine
treats whatever we return as describing the current frame, so:

- ``mode="lookahead"`` (default; what ``sava.Session`` reports as "speech"
  and what Inworld benchmarks): the more accurate verdict, but every VAD
  transition the engine sees — onset and the start of a pause — is 120 ms
  late. Onsets are covered by the engine's pre-roll (320 ms default); pause
  detection, and thus endpointing, is delayed by 120 ms. We do not try to
  re-align it.
- ``mode="on_time"``: the on-time readout for the current frame. No lag, a
  little less accurate.

After every call ``last_turn_prob`` holds P(the turn has ended by now) at the
horizon selected by ``turn_horizon`` (default 0 = now); this output is always on
time. ``last_turn_probs`` holds all horizons, ``last_speech_on_time`` and
``last_speech_lookahead`` both speech readouts. The ``sava`` turn detector reads
``last_turn_prob``.

Strengths (``Realtime ASR companion models.md``, vendor numbers only): ahead
of Silero 6.2.1 on seven of nine Inworld tests, partly thanks to the
lookahead; one model replaces VAD + turn detector; under 3 ms per frame on one
M3 Max thread.

Weaknesses: 14x Silero's parameter count (25.5M vs ~1.8M) and ~40x its
per-frame CPU cost; Inworld says it triggers on distant speech such as a
far-off TV and trails Silero on Mandarin meeting data. All benchmarks so far
are Inworld's own (VAD vs Silero, end-of-turn vs Smart Turn v3.2).
:meth:`reset` (the engine calls it at every turn end) clears the trunk's
context, so the turn head starts each turn without the previous one's history.
"""

from __future__ import annotations

import numpy as np

from named_pipes.stt.pipeline.base import VAD

_FRAME = 640


class SAVAVAD(VAD):
    """Inworld SAVA, 40 ms frames, speech + end-of-turn probabilities.

    Options:
        mode: ``"lookahead"`` (default, 120 ms late) or ``"on_time"``.
        turn_horizon: index into the model's turn horizons (0, 5, 10, 20
            frames) used for ``last_turn_prob`` (default 0).
        torch_threads: if set, ``torch.set_num_threads`` (process-wide).
        device: torch device (default ``"cpu"``).
    """

    frame_samples = _FRAME

    def __init__(
        self,
        model: str | None = None,
        mode: str = "lookahead",
        turn_horizon: int = 0,
        torch_threads: int | None = None,
        device: str = "cpu",
        **_options,
    ):
        if mode not in ("lookahead", "on_time"):
            raise ValueError(f"mode must be 'lookahead' or 'on_time', got {mode!r}")
        self.model = model or "inworld/sava"
        self.mode = mode
        self.turn_horizon = int(turn_horizon)
        self.torch_threads = torch_threads
        self.device = device
        self.lag_frames = 0
        self.last_turn_prob = None
        self.last_turn_probs: np.ndarray | None = None
        self.last_speech_on_time: float | None = None
        self.last_speech_lookahead: float | None = None
        self._net = None
        self._state = None

    def load(self) -> None:
        if self._net is not None:
            return
        try:
            import torch
            from inworld import sava
        except ImportError as e:
            raise ImportError(
                "SAVAVAD needs inworld-sava (and torch): pip install inworld-sava"
            ) from e
        self._torch = torch
        if self.torch_threads:
            torch.set_num_threads(int(self.torch_threads))
        try:
            net = sava.load(self.model, device=self.device)
        except RuntimeError as e:
            raise RuntimeError(
                f"could not load SAVA weights {self.model!r}: {e}. The default 'inworld/sava' "
                "is public on Hugging Face (no token needed); check network access or pass a "
                "local path to sava.safetensors."
            ) from e
        if not 0 <= self.turn_horizon < len(net.cfg.turn_horizons):
            raise ValueError(
                f"turn_horizon must index {net.cfg.turn_horizons}, got {self.turn_horizon}"
            )
        self._net = net
        self.lag_frames = net.lookahead_frames if self.mode == "lookahead" else 0
        self._has_la = net.lookahead_frames > 0
        self.reset()

    def reset(self) -> None:
        self.last_turn_prob = None
        self.last_turn_probs = None
        self.last_speech_on_time = None
        self.last_speech_lookahead = None
        if self._net is not None:
            torch = self._torch
            self._state = self._net.init_state(
                1, torch.device(self.device), torch.float32
            )

    def __call__(self, frame: np.ndarray) -> float:
        if self._net is None:
            raise RuntimeError("SAVAVAD.load() has not been called")
        frame = np.asarray(frame, dtype=np.float32).reshape(-1)
        if frame.shape[0] != _FRAME:
            raise ValueError(
                f"SAVAVAD expects {_FRAME}-sample frames, got {frame.shape[0]}"
            )
        torch = self._torch
        pcm = torch.from_numpy(frame.copy())[None].to(self.device)
        with torch.inference_mode():
            out, self._state = self._net.step(pcm, self._state)
            on_time = torch.sigmoid(out.speech[0, -1].float())
            turns = torch.sigmoid(out.turn[0, -1].float())
            la = (
                torch.sigmoid(out.lookahead[0, -1].float()) if self._has_la else on_time
            )
        self.last_speech_on_time = float(on_time)
        self.last_speech_lookahead = float(la)
        self.last_turn_probs = turns.cpu().numpy()
        self.last_turn_prob = float(self.last_turn_probs[self.turn_horizon])
        return (
            self.last_speech_lookahead
            if self.mode == "lookahead"
            else self.last_speech_on_time
        )

    def describe(self) -> dict:
        d = super().describe()
        d.update(mode=self.mode, lag_ms=self.lag_frames * 40, emits_turn=True)
        return d
