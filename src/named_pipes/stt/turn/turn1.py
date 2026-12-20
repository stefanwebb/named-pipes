"""© 2025–2026, Stefan Webb. Some Rights Reserved.

Except where otherwise noted, this work is licensed under a
Creative Commons Attribution-ShareAlike 4.0 International License
https://creativecommons.org/licenses/by-sa/4.0/deed.en

p99lab turn-1-mini — a streaming, audio-only end-of-turn model.

Model
    turn-1-mini v2 (p99turn 2.0.0, https://huggingface.co/p99lab/turn-1-mini):
    5,369,033 parameters, a causal conv + 6-layer windowed-attention trunk over
    a 4 kHz band-limited log-mel, 20 ms frames, evaluated in 160 ms steps with
    1.2 s of attention state. Apache-2.0 (keep the repo's ``NOTICE`` file: it
    carries the AMI / ICSI / otoSpeech CC BY 4.0 attributions; credit
    "turn-1-mini by p99lab"). English only.

Outputs
    ``eot``  P(the speaker's turn is over), one value per 20 ms frame.
    ``int``  P(this speaker's new vocalisation is a floor-taking interruption
             rather than a backchannel or laugh) — v2 head, PyTorch backend only.
    ``vad``  P(speaking) — v2 head, PyTorch backend only.
    Single-channel ``eot`` is v1's score unchanged in v2 (p99lab: max
    difference 1.5e-7), which is what the ONNX streaming graphs compute.

Backends
    ``backend="onnx"`` (default): the official fixed-shape step graph
    (``onnx/turn-1-mini.step*.onnx``) with the 4 kHz low-pass and log-mel
    inside; needs only numpy + onnxruntime. ``variant``: ``"float32"``
    (default, the benchmarked graph, 21.8 MB), ``"int8"`` (8-bit weights
    dequantised at load: the published 8-bit eot-bench result, 6.2 MB) or
    ``"int8dyn"`` (ORT dynamic quantisation, integer matmuls, fastest, not run
    on eot-bench). EOT only.
    ``backend="torch"``: ``p99turn.Turn1MiniV2`` (``turn-1-mini-v2
    .safetensors``) — also exposes ``int`` and ``vad``. Needs the p99turn wheel
    from the model repo::

        pip install "p99turn @ https://huggingface.co/p99lab/turn-1-mini/resolve/main/dist/p99turn-2.0.0-py3-none-any.whl"

Inputs / streaming
    Every frame of in-turn audio goes to :meth:`Turn1Mini.observe`, which runs
    one step per 2,560 samples (160 ms) and keeps the recurrent state; the
    engine's ``turn_audio`` window is not used (``window_s = 0``).
    ``poll_during_pause = True``: the engine asks on every VAD frame of a
    pause. When the pause lands between step boundaries, the ONNX backend
    answers "now" by running the step on the samples received so far, zero
    padded, against a *copy* of the state (the method p99lab's ONNX README
    prescribes); the real state only advances on full steps. The torch backend
    returns the newest finished frame (up to 160 ms old).

Calibration
    The scores are not calibrated probabilities. p99lab's single-channel
    default threshold is 0.36 (highest recall at a 10% false-alarm rate on
    their dev data); their eot-bench operating points for fixed latency
    budgets were 0.06-0.21. So that the engine's ``turn_threshold`` (default
    0.5) means the card's operating point, :meth:`predict` maps the raw score
    piecewise-linearly so that ``threshold`` → 0.5 (monotone, 0 → 0, 1 → 1).
    Pass ``threshold=None`` to get raw scores. The raw value is always in
    ``last_raw_prob``.

Cost
    p99lab: 2.63-2.65 ms per 160 ms step on one Arm server core (PyTorch v2);
    ORT float32 4.5 ms, int8dyn 1.0 ms on a Cortex-X925 (relative numbers).
    Measured on Apple Silicon: see the tests / module report.

Accuracy (eot-bench, English, single channel, self-reported by p99lab)
    22.6% false cut-offs at 300 ms (silence baseline 55.6%, Smart Turn v3.2
    35.2%), 9.6% at 600 ms; 849 ms latency at 5% cut-offs. 8-bit weights:
    23.8% / 9.5%.

Interruption (barge-in)
    With ``backend="torch"`` the INT score of the newest frame is kept in
    ``last_interrupt_prob`` (card default threshold 0.74 single channel; read
    it only within ~1 s of a new vocalisation while the agent holds the floor).
    The engine does not observe audio while the agent speaks (no open user
    turn), so barge-in use needs the caller to feed audio itself — e.g. call
    :meth:`observe` on mic audio during agent playback and read
    ``last_interrupt_prob``. Echo cancellation must come first.

Caveats
    English only; trained on 4 kHz band-limited meeting / telephone-style
    audio; pauses inside numbers, spelled letters and e-mail addresses are its
    hardest case (card). The multi-party / REST read-outs of v2 are not used
    here (single human channel, no agent-playback track).
"""

from __future__ import annotations

import os
import time

import numpy as np

from named_pipes import models
from named_pipes.stt.pipeline.base import TurnDetector

REPO = "p99lab/turn-1-mini"
STEP = 2560  # 160 ms at 16 kHz
FRAME = 320  # 20 ms
STATES = ("audio", "conv1", "conv2", "k", "v", "k_valid", "h6")
ONNX_VARIANTS = {
    "float32": "onnx/turn-1-mini.step.onnx",
    "int8": "onnx/turn-1-mini.step.int8.onnx",
    "int8dyn": "onnx/turn-1-mini.step.int8dyn.onnx",
}
WHEEL = "https://huggingface.co/p99lab/turn-1-mini/resolve/main/dist/p99turn-2.0.0-py3-none-any.whl"
DEFAULT_THRESHOLD = 0.36  # card: single-channel EOT default


def calibrate(p: float, threshold: float | None) -> float:
    """Monotone piecewise-linear map with ``threshold`` → 0.5."""
    if threshold is None or not 0.0 < threshold < 1.0:
        return p
    if p <= threshold:
        return 0.5 * p / threshold
    return 0.5 + 0.5 * (p - threshold) / (1.0 - threshold)


class _OnnxStream:
    def __init__(self, path: str, threads: int = 1) -> None:
        import onnxruntime as ort

        so = ort.SessionOptions()
        so.intra_op_num_threads = so.inter_op_num_threads = max(1, int(threads))
        so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        self.sess = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
        self.shapes = {
            i.name: tuple(i.shape)
            for i in self.sess.get_inputs()
            if i.name.startswith("state_")
        }
        self.out = ["probs"] + [f"new_state_{s}" for s in STATES]
        self.reset()

    def reset(self) -> None:
        self.state = {n: np.zeros(s, np.float32) for n, s in self.shapes.items()}

    def step(self, audio: np.ndarray, commit: bool = True) -> np.ndarray:
        res = self.sess.run(
            self.out,
            {
                "audio": audio.reshape(1, STEP).astype(np.float32, copy=False),
                **self.state,
            },
        )
        if commit:
            self.state = {f"state_{s}": r for s, r in zip(STATES, res[1:])}
        return np.asarray(res[0], np.float32).reshape(-1)


class Turn1Mini(TurnDetector):
    """turn-1-mini (v2) streaming end-of-turn detector.

    Options:
        backend: ``"onnx"`` (default) or ``"torch"`` (adds interruption + VAD).
        variant: ONNX graph — ``"float32"`` (default), ``"int8"``, ``"int8dyn"``.
        threads: ONNX Runtime threads (default 1). For torch, sets
            ``torch.set_num_threads`` only when given explicitly.
        threshold: raw score mapped to 0.5 (default 0.36; ``None`` = raw).
        exact_poll: ONNX only — answer between step boundaries with a padded
            peek step (default True); False returns the newest finished frame.
        revision: Hugging Face revision to pin.

    ``model`` is a repo id (default ``p99lab/turn-1-mini``), a local directory
    holding the repo files, or (ONNX) a local ``.onnx`` file.
    """

    window_s = 0.0
    poll_during_pause = True

    def __init__(
        self,
        model: str | None = None,
        backend: str = "onnx",
        variant: str = "float32",
        threads: int | None = None,
        threshold: float | None = DEFAULT_THRESHOLD,
        exact_poll: bool = True,
        revision: str | None = None,
        **_options,
    ):
        if backend not in ("onnx", "torch"):
            raise ValueError(f"backend must be 'onnx' or 'torch', got {backend!r}")
        if backend == "onnx" and variant not in ONNX_VARIANTS:
            raise ValueError(
                f"variant must be one of {sorted(ONNX_VARIANTS)}, got {variant!r}"
            )
        self.model = model or REPO
        self.backend = backend
        self.variant = variant
        self.threads = threads
        self.threshold = threshold
        self.exact_poll = exact_poll
        self.revision = revision
        self._onnx: _OnnxStream | None = None
        self._torch_model = None
        self._stream = None
        self.model_path: str | None = None
        self._init_state()
        #: Step timings (ms) of the most recent observe/predict calls.
        self.last_step_ms: float | None = None

    # ------------------------------------------------------------------
    def _init_state(self) -> None:
        self._pending = np.zeros(0, np.float32)
        self._peek: tuple[int, float] | None = None
        self.last_raw_prob: float | None = None
        self.last_interrupt_prob: float | None = None
        self.last_vad_prob: float | None = None
        #: Per-frame raw EOT scores of the turn so far (for analysis).
        self.eot_history: list[float] = []

    def _resolve(self, filename: str) -> str:
        m = self.model
        if os.path.isfile(m):
            return m
        if os.path.isdir(m):
            p = os.path.join(m, filename)
            if not os.path.isfile(p):
                raise FileNotFoundError(p)
            return p
        from huggingface_hub import hf_hub_download

        # The revision option, else the one the model registry pins.
        return hf_hub_download(
            m, filename, revision=self.revision or models.revision_of(m)
        )

    def load(self) -> None:
        if self._onnx is not None or self._torch_model is not None:
            return
        if self.backend == "onnx":
            self.model_path = self._resolve(ONNX_VARIANTS[self.variant])
            self._onnx = _OnnxStream(self.model_path, self.threads or 1)
            self._onnx.step(np.zeros(STEP, np.float32), commit=False)  # warm-up
        else:
            try:
                from p99turn import Turn1MiniV2
            except ImportError as e:
                raise ImportError(
                    "turn-1-mini backend='torch' needs the p99turn package (and torch, scipy, safetensors): "
                    f'pip install "p99turn[torch] @ {WHEEL}"'
                ) from e
            if self.threads:
                import torch

                torch.set_num_threads(int(self.threads))
            # Turn1MiniV2 accepts a repo id, a local directory or a .safetensors file.
            self._torch_model = Turn1MiniV2(self.model, revision=self.revision)
            self.model_path = self.model
            self._stream = self._torch_model.stream()
            self._stream.push([np.zeros(STEP, np.float32)])  # warm-up
            self._stream = self._torch_model.stream()
        self._init_state()

    def reset(self) -> None:
        if self._onnx is not None:
            self._onnx.reset()
        if self._torch_model is not None:
            self._stream = self._torch_model.stream()
        self._init_state()

    def close(self) -> None:
        self._onnx = None
        self._torch_model = None
        self._stream = None

    # ------------------------------------------------------------------
    def observe(self, audio: np.ndarray) -> None:
        if self._onnx is None and self._stream is None:
            raise RuntimeError("Turn1Mini.load() has not been called")
        self._pending = np.concatenate(
            [self._pending, np.asarray(audio, np.float32).reshape(-1)]
        )
        if len(self._pending) < STEP:
            return
        self._peek = None
        t = time.perf_counter()
        if self._onnx is not None:
            while len(self._pending) >= STEP:
                probs = self._onnx.step(self._pending[:STEP])
                self._pending = self._pending[STEP:]
                self.eot_history.extend(probs.tolist())
                self.last_raw_prob = float(probs[-1])
        else:
            n = (len(self._pending) // STEP) * STEP
            out = self._stream.push([self._pending[:n]])
            self._pending = self._pending[n:]
            eot, it, vad = out["eot"][0], out["int"][0], out["vad"][0]
            if len(eot):
                self.eot_history.extend(np.asarray(eot, np.float64).tolist())
                self.last_raw_prob = float(eot[-1])
                self.last_interrupt_prob = float(it[-1])
                self.last_vad_prob = float(vad[-1])
        self.last_step_ms = 1000.0 * (time.perf_counter() - t)

    def raw_score(self) -> float | None:
        """Raw P(end of turn) for "now" (the newest received sample)."""
        n = len(self._pending)
        if self._onnx is None or not self.exact_poll or n < FRAME:
            return self.last_raw_prob
        if self._peek is not None and self._peek[0] == n:
            return self._peek[1]
        buf = np.zeros(STEP, np.float32)
        buf[:n] = self._pending
        t = time.perf_counter()
        probs = self._onnx.step(buf, commit=False)
        self.last_step_ms = 1000.0 * (time.perf_counter() - t)
        p = float(probs[n // FRAME - 1])  # newest frame made only of real samples
        self._peek = (n, p)
        return p

    def predict(self, turn_audio: np.ndarray, text: str) -> float | None:
        p = self.raw_score()
        if p is None:
            return None
        return calibrate(p, self.threshold)

    def describe(self) -> dict:
        d = super().describe()
        d.update(
            backend=self.backend,
            variant=self.variant if self.backend == "onnx" else "v2-safetensors",
            threshold=self.threshold,
            path=self.model_path,
            interruption=self.backend == "torch",
        )
        return d
