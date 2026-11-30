"""© 2025–2026, Stefan Webb. Some Rights Reserved.

Except where otherwise noted, this work is licensed under a
Creative Commons Attribution-ShareAlike 4.0 International License
https://creativecommons.org/licenses/by-sa/4.0/deed.en

Kyutai STT (delayed-streams modeling) on MLX through ``moshi-mlx``.

Models (CC-BY-4.0, https://github.com/kyutai-labs/delayed-streams-modeling):

* ``kyutai/stt-1b-en_fr-mlx`` (default) — ~1B, English + French, text delayed
  0.5 s behind the audio, semantic end-of-speech heads (exposed as ``eou``).
* ``kyutai/stt-2.6b-en-mlx`` — ~2.6B, English, 2.5 s delay, needs 1 s of
  silence before each utterance (done in :meth:`reset`); no end-of-speech heads.
* ``kyutai/stt-1b-en_fr-candle`` — the PyTorch-format 1B checkpoint, loaded
  with ``load_pytorch_weights``; includes the end-of-speech heads directly.

A decoder-only transformer reads 12.5 Hz Mimi tokens (24 kHz audio, one 80 ms
frame per step) and writes one text token per step, a fixed delay behind the
audio. Output is append-only (``ASRUpdate.delta``). The pipeline's 16 kHz audio
is resampled to 24 kHz with :class:`StreamResampler`. :meth:`flush` drains the
delayed text by stepping ``delay + flush_margin_s`` of silence, minus any
quiet frames the engine already fed (the endpointing silence), so with
``turn="silence"`` the 1B flush is nearly free while the 2.6B still pays up to
~2.7 s of model steps.

End of speech: the 1B checkpoint has four extra heads; following Kyutai's
reference script, head 2's first class is the end-of-speech probability. The
MLX repo ships without them, so ~100 KB of tensors are fetched once by HTTP
range request from the matching candle checkpoint (same model signature) and
cached under ``~/.cache/named_pipes/kyutai``. ``ASRUpdate(eou=True)`` fires
once when the probability crosses ``eou_threshold`` after speech (re-armed
only by new text decoded with the probability back under half the
threshold). Measured on synthetic speech (EN and FR) it fires once, 0.2-0.6 s
after the last voiced sample.

Two ways to run
---------------

``moshi-mlx`` 0.3.0 pins ``huggingface-hub<0.29``, ``mlx<0.27`` and
``numpy<2.3``, which conflict with parakeet-mlx / mlx-audio. The pins are
stale rather than real: the STT path was verified working with mlx 0.32.5,
huggingface-hub 2.5.0 and numpy 2.3.5 (the main environment's versions).

1. In-process (simplest; chosen automatically when ``moshi_mlx`` imports)::

       uv pip install --no-deps moshi-mlx==0.3.0 sentencepiece
       # rustymimi==0.4.1 too if you want mimi="rust"

   ``sphn``/``aiohttp`` are only needed by moshi-mlx's TTS and web UI.

2. Out-of-process worker (exactly-pinned separate venv; used when ``python=``
   or ``NAMED_PIPES_KYUTAI_PYTHON`` is set)::

       uv venv -p 3.12 ~/.venvs/kyutai
       uv pip install -p ~/.venvs/kyutai/bin/python moshi-mlx==0.3.0
       export NAMED_PIPES_KYUTAI_PYTHON=~/.venvs/kyutai/bin/python

   :mod:`named_pipes.stt.asr.kyutai_worker` is run as a script
   (``python -I kyutai_worker.py``), so the worker venv needs neither this
   package nor scipy. PCM goes over stdin, JSON token lines come back on
   stdout. With ``sync=True`` (default) :meth:`accept` waits for the worker
   to process each chunk, matching in-process semantics; ``sync=False`` lets
   the engine thread run ahead and picks up tokens on the next call.
   The worker never outlives its owner: :meth:`close`, any failed exchange
   (timeout, worker error, crash) and garbage collection / interpreter exit
   (``weakref.finalize``) send quit and then kill + reap it, and the worker
   exits by itself when its stdin closes (parent died).

Token timings (``emits_timings``): text token ``k`` (the ``k``-th 80 ms
frame after :meth:`reset`, excluding the 2.6B's silence prefix) gets the raw
span ``[k x 80 ms - delay, +80 ms)`` (``delay`` = ``audio_delay_seconds``
from the model config), computed in the engine and carried on the worker's
``text`` events as ``t0``/``t1``. A whitespace-only token is held and
prepended to the next one, so word boundaries survive
:func:`~named_pipes.stt.pipeline.base.tokens_to_words`. ``timing_offset_ms``
(signed) is added to every time.

Calibration (``timing_offset_ms`` default, 1B, worker mode): measured through
``VoicePipeline(asr="kyutai", vad="energy", turn="silence")`` on 4 clips of
single words synthesised with macOS ``say`` (trimmed, joined with 80-250 ms
gaps and one 600 ms pause; 35 words). Raw times (already minus the 0.5 s
delay) were still +440 ms late on average at word starts, so the default is
-440 ms; after it, start MAE 50 ms (58% within 50 ms, 91% within 100 ms),
end MAE 279 ms (one 80 ms span per token under-estimates word ends). ``say``
concatenations are out of domain; treat the numbers as indicative. The 2.6B
was not measured (it reuses the 1B default, which is likely wrong for its
2.5 s delay).

Both modes share the Hugging Face cache. Measured for the 1B on an M5
(16 GB), 7.1 s ``say`` clip, 80 ms chunks, MLX Mimi: RTF 0.32-0.36 in both
modes; first text ~0.85 s after speech onset (0.5 s model delay + the first
word); ``flush`` ~110 ms with 0.3 s of trailing silence fed, ~30 ms inside the
pipeline (``turn="silence"`` already fed the drain); load 0.8 s in-process /
2.9 s for a worker; peak RSS 2.1 GB in-process, or 2.2 GB in the worker with
the parent staying at ~30 MB. French transcribed correctly. The 2.6B
(5.2 GB of weights) was not run on the 16 GB test machine.
"""

from __future__ import annotations

import collections
import importlib.util
import json
import os
import queue
import struct
import subprocess
import threading
import time
import weakref

import numpy as np

from named_pipes.stt.asr._timing import shift
from named_pipes.stt.pipeline.base import (
    ASRUpdate,
    StreamingASR,
    StreamResampler,
    TokenTiming,
)

_KYUTAI_SR = 24000
_WORKER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kyutai_worker.py")
_ENV_PYTHON = "NAMED_PIPES_KYUTAI_PYTHON"
#: Calibrated ``timing_offset_ms`` (module docstring).
DEFAULT_TIMING_OFFSET_MS = -440.0


def _terminate(proc: subprocess.Popen, grace_s: float = 5.0) -> None:
    """Ask the worker to quit, then kill it; always reaps it (no orphans)."""
    if proc.poll() is not None:
        return
    try:
        proc.stdin.write(b"Q" + struct.pack("<I", 0))
        proc.stdin.close()
    except Exception:
        pass
    try:
        proc.wait(timeout=grace_s)
    except Exception:
        proc.kill()
        try:
            proc.wait(timeout=5)
        except Exception:
            pass


class KyutaiASR(StreamingASR):
    """Options:

    mode: ``"auto"`` (worker if a python is configured, else in-process),
        ``"inprocess"`` or ``"worker"``.
    python: worker interpreter (else ``$NAMED_PIPES_KYUTAI_PYTHON``).
    vad: use the end-of-speech heads when available (default True).
    eou_threshold: end-of-speech probability for ``eou`` (0.5).
    vad_head: which extra head to read (2, as in Kyutai's script).
    mimi: ``"mlx"`` (default, GPU) or ``"rust"`` (rustymimi, CPU) audio tokenizer.
    flush_margin_s: extra silence stepped in :meth:`flush` beyond the delay.
    silence_credit: count already-fed trailing silence towards the drain.
    sync: worker mode only — wait for each chunk to be processed (True).
    timeout_s / load_timeout_s: worker response timeouts.
    timing_offset_ms: signed correction added to token times (calibrated).
    """

    emits_timings = True

    def __init__(
        self,
        model: str | None = None,
        mode: str = "auto",
        python: str | None = None,
        vad: bool = True,
        eou_threshold: float = 0.5,
        vad_head: int = 2,
        mimi: str = "mlx",
        flush_margin_s: float = 0.16,
        silence_credit: bool = True,
        sync: bool = True,
        timeout_s: float = 60.0,
        load_timeout_s: float = 1800.0,
        timing_offset_ms: float = DEFAULT_TIMING_OFFSET_MS,
        **_options,
    ):
        self.model = model or "kyutai/stt-1b-en_fr-mlx"
        self.mode = mode
        self.python = python or os.environ.get(_ENV_PYTHON) or None
        self.vad = bool(vad)
        self.eou_threshold = float(eou_threshold)
        self.vad_head = int(vad_head)
        self.mimi = mimi
        self.flush_margin_s = float(flush_margin_s)
        self.silence_credit = bool(silence_credit)
        self.sync = bool(sync)
        self.timeout_s = float(timeout_s)
        self.load_timeout_s = float(load_timeout_s)
        self.timing_offset_ms = float(timing_offset_ms)
        self._ws_hold: dict | None = None  # whitespace-only token held back
        self._audio_s = 0.0  # audio accepted since reset
        big = "2.6b" in self.model.lower()
        self.latency_ms = 2500 if big else 500
        self.emits_eou = self.vad and not big
        self.info: dict = {}
        self._rs = StreamResampler(16000, _KYUTAI_SR)
        self._engine = None  # in-process KyutaiEngine
        self._proc: subprocess.Popen | None = None
        self._finalizer: weakref.finalize | None = None
        self._q: queue.Queue = queue.Queue()
        self._stderr: collections.deque = collections.deque(maxlen=40)

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def _resolve_mode(self) -> str:
        if self.mode in ("inprocess", "worker"):
            return self.mode
        if self.python:
            return "worker"
        if importlib.util.find_spec("moshi_mlx") is not None:
            return "inprocess"
        raise RuntimeError(
            "Kyutai STT needs moshi-mlx: either `uv pip install --no-deps moshi-mlx "
            "sentencepiece` into this environment, or create a separate venv with "
            f"moshi-mlx and set {_ENV_PYTHON} (or python=) to its interpreter. "
            "See named_pipes.stt.asr.kyutai."
        )

    def load(self) -> None:
        mode = self._resolve_mode()
        self.mode = mode
        if mode == "inprocess":
            from named_pipes.stt.asr.kyutai_worker import KyutaiEngine

            self._engine = KyutaiEngine(
                repo=self.model,
                vad=self.vad,
                vad_head=self.vad_head,
                eou_threshold=self.eou_threshold,
                flush_margin_s=self.flush_margin_s,
                silence_credit=self.silence_credit,
                mimi=self.mimi,
            )
            self.info = self._engine.load()
        else:
            self._start_worker()
        self.latency_ms = int(
            round(1000 * float(self.info.get("delay_s", self.latency_ms / 1000)))
        )
        self.emits_eou = bool(self.info.get("vad", False))
        self._rs.reset()

    def _start_worker(self) -> None:
        if not self.python:
            raise RuntimeError(f"worker mode needs python= or ${_ENV_PYTHON}")
        cmd = [
            os.path.expanduser(self.python),
            "-I",
            _WORKER,
            "--repo",
            self.model,
            "--vad-head",
            str(self.vad_head),
            "--eou-threshold",
            str(self.eou_threshold),
            "--flush-margin-s",
            str(self.flush_margin_s),
            "--mimi",
            self.mimi,
        ]
        if not self.vad:
            cmd.append("--no-vad")
        if not self.silence_credit:
            cmd.append("--no-silence-credit")
        self._q = queue.Queue()
        self._stderr.clear()
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=0,
        )
        self._proc = proc
        # Kills the worker if this object is garbage-collected or the
        # interpreter exits without close() (weakref.finalize runs at exit).
        self._finalizer = weakref.finalize(self, _terminate, proc, 1.0)
        q, err = self._q, self._stderr
        threading.Thread(
            target=self._read_stdout, args=(proc, q), daemon=True, name="kyutai-out"
        ).start()
        threading.Thread(
            target=self._read_stderr, args=(proc, err), daemon=True, name="kyutai-err"
        ).start()
        try:
            ev = self._wait({"ready", "error"}, self.load_timeout_s)[-1]
        except BaseException:
            self.close()
            raise
        if ev["ev"] == "error":
            self.close()
            raise RuntimeError(f"Kyutai worker failed to load: {ev.get('msg')}")
        self.info = {k: v for k, v in ev.items() if k != "ev"}

    # Pipe readers: plain IO threads, no MLX in this process.
    @staticmethod
    def _read_stdout(proc: subprocess.Popen, q: queue.Queue) -> None:
        for line in proc.stdout:
            try:
                q.put(json.loads(line))
            except ValueError:
                continue
        q.put({"ev": "_eof"})

    @staticmethod
    def _read_stderr(proc: subprocess.Popen, err: collections.deque) -> None:
        for line in proc.stderr:
            err.append(line.decode("utf-8", "replace").rstrip())

    def _wait(self, kinds: set[str], timeout: float) -> list[dict]:
        """Collect events until one whose kind is in ``kinds`` arrives."""
        out: list[dict] = []
        deadline = time.monotonic() + timeout
        while True:
            left = deadline - time.monotonic()
            if left <= 0:
                raise TimeoutError(f"Kyutai worker timed out waiting for {kinds}")
            try:
                ev = self._q.get(timeout=left)
            except queue.Empty:
                continue
            if ev["ev"] == "_eof":
                tail = "\n".join(self._stderr)
                raise RuntimeError(f"Kyutai worker exited unexpectedly:\n{tail}")
            out.append(ev)
            if ev["ev"] in kinds:
                return out

    def _drain(self) -> list[dict]:
        out = []
        while True:
            try:
                ev = self._q.get_nowait()
            except queue.Empty:
                return out
            if ev["ev"] == "_eof":
                tail = "\n".join(self._stderr)
                raise RuntimeError(f"Kyutai worker exited unexpectedly:\n{tail}")
            out.append(ev)

    def _send(self, cmd: bytes, payload: bytes = b"") -> None:
        assert self._proc is not None and self._proc.stdin is not None
        self._proc.stdin.write(cmd + struct.pack("<I", len(payload)) + payload)
        self._proc.stdin.flush()

    def close(self) -> None:
        self._engine = None
        proc, self._proc = self._proc, None
        fin, self._finalizer = self._finalizer, None
        if fin is not None:
            fin.detach()
        if proc is not None:
            _terminate(proc)

    def _guard(self, fn, *args):
        """Run a worker exchange; on any failure kill the worker, then re-raise."""
        try:
            return fn(*args)
        except BaseException:
            self.close()
            raise

    # ------------------------------------------------------------------
    # Streaming
    # ------------------------------------------------------------------

    def _text_update(self, e: dict) -> ASRUpdate | None:
        """Delta (with its timing when the event carries one) for a text event.

        Whitespace-only pieces are held and prepended to the next piece."""
        if self._ws_hold is not None:
            held, self._ws_hold = self._ws_hold, None
            e = {**e, "s": held["s"] + e["s"], "t0": held.get("t0", e.get("t0"))}
        text = e["s"]
        if not text.strip():
            self._ws_hold = e
            return None
        if "t0" not in e or e["t0"] is None:  # older worker: no times
            return ASRUpdate(delta=text)
        off, hi = self.timing_offset_ms / 1000.0, self._audio_s
        t0 = shift(float(e["t0"]), off, hi)
        t1 = shift(float(e.get("t1", e["t0"])), off, hi)
        return ASRUpdate(delta=text, timings=[TokenTiming(text, t0, max(t0, t1))])

    def _to_updates(self, events: list[dict], final: bool = False) -> list[ASRUpdate]:
        out = []
        for e in events:
            if e["ev"] == "text":
                u = self._text_update(e)
                if u is not None:
                    out.append(u)
            elif e["ev"] == "eou":
                out.append(ASRUpdate(eou=True))
            elif e["ev"] == "error":
                raise RuntimeError(f"Kyutai worker error: {e.get('msg')}")
        if final and self._ws_hold is not None:
            held, self._ws_hold = self._ws_hold, None
            t = shift(float(held.get("t0") or 0.0), self.timing_offset_ms / 1000.0)
            timings = [TokenTiming(held["s"], t, t)] if "t0" in held else None
            out.append(ASRUpdate(delta=held["s"], timings=timings))
        return out

    def reset(self) -> None:
        self._rs.reset()
        self._ws_hold = None
        self._audio_s = 0.0
        if self._engine is not None:
            self._engine.reset()
        elif self._proc is not None:
            # Fire and forget: the worker resets (and steps the 2.6B's silence
            # prefix) while this thread carries on; commands stay ordered.
            self._guard(self._reset_worker)

    def _reset_worker(self) -> None:
        self._drain()
        self._send(b"R")

    def accept(self, audio: np.ndarray) -> list[ASRUpdate]:
        a = np.asarray(audio, dtype=np.float32).reshape(-1)
        if a.size == 0:
            return []
        self._audio_s += a.size / 16000
        pcm = self._rs(a)
        if self._engine is not None:
            return self._to_updates(self._engine.feed(pcm))
        if self._proc is None:
            raise RuntimeError("call load() first")
        return self._guard(self._accept_worker, pcm)

    def _accept_worker(self, pcm: np.ndarray) -> list[ASRUpdate]:
        self._send(b"A", pcm.astype("<f4").tobytes())
        events = self._wait({"ack"}, self.timeout_s) if self.sync else self._drain()
        return self._to_updates(events)

    def flush(self) -> list[ASRUpdate]:
        if self._engine is not None:
            return self._to_updates(self._engine.flush(), final=True)
        if self._proc is None:
            return []
        return self._guard(self._flush_worker)

    def _flush_worker(self) -> list[ASRUpdate]:
        self._send(b"F")
        return self._to_updates(self._wait({"flushed"}, self.timeout_s), final=True)

    def describe(self) -> dict:
        d = super().describe()
        d.update(mode=self.mode, python=self.python, info=self.info)
        return d
