"""
© 2025–2026, Stefan Webb. Some Rights Reserved.

Except where otherwise noted, this work is licensed under a
Creative Commons Attribution-ShareAlike 4.0 International License
https://creativecommons.org/licenses/by-sa/4.0/deed.en

The synthesis owner thread.

MLX keeps its GPU stream per thread, so a model loaded on one thread and
run on another fails with "There is no Stream(gpu, 0) in current thread".
``SynthesisWorker`` owns the backend: it loads, warms up and synthesises on
one dedicated thread, and runs any other backend call (voice cloning,
listing voices) on that same thread via :meth:`call`.

Cancellation is generation-based: :meth:`cancel` bumps a counter and sets
an event. Queued segments from an older generation are skipped, and the
running segment stops at its next chunk.
"""

from __future__ import annotations

import queue
import threading
import time
from collections.abc import Callable
from concurrent.futures import Future
from dataclasses import dataclass, field

from named_pipes.tts.backends.base import AudioChunk, SynthesisRequest, TTSBackend


@dataclass
class Segment:
    """One chunk of text to synthesise, part of utterance *utterance_id*."""

    utterance_id: str
    request: SynthesisRequest
    submitted: float = field(default_factory=time.monotonic)
    generation: int = 0


@dataclass
class UtteranceEnd:
    utterance_id: str
    generation: int = 0


@dataclass
class SegmentStats:
    utterance_id: str
    first_audio_s: float | None  # seconds from submit to first chunk
    audio_s: float
    synth_s: float
    chunks: int


@dataclass
class _Call:
    fn: Callable[[TTSBackend], object]
    future: Future


class SynthesisWorker:
    def __init__(
        self,
        backend: TTSBackend,
        *,
        on_chunk: Callable[[Segment, AudioChunk], None],
        on_segment_start: Callable[[Segment], None] = lambda s: None,
        on_segment_done: Callable[[Segment, SegmentStats], None] = lambda s, st: None,
        on_utterance_end: Callable[[str], None] = lambda uid: None,
        on_ready: Callable[[], None] = lambda: None,
        on_error: Callable[[str, BaseException], None] = lambda where, exc: None,
        warmup: bool = True,
    ):
        self.backend = backend
        self._on_chunk = on_chunk
        self._on_segment_start = on_segment_start
        self._on_segment_done = on_segment_done
        self._on_utterance_end = on_utterance_end
        self._on_ready = on_ready
        self._on_error = on_error
        self._warmup = warmup
        self._jobs: queue.Queue = queue.Queue()
        self._lock = threading.Lock()
        self._generation = 0
        self._cancel = threading.Event()
        self.ready = threading.Event()
        self.load_error: BaseException | None = None
        self.owner_ident: int | None = None
        self.busy = False
        self._thread = threading.Thread(target=self._run, name="tts-owner", daemon=True)

    # --- public API (any thread) -------------------------------------------

    def start(self) -> None:
        self._thread.start()

    @property
    def generation(self) -> int:
        with self._lock:
            return self._generation

    def submit(self, utterance_id: str, request: SynthesisRequest) -> None:
        with self._lock:
            gen = self._generation
        self._jobs.put(Segment(utterance_id, request, generation=gen))

    def end_utterance(self, utterance_id: str) -> None:
        with self._lock:
            gen = self._generation
        self._jobs.put(UtteranceEnd(utterance_id, generation=gen))

    def cancel(self) -> None:
        """Drop queued segments and stop the one being synthesised."""
        with self._lock:
            self._generation += 1
            self._cancel.set()
        kept = []
        while True:
            try:
                job = self._jobs.get_nowait()
            except queue.Empty:
                break
            if isinstance(job, _Call) or job is None:
                kept.append(job)
        for job in kept:
            self._jobs.put(job)

    def has_pending(self) -> bool:
        """True while a segment is running or work is queued."""
        return self.busy or not self._jobs.empty()

    def call(self, fn: Callable[[TTSBackend], object]) -> Future:
        """Run ``fn(backend)`` on the owner thread; return a Future."""
        fut: Future = Future()
        self._jobs.put(_Call(fn, fut))
        return fut

    def stop(self, timeout: float = 5.0) -> None:
        self.cancel()
        self._jobs.put(None)
        if self._thread.is_alive():
            self._thread.join(timeout=timeout)

    # --- owner thread -------------------------------------------------------

    def _run(self) -> None:
        self.owner_ident = threading.get_ident()
        try:
            self.backend.load()
            if self._warmup:
                self.backend.warmup()
        except BaseException as exc:  # noqa: BLE001 — report, keep serving calls
            self.load_error = exc
            self._on_error("load", exc)
        finally:
            self.ready.set()
        if self.load_error is None:
            self._on_ready()

        try:
            while True:
                job = self._jobs.get()
                if job is None:
                    return
                if isinstance(job, _Call):
                    self._run_call(job)
                elif isinstance(job, UtteranceEnd):
                    if job.generation == self.generation:
                        self._on_utterance_end(job.utterance_id)
                elif isinstance(job, Segment):
                    self._run_segment(job)
        finally:
            try:
                self.backend.close()
            except Exception as exc:  # noqa: BLE001 — shutting down anyway
                self._on_error("close", exc)

    def _run_call(self, job: _Call) -> None:
        if not job.future.set_running_or_notify_cancel():
            return
        try:
            if self.load_error is not None:
                raise RuntimeError(f"model failed to load: {self.load_error}")
            job.future.set_result(job.fn(self.backend))
        except BaseException as exc:  # noqa: BLE001 — handed to the caller
            job.future.set_exception(exc)

    def _run_segment(self, seg: Segment) -> None:
        with self._lock:
            if seg.generation != self._generation:
                return  # cancelled while queued
            self._cancel.clear()
        if self.load_error is not None:
            return
        self.busy = True
        self._on_segment_start(seg)
        t0 = time.monotonic()
        first: float | None = None
        audio_s = 0.0
        chunks = 0
        try:
            for chunk in self.backend.synthesize(seg.request, self._cancel):
                if self._cancel.is_set() or seg.generation != self.generation:
                    break
                if first is None:
                    first = time.monotonic() - seg.submitted
                audio_s += chunk.seconds
                chunks += 1
                self._on_chunk(seg, chunk)
        except Exception as exc:  # noqa: BLE001 — reported; the server keeps going
            self._on_error("synthesize", exc)
        finally:
            self.busy = False
        self._on_segment_done(
            seg,
            SegmentStats(
                utterance_id=seg.utterance_id,
                first_audio_s=first,
                audio_s=audio_s,
                synth_s=time.monotonic() - t0,
                chunks=chunks,
            ),
        )
