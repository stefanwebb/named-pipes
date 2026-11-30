"""
© 2025–2026, Stefan Webb. Some Rights Reserved.

Except where otherwise noted, this work is licensed under a
Creative Commons Attribution-ShareAlike 4.0 International License
https://creativecommons.org/licenses/by-sa/4.0/deed.en

Run any backend in a spawned child process.

Two Metal models in one process can hang (the STT server moved its forced
aligner out of process for this reason), and a crash in native code takes
the whole server down. ``SubprocessBackend`` keeps the model in a child and
streams PCM back over a ``multiprocessing`` pipe — about 96 KB/s at 24 kHz
float32, far below what a pipe can carry.

Set ``TTSConfig.isolate = True`` to use it.
"""

from __future__ import annotations

import multiprocessing as mp
import threading
from collections.abc import Iterator

import numpy as np

from named_pipes.tts.backends.base import (
    AudioChunk,
    SynthesisRequest,
    TTSBackend,
    VoiceInfo,
)


def _child_main(conn, profile, options, cancel) -> None:
    from named_pipes.tts.backends import create_backend

    backend = None
    try:
        while True:
            try:
                msg = conn.recv()
            except EOFError:
                return
            op = msg[0]
            try:
                if op == "load":
                    backend = create_backend(profile, options=options)
                    backend.load()
                    if msg[1]:
                        backend.warmup()
                    conn.send(("ok", backend.sample_rate))
                elif op == "synth":
                    request = SynthesisRequest(**msg[1])
                    for chunk in backend.synthesize(request, cancel):
                        conn.send(
                            (
                                "chunk",
                                np.asarray(chunk.pcm, np.float32).tobytes(),
                                chunk.sample_rate,
                            )
                        )
                        if cancel.is_set():
                            break
                    conn.send(("done",))
                elif op == "voices":
                    conn.send(("ok", [v.to_dict() for v in backend.voices()]))
                elif op == "clone":
                    conn.send(("ok", backend.clone_voice(*msg[1:]).to_dict()))
                elif op == "close":
                    conn.send(("ok", None))
                    return
                else:
                    conn.send(("error", f"unknown op {op!r}"))
            except Exception as exc:  # noqa: BLE001 — every failure goes to the parent
                conn.send(("error", f"{type(exc).__name__}: {exc}"))
    finally:
        if backend is not None:
            backend.close()


class SubprocessBackend(TTSBackend):
    name = "subprocess"

    def __init__(self, profile, options=None):
        super().__init__(profile, options)
        self.name = f"{profile.backend} (subprocess)"
        ctx = mp.get_context("spawn")
        self._conn, child_conn = ctx.Pipe()
        self._cancel = ctx.Event()
        self._proc = ctx.Process(
            target=_child_main,
            args=(child_conn, profile, self.options, self._cancel),
            daemon=True,
            name=f"tts-{profile.alias}",
        )
        self._warmup_in_child = bool(self.options.get("warmup", True))

    def _rpc(self, *msg):
        self._conn.send(msg)
        reply = self._conn.recv()
        if reply[0] == "error":
            raise RuntimeError(reply[1])
        return reply[1]

    def load(self) -> None:
        self._proc.start()
        self.sample_rate = int(self._rpc("load", self._warmup_in_child))

    def warmup(self) -> None:
        pass  # done in the child during load

    def synthesize(
        self, request: SynthesisRequest, cancel: threading.Event
    ) -> Iterator[AudioChunk]:
        self._cancel.clear()
        self._conn.send(
            (
                "synth",
                {
                    "text": request.text,
                    "voice": request.voice,
                    "lang": request.lang,
                    "speed": request.speed,
                    "extra": request.extra,
                },
            )
        )
        while True:
            # Poll so a cancel from the server reaches the child promptly.
            while not self._conn.poll(0.02):
                if cancel.is_set():
                    self._cancel.set()
                if not self._proc.is_alive():
                    raise RuntimeError("TTS child process died")
            reply = self._conn.recv()
            kind = reply[0]
            if kind == "chunk":
                if cancel.is_set():
                    self._cancel.set()
                    continue  # drain until "done" so the pipe stays in sync
                pcm = np.frombuffer(reply[1], dtype=np.float32).copy()
                yield AudioChunk(pcm=pcm, sample_rate=int(reply[2]))
            elif kind == "done":
                return
            elif kind == "error":
                raise RuntimeError(reply[1])

    def voices(self) -> list[VoiceInfo]:
        return [VoiceInfo(**v) for v in self._rpc("voices")]

    def clone_voice(self, name, ref_audio, ref_text=None) -> VoiceInfo:
        return VoiceInfo(**self._rpc("clone", name, ref_audio, ref_text))

    def close(self) -> None:
        if self._proc.is_alive():
            try:
                self._rpc("close")
            except (OSError, EOFError, RuntimeError):
                pass
            self._proc.join(timeout=5)
            if self._proc.is_alive():
                self._proc.terminate()
