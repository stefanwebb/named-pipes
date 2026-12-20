"""
© 2025–2026, Stefan Webb. Some Rights Reserved.

Except where otherwise noted, this work is licensed under a
Creative Commons Attribution-ShareAlike 4.0 International License
https://creativecommons.org/licenses/by-sa/4.0/deed.en

ModelServer — the part of a ToolServer that every model-backed server shares.

A server that owns a model has the same life whatever the model does: it is
``loading`` while the weights come in, it answers ``ping`` and ``get_state``
all the while, and it ends up ready or in ``error``. The chat, TTS, STT and
motion servers each used to do this their own way; this is the one way.

``ModelWorker`` is the thread that owns a model: frameworks that keep
per-thread GPU state (MLX) need the model loaded and run on one thread, and
no model wants two generations at once.
"""

import logging
import queue
import threading
from collections.abc import Callable
from concurrent.futures import Future
from enum import Enum

from named_pipes import models
from named_pipes.logs import enable_console_logging
from named_pipes.tools.server import ToolServer
from named_pipes.utils import install_hint

log = logging.getLogger(__name__)


class ModelWorker:
    """One thread that loads a model, then runs jobs one at a time, in order.

    ``load`` runs first, on the worker thread. Then each job passed to
    :meth:`submit` runs there too, so the model is only ever touched by the
    thread that loaded it and never by two requests at once.
    """

    def __init__(
        self,
        name: str,
        load: Callable[[], None],
        on_loaded: Callable[[], None],
        on_failed: Callable[[BaseException], None],
    ):
        self._load = load
        self._on_loaded = on_loaded
        self._on_failed = on_failed
        self._jobs: queue.Queue = queue.Queue()
        self._idle = threading.Event()
        self._idle.set()
        self._lock = threading.Lock()
        self._outstanding = 0
        self._thread = threading.Thread(target=self._run, name=name, daemon=True)

    def start(self) -> None:
        self._thread.start()

    def submit(self, fn: Callable[[], object]) -> Future:
        """Run ``fn()`` on the worker thread after the jobs already queued."""
        future: Future = Future()
        with self._lock:
            self._outstanding += 1
            self._idle.clear()
        self._jobs.put((fn, future))
        return future

    def wait_idle(self, timeout: float | None = None) -> bool:
        """Block until every submitted job has finished. True if they have."""
        return self._idle.wait(timeout)

    def stop(self, timeout: float | None = 5.0) -> None:
        """Finish the job that is running, drop the rest, and end the thread."""
        self._jobs.put(None)
        if self._thread.is_alive() and self._thread is not threading.current_thread():
            self._thread.join(timeout)

    def _run(self) -> None:
        try:
            self._load()
        except BaseException as exc:
            self._on_failed(exc)
        else:
            self._on_loaded()
        while True:
            job = self._jobs.get()
            if job is None:
                return
            fn, future = job
            if future.set_running_or_notify_cancel():
                try:
                    future.set_result(fn())
                except BaseException as exc:
                    future.set_exception(exc)
                    log.exception("job failed on %s", self._thread.name)
            with self._lock:
                self._outstanding -= 1
                if self._outstanding == 0:
                    self._idle.set()


class ModelServer(ToolServer):
    """A ToolServer that loads a model in the background.

    A subclass sets the three state members it uses for the shared part of
    its life, then either calls :meth:`_start_loading` with a function that
    loads the model on a thread of its own, or, when the model has to be
    loaded on a particular thread, calls :meth:`_load_succeeded` /
    :meth:`_load_failed` itself from there.

    The listener is never used to load: ``ping``, ``get_state`` and the other
    built-in commands are answered from the moment the server is created.
    """

    #: Server type for install hints (``chat``, ``tts``, ``stt``); ``None`` for none.
    kind: str | None = None
    #: The server's section of the model registry (``tts``, ``stt-batch``);
    #: ``None`` for a server that has none. With one, the server answers
    #: ``list_models`` (the ``models`` interface).
    registry_server: str | None = None
    #: State members of the subclass's own enum; the values go on the wire.
    loading_state: Enum
    ready_state: Enum
    error_state: Enum
    #: Stop serving when the model cannot be loaded. Nothing can reload it, so
    #: a server left running would only ever answer with the same error; the
    #: process that waits on ``listen()`` sees it end and can exit non-zero.
    #: A server that can be given a different model while it runs sets this
    #: to False.
    stop_on_load_failure = True

    def __init__(
        self,
        name: str,
        *,
        description: str,
        help_text: str | None = None,
        verbose: bool = False,
    ):
        if verbose:
            enable_console_logging(verbose=True)
        super().__init__(name, description=description, help_text=help_text)
        self._verbose = verbose
        self._model_ready = threading.Event()
        self._load_error: str | None = None
        self._load_thread: threading.Thread | None = None
        if self.registry_server is not None:
            self.handler("list_models")(self._handle_list_models)

    # --- the model registry ---

    def _models_in_use(self) -> dict[str, models.Entry | None]:
        """The registry entry in each slot this server fills.

        ``None`` for an unlisted model, loaded with ``allow_unvetted``.
        A subclass with a registry section says what it loads.
        """
        return {}

    def _announce_models(self, slots: tuple[str, ...] | None = None) -> None:
        """Log what the registry says about the models about to be loaded.

        *slots* names the ones loaded now, for a server that loads the
        others only when a request asks for them.
        """
        for slot, entry in self._models_in_use().items():
            if slots is not None and slot not in slots:
                continue
            if entry is None:
                log.warning(
                    "%s: the %s is not in the model registry: it has not been vetted",
                    self._tool_name,
                    "model" if slot == "model" else f"{slot}'s model",
                )
            elif (notice := entry.notice()) is not None:
                log.warning("%s: %s", self._tool_name, notice)

    def _registry_config(self) -> dict:
        """What ``get_config`` reports of the registry, by slot."""
        return {
            slot: (
                {"alias": None, "status": "unlisted"}
                if entry is None
                else {
                    "alias": entry.alias,
                    "status": entry.status,
                    "revision": entry.revision,
                }
            )
            for slot, entry in self._models_in_use().items()
        }

    def _list_models(self) -> list[dict]:
        """The server's registry entries, for ``list_models``."""
        return [e.to_dict() for e in models.entries(self.registry_server)]

    def _handle_list_models(self, _msg: dict, pid: int | None) -> None:
        in_use = {
            slot: entry.alias if entry is not None else None
            for slot, entry in self._models_in_use().items()
        }
        current = in_use.get("model") if set(in_use) <= {"model"} else in_use
        self.reply(pid, "models", models=self._list_models(), current=current)

    # --- loading ---

    @property
    def load_error(self) -> str | None:
        """Why the model failed to load, or ``None``."""
        return self._load_error

    def wait_until_ready(self, timeout: float | None = None) -> bool:
        """Block until the model has loaded (or failed). True if it loaded."""
        self._model_ready.wait(timeout)
        return self._model_ready.is_set() and self._load_error is None

    def _start_loading(self, load: Callable[[], None]) -> None:
        """Run ``load()`` on a background thread and record how it ended."""
        self.set_state(self.loading_state)

        def run():
            try:
                load()
            except Exception as exc:
                self._load_failed(exc)
            else:
                self._load_succeeded()

        self._load_thread = threading.Thread(
            target=run, daemon=True, name=f"{self._tool_name}-load"
        )
        self._load_thread.start()

    def _load_succeeded(self) -> None:
        self._load_error = None
        self.set_state(self.ready_state)
        self._model_ready.set()

    def _load_failed(self, exc: BaseException) -> None:
        """Record and report a failed load, then stop or stay, as configured."""
        hint = install_hint(exc, self.kind) if self.kind else None
        self._load_error = hint or str(exc) or type(exc).__name__
        log.error("%s: model failed to load: %s", self._tool_name, self._load_error)
        self.set_state(self.error_state)
        self.broadcast("error", message=f"model failed to load: {self._load_error}")
        self._model_ready.set()
        if self.stop_on_load_failure:
            self.stop()

    def _reject_unless_ready(self, pid: int | None) -> bool:
        """Answer *pid* with an error and return True if the model cannot be used."""
        if not self._model_ready.is_set():
            self.reply(pid, "error", message="model is still loading")
            return True
        if self._load_error is not None:
            self.reply(
                pid, "error", message=f"model failed to load: {self._load_error}"
            )
            return True
        return False

    def _unknown_command(self, cmd: str, pid: int | None) -> None:
        # A server that registers its commands once the model is there would
        # otherwise call them unknown to a client that is merely early.
        if not self._model_ready.is_set():
            self.reply(
                pid,
                "error",
                message=f"'{cmd}' is not available yet: the model is still loading",
            )
            return
        super()._unknown_command(cmd, pid)

    # --- verbose tracing ---

    #: Commands and events left out of the verbose trace: health checks.
    _untraced = frozenset({"ping", "pong"})

    def _trace(self, direction: str, name: object, payload: dict) -> None:
        if self._verbose and name not in self._untraced:
            log.info("%s %s %s", self._tool_name, direction, _brief(payload))


def _brief(payload: dict, limit: int = 400) -> str:
    """One line for the trace; long values (audio, tensors) are cut."""
    text = repr(payload)
    return text if len(text) <= limit else f"{text[:limit]}… ({len(text)} chars)"
