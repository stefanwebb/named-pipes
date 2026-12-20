"""
© 2025–2026, Stefan Webb. Some Rights Reserved.

Except where otherwise noted, this work is licensed under a
Creative Commons Attribution-ShareAlike 4.0 International License
https://creativecommons.org/licenses/by-sa/4.0/deed.en

ChatServer — ToolServer subclass that serves LLM chat inference.

Commands
--------
chat
    Streaming inference.  The server sends one ``{"event": "token",
    "text": "<chunk>", "done": false}`` event per generated token (or
    token batch), then a final ``{"event": "token", "text": "", "done":
    true}`` sentinel when generation is complete.

chat_blocking
    Non-streaming inference.  The server sends a single
    ``{"event": "reply", "text": "<full text>"}`` event when generation
    is complete.

Requests are answered one at a time, in the order they arrive: the model is
loaded and run on a single worker thread. A request that carries ``req_id``
has it echoed in every event that answers it. A request that fails is
answered with an ``error`` event (and, for ``chat``, the ``done`` sentinel),
so a client is never left waiting.
"""

import logging
import platform
from collections.abc import Callable
from enum import Enum

from pydantic import BaseModel, Field

from named_pipes import models
from named_pipes.chat.backends import Backend, ChatBackend, create_backend
from named_pipes.tools.model_server import ModelServer, ModelWorker

log = logging.getLogger(__name__)

__all__ = ["Backend", "ChatConfig", "ChatServer", "ChatState"]


class ChatState(Enum):
    LOADING = "loading"
    IDLE = "idle"
    INFERRING = "inferring"
    ERROR = "error"


class ChatConfig(BaseModel):
    name: str = "chat"
    model: str = "Qwen/Qwen3.5-0.8B"
    backend: Backend = Backend.MLX_LM if platform.system() == "Darwin" else Backend.VLLM
    description: str = "🤖 LLM chat server over a named pipe."
    help_text: str | None = None
    backend_kwargs: dict = Field(default_factory=lambda: {"max_tokens": 4096})
    # Passed to the tokenizer's chat template, e.g. {"enable_thinking": False}
    # to stop a reasoning model from streaming its scratchpad.
    template_kwargs: dict = Field(default_factory=dict)
    verbose: bool = True


class ChatServer(ModelServer):
    """ToolServer subclass that serves LLM chat inference.

    The backend is chosen with ``ChatConfig.backend`` (see
    ``named_pipes.chat.backends``): vLLM, MLX-LM or Hugging Face
    Transformers. Its framework is imported when the model loads, so the
    module can be loaded on platforms where only one backend is installed.
    Pass *backend* to inject a ready-made (unloaded) one, e.g. in tests.

    ``chat`` command (streaming)::

        {"pid": ..., "cmd": "chat", "messages": [{"role": ..., "content": ...}, ...]}

    Replies with one or more ``{"event": "token", "text": "<chunk>", "done": false}``
    events followed by a final ``{"event": "token", "text": "", "done": true}`` sentinel.

    ``chat_blocking`` command (non-streaming)::

        {"pid": ..., "cmd": "chat_blocking", "messages": [...]}

    Replies with a single ``{"event": "reply", "text": "<full text>"}`` event.
    """

    kind = "chat"
    registry_server = "chat"
    loading_state = ChatState.LOADING
    ready_state = ChatState.IDLE
    error_state = ChatState.ERROR

    def __init__(
        self, config: ChatConfig | None = None, backend: ChatBackend | None = None
    ):
        config = config if config is not None else ChatConfig()
        super().__init__(
            config.name,
            description=config.description,
            help_text=config.help_text,
            verbose=config.verbose,
        )
        self.config = config
        self.backend = backend or create_backend(
            config.backend, config.model, config.backend_kwargs, config.template_kwargs
        )

        # Registered before the model is there, so a request made while it
        # loads waits its turn behind the load instead of being refused.
        self.handler("chat")(self._handle_chat)
        self.handler("chat_blocking")(self._handle_chat_blocking)

        self.set_state(ChatState.LOADING)
        self._announce_models()
        # One thread loads the model and runs every request: MLX keeps GPU
        # state per thread, and no backend wants two generations at once.
        self._worker = ModelWorker(
            f"{config.name}-model",
            self.backend.load,
            self._load_succeeded,
            self._load_failed,
        )
        self._worker.start()

    def _list_interfaces(self) -> list[str]:
        return [*super()._list_interfaces(), "models", "chat"]

    def _models_in_use(self) -> dict[str, models.Entry | None]:
        # The chat server is not restricted to the registry: a model it does
        # not list loads, and is reported as unlisted.
        return {
            "model": models.find(
                "chat", "model", self.config.model, self.config.backend.value
            )
        }

    def _get_config(self) -> dict:
        return {
            "model": self.config.model,
            "backend": self.config.backend.value,
            "backend_kwargs": self.config.backend_kwargs,
            "template_kwargs": self.config.template_kwargs,
            "registry": self._registry_config(),
        }

    def wait_idle(self, timeout: float | None = None) -> bool:
        """Block until every request received so far has been answered."""
        return self._worker.wait_idle(timeout)

    # -----------------------------------------------------------------------
    # Verbose logging
    # -----------------------------------------------------------------------

    def msg_handler_fn(self, msg: dict, pid: int | None):
        self._trace(">>", msg.get("cmd"), msg)
        super().msg_handler_fn(msg, pid)

    def send_event(self, event: str, pid: int | None = None, /, **kwargs):
        self._trace("<<", event, {"event": event, **kwargs})
        super().send_event(event, pid, **kwargs)

    # -----------------------------------------------------------------------
    # Command handlers
    # -----------------------------------------------------------------------

    def _handle_chat(self, msg: dict, pid: int | None):
        messages, tag = self._request_fields(msg, pid)
        if messages is not None:
            self._worker.submit(lambda: self._run_stream(messages, pid, tag))

    def _handle_chat_blocking(self, msg: dict, pid: int | None):
        messages, tag = self._request_fields(msg, pid)
        if messages is not None:
            self._worker.submit(lambda: self._run_blocking(messages, pid, tag))

    def _request_fields(self, msg: dict, pid: int | None):
        """``(messages, reply fields)`` of a request; ``(None, _)`` if refused.

        The reply fields carry the request's ``req_id``, if it has one, to
        every event that answers it: those are sent from the worker thread,
        long after the handler has returned.
        """
        tag = self.request_tag(msg)
        messages = msg.get("messages", [])
        if not isinstance(messages, list) or not all(
            isinstance(m, dict) for m in messages
        ):
            self.reply(
                pid, "error", message="'messages' must be a list of objects", **tag
            )
            return None, tag
        if self._load_error is not None:
            self.reply(
                pid, "error", message=f"model failed to load: {self._load_error}", **tag
            )
            return None, tag
        return messages, tag

    # -----------------------------------------------------------------------
    # Inference (worker thread)
    # -----------------------------------------------------------------------

    def _run_stream(self, messages: list[dict], pid: int | None, tag: dict) -> None:
        def stream():
            for chunk in self.backend.stream(messages):
                self.reply(pid, "token", text=chunk, done=False, **tag)

        self._run(stream, pid, tag)
        # Always: a client reads until the sentinel, whatever happened before it.
        self.reply(pid, "token", text="", done=True, **tag)

    def _run_blocking(self, messages: list[dict], pid: int | None, tag: dict) -> None:
        def generate():
            self.reply(pid, "reply", text=self.backend.generate(messages), **tag)

        self._run(generate, pid, tag)

    def _run(self, inference: Callable[[], None], pid: int | None, tag: dict) -> None:
        """Run one request, reporting the state around it and any failure to *pid*."""
        if self._load_error is not None:
            self.reply(
                pid, "error", message=f"model failed to load: {self._load_error}", **tag
            )
            return
        self.set_state(ChatState.INFERRING)
        try:
            inference()
        except Exception as exc:
            log.exception("%s: inference failed", self._tool_name)
            self.reply(pid, "error", message=f"{type(exc).__name__}: {exc}", **tag)
        finally:
            self.set_state(ChatState.IDLE)

    # -----------------------------------------------------------------------
    # Cleanup
    # -----------------------------------------------------------------------

    def close(self):
        worker = getattr(self, "_worker", None)
        if worker is not None:
            worker.stop()
        super().close()
