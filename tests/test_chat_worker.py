"""
© 2025–2026, Stefan Webb. Some Rights Reserved.

Except where otherwise noted, this work is licensed under a
Creative Commons Attribution-ShareAlike 4.0 International License
https://creativecommons.org/licenses/by-sa/4.0/deed.en

Tests for how the chat server runs requests: one at a time on the thread that
loaded the model, each answered even when it fails. Real FIFOs, fake backend.
"""

import os
import sys
import threading
import time
from unittest.mock import MagicMock, patch

import pytest

from named_pipes.chat import Backend, ChatConfig, ChatServer
from named_pipes.chat.backends import ChatBackend, TransformersBackend, create_backend
from named_pipes.tools.client import ToolClient


class FakeBackend(ChatBackend):
    def __init__(self, hold_load: bool = False):
        super().__init__("fake", {}, {})
        #: Set to let load() finish; set from the start unless *hold_load*.
        self.load_gate = threading.Event()
        if not hold_load:
            self.load_gate.set()
        self.threads: set[int] = set()
        self.running = 0
        self.most_at_once = 0
        self._lock = threading.Lock()

    def load(self) -> None:
        self.threads.add(threading.get_ident())
        assert self.load_gate.wait(10)

    def _enter(self):
        self.threads.add(threading.get_ident())
        with self._lock:
            self.running += 1
            self.most_at_once = max(self.most_at_once, self.running)

    def _leave(self):
        with self._lock:
            self.running -= 1

    def generate(self, messages: list[dict]) -> str:
        self._enter()
        try:
            text = messages[-1]["content"] if messages else ""
            if text == "explode":
                raise RuntimeError("out of memory")
            time.sleep(0.05)
            return text.upper()
        finally:
            self._leave()

    def stream(self, messages):
        self._enter()
        try:
            text = messages[-1]["content"] if messages else ""
            for word in text.split():
                if word == "explode":
                    raise RuntimeError("out of memory")
                time.sleep(0.01)
                yield word
        finally:
            self._leave()


@pytest.fixture
def chat(request):
    backend = FakeBackend(**getattr(request, "param", {}))
    config = ChatConfig(name=f"t{os.getpid()}chatw", verbose=False)
    with ChatServer(config, backend=backend) as server:
        server.listen()
        yield server, backend
        backend.load_gate.set()  # never leave the worker waiting at teardown


def _collect(client: ToolClient, until):
    """Every event the client receives until *until(events)* is true."""
    events: list[dict] = []
    done = threading.Event()

    def on_event(msg):
        if msg["event"] == "state_changed":
            return
        events.append(msg)
        if until(events):
            done.set()

    client.on_any(on_event)
    return events, done


def _user(text: str) -> list[dict]:
    return [{"role": "user", "content": text}]


def test_requests_run_one_at_a_time_on_the_thread_that_loaded_the_model(chat):
    server, backend = chat
    replies: list[dict] = []
    done = threading.Event()
    with ToolClient(server.name) as client:

        @client.on("reply")
        def _(msg):
            replies.append(msg)
            if len(replies) == 6:
                done.set()

        for n in range(6):
            client.send_command("chat_blocking", messages=_user(f"m{n}"), req_id=n)
        assert done.wait(10)
    assert [r["text"] for r in replies] == [f"M{n}" for n in range(6)]
    assert [r["req_id"] for r in replies] == list(range(6))
    assert backend.most_at_once == 1, "two generations ran on the model at once"
    assert len(backend.threads) == 1, "the model was used off the thread that loaded it"


def test_a_stream_is_answered_in_order_and_ends_with_the_sentinel(chat):
    server, _ = chat
    with ToolClient(server.name) as client:
        events, done = _collect(client, lambda ev: ev[-1].get("done") is True)
        client.send_command("chat", messages=_user("one two three"), req_id="r1")
        assert done.wait(5)
    assert [e["text"] for e in events] == ["one", "two", "three", ""]
    assert [e["done"] for e in events] == [False, False, False, True]
    assert {e["req_id"] for e in events} == {"r1"}


def test_a_stream_that_fails_is_reported_and_still_ends(chat):
    server, _ = chat
    with ToolClient(server.name) as client:
        events, done = _collect(client, lambda ev: ev[-1].get("done") is True)
        client.send_command("chat", messages=_user("fine explode never"))
        assert done.wait(5), "the client was left waiting for the end of the stream"
        assert [e["event"] for e in events] == ["token", "error", "token"]
        assert "out of memory" in events[1]["message"]
        # The server is not stuck in an error state: the next request is served.
        reply = client.request("chat_blocking", messages=_user("again"))
        assert reply["text"] == "AGAIN"
        assert client.request("get_state")["state"] == "idle"


def test_a_blocking_request_that_fails_is_answered_with_an_error(chat):
    server, _ = chat
    with ToolClient(server.name) as client:
        reply = client.request("chat_blocking", messages=_user("explode"))
        assert reply["event"] == "error"
        assert "RuntimeError: out of memory" in reply["message"]


@pytest.mark.parametrize("messages", ["hello", [1, 2], {"role": "user"}])
def test_messages_of_the_wrong_shape_are_refused(chat, messages):
    server, backend = chat
    with ToolClient(server.name) as client:
        reply = client.request("chat_blocking", messages=messages)
        assert reply["event"] == "error"
        assert "messages" in reply["message"]
    assert backend.most_at_once == 0


@pytest.mark.parametrize("chat", [{"hold_load": True}], indirect=True)
def test_the_server_answers_while_the_model_loads_and_requests_wait_for_it(chat):
    server, backend = chat
    with ToolClient(server.name) as client:
        assert client.request("get_state")["state"] == "loading"
        assert client.request("ping")["event"] == "pong"
        # A request made now is not refused for being early: it waits its turn.
        replies: list[dict] = []
        answered = threading.Event()

        @client.on("reply")
        def _(msg):
            replies.append(msg)
            answered.set()

        client.send_command("chat_blocking", messages=_user("early"))
        assert client.request("ping")["event"] == "pong"
        assert not answered.is_set()
        backend.load_gate.set()
        assert answered.wait(5)
        assert replies[0]["text"] == "EARLY"


def test_get_config_reports_the_model_and_backend(chat):
    server, _ = chat
    with ToolClient(server.name) as client:
        config = client.request("get_config")
    assert config["model"] == server.config.model
    assert config["backend"] == server.config.backend.value


def test_every_backend_in_the_enum_can_be_created():
    for backend in Backend:
        assert isinstance(create_backend(backend, "m", {}, {}), ChatBackend)


def test_a_backend_that_was_never_implemented_is_rejected_by_the_config():
    with pytest.raises(ValueError):
        ChatConfig(backend="vllm_mlx")


def test_transformers_reads_max_tokens_as_max_new_tokens():
    """The default config says max_tokens, which generate() rejects."""
    fake_torch, fake_transformers = MagicMock(), MagicMock()
    fake_torch.backends.mps.is_available.return_value = False
    fake_torch.cuda.is_available.return_value = False
    backend = TransformersBackend("m", ChatConfig().backend_kwargs, {})
    with patch.dict(
        sys.modules, {"torch": fake_torch, "transformers": fake_transformers}
    ):
        backend.load()
        backend.generate(_user("hi"))
    model = fake_transformers.AutoModelForCausalLM.from_pretrained.return_value.to.return_value
    kwargs = model.generate.call_args.kwargs
    assert kwargs["max_new_tokens"] == 4096
    assert "max_tokens" not in kwargs


def test_a_transformers_stream_whose_generation_dies_does_not_hang():
    fake_torch, fake_transformers = MagicMock(), MagicMock()
    fake_torch.backends.mps.is_available.return_value = False
    fake_torch.cuda.is_available.return_value = False

    class Streamer:
        def __init__(self, *args, **kwargs):
            self._ended = threading.Event()

        def end(self):
            self._ended.set()

        def __iter__(self):
            assert self._ended.wait(5), "nothing ended the stream"
            return iter(())

    fake_transformers.TextIteratorStreamer = Streamer
    backend = TransformersBackend("m", {}, {})
    with patch.dict(
        sys.modules, {"torch": fake_torch, "transformers": fake_transformers}
    ):
        backend.load()
        backend._model.generate.side_effect = RuntimeError("cuda out of memory")
        with pytest.raises(RuntimeError, match="cuda out of memory"):
            list(backend.stream(_user("hi")))


def test_every_chat_backend_is_in_the_registry_under_the_same_value():
    """The dashboard maps one enum to the other; a misspelt value breaks it."""
    from named_pipes.registry import BACKENDS
    from named_pipes.registry import Backend as RegistryBackend

    for backend in Backend:
        assert RegistryBackend[backend.name].value == backend.value
    for backend, entry in BACKENDS.items():
        assert backend.value == entry.name, backend
