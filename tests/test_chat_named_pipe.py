"""
© 2025–2026, Stefan Webb. Some Rights Reserved.

Except where otherwise noted, this work is licensed under a
Creative Commons Attribution-ShareAlike 4.0 International License
https://creativecommons.org/licenses/by-sa/4.0/deed.en

Unit tests for chat_named_pipe.ChatNamedPipe (backends stubbed, no real FIFOs).
"""

import os
import sys
import threading
from unittest.mock import MagicMock, patch

import pytest

from named_pipes.pipes import text as text_named_pipe

# Stub vllm before importing ChatNamedPipe
mock_vllm = MagicMock()
sys.modules.setdefault("vllm", mock_vllm)

from named_pipes.chat import Backend, ChatConfig, ChatServer
from named_pipes.chat.server import ChatState

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _fresh_vllm_mock():
    """Every test shares one stub: forget the calls the last test made."""
    mock_vllm.reset_mock()


def run_chat(pipe, msg):
    """Send a ``chat`` command and wait for the inference thread it starts."""
    before = set(threading.enumerate())
    pipe._handlers["chat"](msg, msg["pid"])
    for thread in set(threading.enumerate()) - before:
        thread.join(5)
        assert not thread.is_alive(), "inference did not finish"


def make_chat_pipe(
    backend=Backend.VLLM,
    reply="Hello!",
    backend_kwargs=None,
    template_kwargs=None,
    **chatconfig_kwargs,
):
    """Return a loaded ChatServer with filesystem and backend calls patched.

    The server loads its model on a background thread; this waits for it, so
    a test never looks at the backend before it exists.
    """
    if backend is Backend.VLLM:
        mock_output = MagicMock()
        mock_output.outputs[0].text = reply
        mock_vllm.LLM.return_value.chat.return_value = [mock_output]

    config = ChatConfig(
        name="test-chat",
        model="mock-model",
        backend=backend,
        description=chatconfig_kwargs.get("description", "A chat tool"),
        help_text=chatconfig_kwargs.get("help_text", "Chat help"),
        backend_kwargs=backend_kwargs or {},
        template_kwargs=template_kwargs or {},
    )

    with (
        patch.object(text_named_pipe, "ensure_pipe"),
        patch.object(text_named_pipe.os, "pipe", return_value=(-1, -1)),
        patch.object(text_named_pipe.os, "open", return_value=3),
        patch.object(text_named_pipe.os, "fdopen", return_value=MagicMock()),
        patch(
            "named_pipes.tools.server.scan_pipes",
            return_value={"connected": [], "orphaned": []},
        ),
    ):
        pipe = ChatServer(config)
        assert pipe._model_ready.wait(5), "model did not load"
    return pipe


# ---------------------------------------------------------------------------
# TestChatNamedPipe
# ---------------------------------------------------------------------------


class TestChatNamedPipe:
    def test_chat_handler_registered(self):
        pipe = make_chat_pipe()
        assert "chat" in pipe._handlers

    def test_chat_sends_response_to_sender(self):
        import json

        pipe = make_chat_pipe(reply="Hi there!")
        pipe.send_message = MagicMock()

        pipe._infer_stream([{"role": "user", "content": "Hey"}], 1)

        pipe.send_message.assert_any_call(
            json.dumps({"event": "token", "text": "Hi there!", "done": False}), 1
        )

    def test_chat_passes_messages_to_llm(self):
        pipe = make_chat_pipe()
        pipe.send_response = MagicMock()

        conversation = [{"role": "user", "content": "What is 2+2?"}]
        msg = {"pid": 1, "cmd": "chat", "messages": conversation}
        run_chat(pipe, msg)

        call_args = mock_vllm.LLM.return_value.chat.call_args
        passed_messages = call_args[0][0]
        assert passed_messages == conversation

    def test_sampling_params_forwarded(self):
        make_chat_pipe(backend_kwargs={"temperature": 0.7, "max_tokens": 256})

        mock_vllm.SamplingParams.assert_called_once_with(
            temperature=0.7, max_tokens=256
        )

    def test_template_kwargs_reach_vllm(self):
        pipe = make_chat_pipe(template_kwargs={"enable_thinking": False})

        pipe._infer([{"role": "user", "content": "Hi"}])

        kwargs = mock_vllm.LLM.return_value.chat.call_args.kwargs
        assert kwargs == {"chat_template_kwargs": {"enable_thinking": False}}

    def test_no_template_kwargs_by_default(self):
        pipe = make_chat_pipe()

        pipe._infer([{"role": "user", "content": "Hi"}])

        assert mock_vllm.LLM.return_value.chat.call_args.kwargs == {}

    def test_template_kwargs_reach_the_mlx_chat_template(self):
        fake_mlx_lm = MagicMock()
        tokenizer = MagicMock()
        fake_mlx_lm.load.return_value = (MagicMock(), tokenizer)
        messages = [{"role": "user", "content": "Hi"}]

        with patch.dict(sys.modules, {"mlx_lm": fake_mlx_lm}):
            pipe = make_chat_pipe(
                backend=Backend.MLX_LM, template_kwargs={"enable_thinking": False}
            )
        pipe._infer(messages)

        tokenizer.apply_chat_template.assert_called_once_with(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )

    def test_empty_messages_default(self):
        pipe = make_chat_pipe()
        pipe.send_response = MagicMock()

        msg = {"pid": 1, "cmd": "chat"}
        run_chat(pipe, msg)

        call_args = mock_vllm.LLM.return_value.chat.call_args
        passed_messages = call_args[0][0]
        assert passed_messages == []

    def test_pipe_name_includes_tool_name(self):
        pipe = make_chat_pipe()
        assert pipe._pipe_name == "/tmp/tool-test-chat"


# ---------------------------------------------------------------------------
# A model that cannot be loaded (real FIFOs)
# ---------------------------------------------------------------------------


def _unloadable(tag: str) -> dict:
    """Config fields for a chat server whose backend package is missing."""
    return {"name": f"t{os.getpid()}{tag}", "model": "none", "backend": "mlx_lm"}


def test_a_failed_model_load_stops_the_server(capsys):
    with (
        patch.dict(sys.modules, {"mlx_lm": None}),  # importing it now fails
        ChatServer(ChatConfig(**_unloadable("load"))) as server,
    ):
        stopped = server.listen()
        assert stopped.wait(5), "the server kept running without a model"
        assert server.load_error
        assert server._state is ChatState.ERROR
    assert "[CHAT] model failed to load" in capsys.readouterr().err


def test_cpipe_serve_chat_exits_with_an_error_when_the_model_fails(capsys):
    from named_pipes.app import cli

    with (
        patch.dict(sys.modules, {"mlx_lm": None}),
        pytest.raises(SystemExit) as exit_info,
    ):
        cli._serve("chat", chat_overrides=_unloadable("serve"))
    assert exit_info.value.code == 1
    assert "[CHAT] model failed to load" in capsys.readouterr().err
    assert not os.path.exists(f"/tmp/tool-t{os.getpid()}serve")
