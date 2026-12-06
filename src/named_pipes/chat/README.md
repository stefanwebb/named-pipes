# named_pipes.chat

LLM chat inference server over named pipes. Accepts conversation messages from connected clients and streams or returns model-generated replies.

Pipe: `/tmp/tool-chat`

## Classes

### `ChatServer`

`ToolServer` subclass. Implements the `CHAT` interface on top of the base `ToolServer` commands.

**Supported commands**

| Command | Description |
|---|---|
| `chat` | Streaming inference — emits `token` events per token batch, then a `token` with `done: true` |
| `chat_blocking` | Synchronous inference — emits a single `reply` event |

The server loads the model in the background and enforces a state machine so only one inference runs at a time (chat commands during `loading` get an `error` event):

```
LOADING → IDLE → INFERRING → IDLE
                           → ERROR
```

If the model cannot be loaded, the server prints the reason, goes to `ERROR` and stops; `listen()`'s event is set, `load_error` holds the reason, and `cpipe --serve chat` exits with status 1.

Streaming inference runs in a dedicated thread to avoid blocking the listener loop.

---

### `ChatConfig`

Pydantic model holding server configuration.

| Field | Type | Default | Description |
|---|---|---|---|
| `name` | `str` | `"chat"` | Tool name; the pipe is `/tmp/tool-{name}` |
| `model` | `str` | `"Qwen/Qwen3.5-0.8B"` | Model name or Hugging Face path |
| `backend` | `Backend` | `MLX_LM` on macOS, `VLLM` on Linux | Inference backend |
| `description` | `str` | `"🤖 LLM chat server over a named pipe."` | Returned by `get_description` |
| `help_text` | `str \| None` | `None` | Overrides `HELP.md` for `get_help` |
| `backend_kwargs` | `dict` | `{"max_tokens": 4096}` | Forwarded to the backend's generation call (e.g. `max_new_tokens`, `do_sample` for Transformers) |
| `template_kwargs` | `dict` | `{}` | Passed to the tokenizer's chat template, e.g. `{"enable_thinking": False}` to stop a reasoning model streaming its scratchpad |
| `verbose` | `bool` | `True` | Log inference events to stdout |

---

### `Backend`

```python
class Backend(Enum):
    TRANSFORMERS = "transformers"
    VLLM = "vllm"
    VLLM_MLX = "vllm_mlx"
    MLX_LM = "mlx_lm"
```

Backend imports are deferred so unused backends don't need to be installed.

---

### `ChatState`

```python
class ChatState(Enum):
    LOADING = "loading"
    IDLE = "idle"
    INFERRING = "inferring"
    ERROR = "error"
```

## Backend Behaviour

### `TRANSFORMERS`

Uses `transformers.TextIteratorStreamer` in a separate thread — token events arrive incrementally without blocking the listener loop. Needs PyTorch, which the `llm` extra does not install: `pip install "named-pipes[transformers]"`.

### `VLLM` / `VLLM_MLX`

Calls the vLLM engine and forwards `SamplingParams`. vLLM's synchronous API has no token-level streaming, so `chat` returns the full response as a single `token` event followed by the `done: true` sentinel.

### `MLX_LM`

Uses `mlx_lm.generate` with streaming on Apple Silicon.

## Launching

### From Python

```python
from named_pipes.chat import Backend, ChatConfig, ChatServer

config = ChatConfig(
    model="Qwen/Qwen3.5-0.8B",
    backend=Backend.TRANSFORMERS,
    backend_kwargs={"max_new_tokens": 256, "do_sample": False},
)
with ChatServer(config) as server:
    server.listen().wait()  # blocks until `stop`
```

### From the CLI

```bash
cpipe --serve chat
```

### Via `launch.py`

`named_pipes.chat.launch` is the subprocess entry point used by the TUI. It reads a JSON-serialised `ChatConfig` from `argv[1]`.

## Wire Example

```
→ {"pid": 1234, "cmd": "chat", "messages": [{"role": "user", "content": "Hello!"}]}
← {"event": "token", "text": "Hello", "done": false}
← {"event": "token", "text": "!  How can I help?", "done": false}
← {"event": "token", "text": "", "done": true}
```

The `messages` array follows the OpenAI chat format (`role` + `content` pairs).
