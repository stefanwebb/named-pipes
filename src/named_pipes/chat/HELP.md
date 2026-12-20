# chat — LLM chat inference over a named pipe

Serves streaming and blocking LLM chat inference. The model and backend are configurable; by default the server uses mlx-lm on macOS and vLLM on Linux. `get_config` reports the loaded model.

Pipe: `/tmp/tool-chat`

## Built-in commands

| Command | Request | Response event |
|---|---|---|
| `subscribe` | `{"pid": <int>, "cmd": "subscribe"}` | `{"event": "subscribed"}` |
| `unsubscribe` | `{"pid": <int>, "cmd": "unsubscribe"}` | *(none)* |
| `ping` | `{"pid": <int>, "cmd": "ping"}` | `{"event": "pong"}` |
| `get_state` | `{"pid": <int>, "cmd": "get_state"}` | `{"event": "state", "state": "<value>"}` — `loading`, `idle`, `inferring` or `error` |
| `list_interfaces` | `{"pid": <int>, "cmd": "list_interfaces"}` | `{"event": "interfaces", "interfaces": ["base", "models", "chat"]}` |
| `get_interface` | `{"pid": <int>, "cmd": "get_interface", "name": "chat"}` | `{"event": "interface", "interface": {...}}` |
| `get_description` | `{"pid": <int>, "cmd": "get_description"}` | `{"event": "description", "description": "<one-line description>"}` |
| `get_help` | `{"pid": <int>, "cmd": "get_help"}` | `{"event": "help", "help": "<this text>"}` |
| `get_config` | `{"pid": <int>, "cmd": "get_config"}` | `{"event": "config", ...}` |
| `stop` | `{"pid": <int>, "cmd": "stop"}` | `{"event": "state_changed", "state": "stopping"}` broadcast to all subscribers, then server exits |

## Chat commands

### `chat` — streaming inference

```json
{"pid": 12345, "cmd": "chat", "messages": [{"role": "user", "content": "Hello"}]}
```

The server replies with one or more token events followed by a done sentinel:

```json
{"event": "token", "text": "<token chunk>", "done": false}
{"event": "token", "text": "", "done": true}
```

### `chat_blocking` — non-streaming inference

```json
{"pid": 12345, "cmd": "chat_blocking", "messages": [{"role": "user", "content": "Hello"}]}
```

Replies with a single event when generation is complete:

```json
{"event": "reply", "text": "<full reply text>"}
```

## Message format

All messages are newline-delimited JSON sent over the named pipe. Each client must subscribe before sending chat commands. The `messages` array follows the OpenAI chat format: each entry is `{"role": "user"|"assistant"|"system", "content": "..."}`.

## The model registry

The chat server is the one server that is not restricted to the model registry (`cpipe --models chat`): any model loads. A listed model is downloaded at the revision the registry pins; one that is not listed is logged as unvetted.

| Command | Request | Response event |
|---|---|---|
| `list_models` | `{"pid": <int>, "cmd": "list_models"}` | `{"event": "models", "models": [{"slot", "alias", "model", "source", "revision", "license", "status", ...}], "current": "qwen3.5-0.8b"}` |

`current` is `null` for a model the registry does not list. `get_config` reports `registry`: `{"model": {"alias", "status", "revision"}}`, with `"status": "unlisted"` for such a model.
