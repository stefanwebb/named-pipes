# named_pipes.tools

Named Pipe Tools protocol layer. Implements the command/event handshake on top of `TextNamedPipe`, providing `ToolServer` and `ToolClient` as the primary building blocks for any named-pipe service.

## Protocol Summary

```
Client → Server  {"pid": <int>, "cmd": "<name>", ...args}
Server → Client  {"event": "<name>", ...fields}
```

A client creates its downstream FIFO (`/tmp/tool-{name}-{pid}`), sends `subscribe`, then sends arbitrary commands. The server routes replies to the sender's downstream FIFO using the `pid` field; `state_changed` is broadcast to every subscriber.

See [`named-pipe-tools.md`](../../../named-pipe-tools.md) for the full specification.

## Classes

### `ToolServer`

```python
ToolServer(name: str, *, description: str, help_text: str | None = None)
```

Listens on `/tmp/tool-{name}`, dispatches incoming commands to handlers, and sends events to one subscriber or all of them. If `help_text` is `None`, the server serves the `HELP.md` next to the concrete subclass's module (falling back to `description`). On construction it removes orphaned `tool-*` FIFOs left behind by crashed processes.

**Built-in commands** (handled automatically)

| Command | Response event |
|---|---|
| `subscribe` | `subscribed` — opens the client's downstream FIFO |
| `unsubscribe` | *(none)* — closes it |
| `ping` | `pong` |
| `get_state` | `state` with `state` |
| `get_description` | `description` with `description` |
| `get_help` | `help` with `help` |
| `get_config` | `config` with the fields returned by `_get_config()` |
| `list_interfaces` | `interfaces` with `interfaces` |
| `get_interface` | `interface` with `interface` (arg: `name`) |
| `stop` | `state_changed` → `stopping` broadcast, then the listener exits |

Unknown commands get `{"event": "error", "message": "unknown command '<cmd>'"}`.

**Custom command handlers**

Handlers take `(msg: dict, pid: int | None)`. Command names are matched case-insensitively.

```python
from named_pipes import ToolServer

server = ToolServer("myservice", description="Greets people by name.")


@server.handler("greet")
def handle_greet(msg, pid):
    server.reply(pid, "greeting", message=f"Hello, {msg.get('name', 'world')}!")
```

A handler that raises does not stop the server: the caller is answered with an `error` event and the listener carries on. `reply(pid, event, ...)` answers the sender (and sends nothing when there is none); `broadcast(event, ...)` tells every subscriber. A command's `req_id` is echoed in its replies.

**Key methods**

| Method | Description |
|---|---|
| `handler(cmd)` | Decorator to register a custom command handler |
| `send_event(event, pid=None, **fields)` | Send `{"event": event, **fields}` to one client (`pid`) or broadcast (`pid=None`) |
| `set_state(state)` | Store the state and broadcast `state_changed` |
| `listen()` | Start the background listener thread; returns a `threading.Event` set when it exits |
| `stop()` | Unblock the listener loop |

**Hooks for subclasses**

| Hook | Default | Used by |
|---|---|---|
| `_get_config() -> dict` | `{}` | `get_config` |
| `_list_interfaces() -> list[str]` | `["base"]` | `list_interfaces`, `get_interface` (names must exist in `registry.INTERFACES`) |

Handlers run on the listener thread; hand long work to another thread so the server stays responsive.

---

### `ToolClient`

```python
ToolClient(name: str)
```

Creates the per-PID downstream FIFO, opens the server's upstream FIFO, and delivers events to registered handlers. Raises `ServerNotFoundError` if the server pipe does not exist. `on_any(fn)` registers a handler for every event; `request(cmd, timeout=5.0, **fields)` sends a command and returns the event that answers it (matched by `req_id`), or `None`.

```python
import threading

from named_pipes import ToolClient

got = threading.Event()

with ToolClient("myservice") as client:  # listen() + subscribe() on enter

    @client.on("greeting")
    def _(msg):
        print(msg["message"])
        got.set()

    client.send_command("greet", name="Alice")
    got.wait(timeout=5)
# unsubscribe() + close on exit
```

**Key methods**

| Method | Description |
|---|---|
| `on(event)` | Decorator registering a handler `fn(msg)` for a named event (one per event) |
| `send_command(cmd, **kwargs)` | Send `{"pid": ..., "cmd": cmd, **kwargs}` |
| `subscribe(timeout=None)` | Send `subscribe` and block until `subscribed` (listener must be running). With a timeout, returns `False` if the server does not confirm in time: a pipe left by a crashed server exists but never answers |
| `unsubscribe()` | Send `unsubscribe` (no response) |
| `listen()` | Start the background listener thread |

---

### `JobQueue` (`jobs.py`)

The job queue any job server shares (the `jobs` interface): `add` and `submit` a `Job` to run on the server's `ModelWorker`, `send`/`progress`/`done`/`fail` its events, and `register()` the `cancel`, `list_jobs` and `get_job` handlers. Jobs outlive their client, any client may cancel any job, the last 100 finished jobs are remembered, and the files of a failed or cancelled job are removed.

`JobQueue(server, worker, max_active_per_pid=n)` caps how many queued and running jobs one client pid may have; the default, `None`, is no limit, and a value below 1 raises `ValueError`. Over the cap, `add` returns the message `this client already has n queued or running jobs (the limit is n); wait for one to finish or cancel one` instead of a position, before its `check` runs, and the server answers it with `error` like any other refusal. Done, failed and cancelled jobs do not count, so a finished or cancelled job frees a slot. The pid is whatever the client puts in its messages, so the cap stops a careless client, not a hostile one.

---

### `ToolState`

```python
class ToolState(Enum):
    RUNNING = "running"
    STOPPING = "stopping"
```

Servers with richer lifecycles define their own enums that include these two values (e.g. `ChatState` adds `loading`, `idle`, `inferring`, `error`).

## Usage Pattern

```python
# Server process
from named_pipes import ToolServer

with ToolServer("demo", description="Echo server.") as server:

    @server.handler("echo")
    def _(msg, pid):
        server.send_event("echo", pid, message=msg.get("message", ""))

    server.listen().wait()  # blocks until `stop`
```

```python
# Client process
import threading

from named_pipes import ToolClient

got = threading.Event()

with ToolClient("demo") as client:

    @client.on("echo")
    def _(msg):
        print(msg["message"])
        got.set()

    client.send_command("echo", message="hello")
    got.wait(timeout=5)
```
