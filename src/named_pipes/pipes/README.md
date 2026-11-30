# named_pipes.pipes

Low-level named-pipe (FIFO) transport layer. Provides text and binary abstractions that handle pipe creation, non-blocking I/O, background listener threads, and the per-PID subscription model used by the higher-level tool protocol.

## Classes

### `Role`

```python
class Role(Enum):
    SERVER = "server"
    CLIENT = "client"
```

Distinguishes the two ends of a pipe pair. Servers own the upstream FIFO; clients own their per-PID downstream FIFO.

| Role | Reads from | Writes to | Creates / deletes |
|---|---|---|---|
| `SERVER` | `<pipe_name>` | `<pipe_name>-<pid>` for each subscriber | `<pipe_name>` |
| `CLIENT` | `<pipe_name>-<pid>` | `<pipe_name>` | `<pipe_name>-<pid>` |

---

### `TextNamedPipe`

```python
TextNamedPipe(pipe_name: str = "/tmp/pipe", role: Role = Role.SERVER, pid: int | None = None)
```

Abstract base class for newline-delimited JSON messages. Subclasses implement:

```python
def msg_handler_fn(self, msg: dict, pid: int | None): ...
```

On a server, `pid` is the sender's `pid` field; on a client it is usually `None`.

**Key methods**

| Method | Description |
|---|---|
| `send_message(data, pid=None)` | Server: write the JSON string to subscriber `pid`, or all subscribers if `None`. Client: write upstream (`pid` ignored) |
| `broadcast_message(data)` | Server-side alias for `send_message(data, None)` |
| `subscribe(pid)` / `unsubscribe(pid)` | Server only: open / close the downstream pipe `<pipe_name>-<pid>` |
| `recv_message()` | Read one complete message without blocking, or `None` |
| `listen()` | Start the background listener thread; returns a `threading.Event` set when it exits |
| `stop()` | Wake the listener (via an internal self-pipe) so it exits |

**Context manager** — `__exit__` stops the listener, closes all pipes and removes the FIFOs this end owns.

---

### `DataNamedPipe`

```python
DataNamedPipe(pipe_name: str = "/tmp/pipe_data", role: Role = Role.SERVER, pid: int | None = None)
```

Abstract base class for binary frames, with the same subscriber model. Subclasses implement `data_handler_fn(data: bytes, pid: int | None)`.

**Wire format** (big-endian)

| Direction | Header | Payload |
|---|---|---|
| upstream (client → server) | `[4-byte PID][4-byte length]` | raw bytes |
| downstream (server → client) | `[4-byte length]` | raw bytes |

**Key methods**

| Method | Description |
|---|---|
| `send_data(data, pid=None)` | Server: to one subscriber or all. Client: upstream, PID prepended automatically |
| `broadcast_data(data)` | Server: to every subscriber |
| `recv_data()` | Read one frame → `(pid, bytes)` |
| `listen_data()` / `stop_data()` | Start / stop the data listener thread |

Method names are suffixed `_data` so a class can inherit from both `TextNamedPipe` and `DataNamedPipe`.

## Implementation Notes

- Both classes use `select.select()` on the pipe plus an internal stop pipe, so the listener thread never hard-blocks and can be shut down cleanly.
- All FIFOs are opened with `O_RDWR` (read-write), which prevents `open()` from blocking waiting for the other end and means the read end never receives a spurious EOF when a writer closes.
- `TextNamedPipe` reassembles messages larger than one atomic pipe write, so a torn line never reaches `json.loads`; a malformed line is logged and dropped without killing the listener.
- After each wake-up the text listener drains complete lines already held in Python's read buffer, so they are not stranded until the next kernel-side write.
