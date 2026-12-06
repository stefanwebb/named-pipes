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
| `recv_data()` | Read one whole frame → `(pid, bytes)`, however many reads the pipe takes |
| `listen_data()` / `stop_data()` | Start / stop the data listener thread |

Method names are suffixed `_data` so a class can inherit from both `TextNamedPipe` and `DataNamedPipe`.

---

### `SharedAudioRing`

```python
from named_pipes.pipes.ring import SharedAudioRing, StreamClock, ring_path

SharedAudioRing.create(path, sample_rate, *, seconds=10.0, capacity=None, channels=1)   # writer
SharedAudioRing.open(path)                                                              # reader
```

A single-writer, multi-reader audio ring in a memory-mapped file — the one
transport here that is not a FIFO. Use it when several processes need the same
audio and the writer must never wait (an audio callback): a pipe is
consume-once, and a slow reader holds its writer up. The TTS server publishes its
playback to one (`/tmp/tool-NAME.playback.ring`) for the STT server's echo
canceller.

| Method | Description |
|---|---|
| `write(frames, play_time=None) -> int` | Writer: append float32 frames; never blocks. `play_time` is the Unix time the first frame is heard |
| `read(start, n) -> (frames, lo, hi)` | Reader: copy frames `[start, start + n)`; `[lo, hi)` holds real audio, the rest is zero |
| `read_latest(n)` | Reader: the newest `n` frames |
| `snapshot()` | Consistent `write_pos`, time anchor and `closed` flag (`None` if the writer died mid-update) |
| `replaced()` / `writer_alive()` | The path now names another ring / the writing process still exists |
| `close(unlink=None)` | Detach; a writer also marks the ring closed and deletes the file |

`ring_path(tool, stream="playback")` gives the conventional path. `StreamClock`
converts a PortAudio stream time to Unix time, ignoring callbacks that ran late.
The module is imported explicitly (not from `named_pipes`) because it needs
NumPy. The file format, for readers in other languages, is in the module
docstring and in `docs/concepts/shared-memory.mdx`.

## Implementation Notes

- Both classes use `select.select()` on the pipe plus an internal stop pipe, so the listener thread never hard-blocks and can be shut down cleanly.
- All FIFOs are opened with `O_RDWR` (read-write), which prevents `open()` from blocking waiting for the other end and means the read end never receives a spurious EOF when a writer closes.
- `TextNamedPipe` reassembles messages larger than one atomic pipe write, so a torn line never reaches `json.loads`; a malformed line is logged and dropped without killing the listener.
- After each wake-up the text listener drains complete lines already held in Python's read buffer, so they are not stranded until the next kernel-side write.
- `SharedAudioRing` uses a sequence lock: the writer makes `seq` odd, copies samples, stores `write_pos`, and makes `seq` even. Readers retry while it is odd or has changed, and discard frames the writer lapped during their copy. The writer takes no lock and makes no system call. The file is created under a temporary name and renamed into place.
