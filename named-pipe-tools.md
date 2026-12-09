# Named Pipe Tools — Protocol Specification

A system for interprocess communication between a locally running **tool server** (`ToolServer`) and one or more **clients** (`ToolClient`) via named pipes.

## Why Named Pipes?

- **Statefulness**: The tool runs as a persistent process with in-memory state, unlike a CLI that must reload state from disk or an API on every invocation.
- **Low latency**: Named pipes are the fastest IPC mechanism after shared memory — critical for real-time applications like voice agents.

**Example tools**: LLM inference server, STT/TTS streaming server, in-memory key-value store, vector database, browser automation server.

---

## Pipe Layout

Each tool exposes two named pipes:

| Pipe | Path | Writer(s) | Reader |
|------|------|-----------|--------|
| **Upstream** | `/tmp/tool-{name}` | One or more clients | The tool (single reader) |
| **Downstream** (per client) | `/tmp/tool-{name}-{pid}` | The tool | A single client |

> **Naming constraint**: A tool's name is letters, digits, `_`, `.` and `-`, and must not end with `-{integer}`, as that suffix is reserved for downstream pipe identification. `ToolServer` rejects any other name.

**Where the pipes live.** `/tmp` unless the `NAMED_PIPES_DIR` environment variable names another directory; servers and clients must agree on it. `/tmp` is shared with every user of the machine, so:

- pipes are created with mode `0600` (this user only): they carry prompts and transcripts;
- before a pipe is opened it is checked to be a named pipe that belongs to this user, not a regular file or a symlink someone else put at that name;
- on a machine you share, point `NAMED_PIPES_DIR` at a directory only you can write to (for example `$XDG_RUNTIME_DIR/named-pipes`).

**One server per name.** A running tool holds a lock on `/tmp/tool-{name}.lock` (`flock`). A second server with the same name refuses to start; the kernel releases the lock when the process ends, however it ends.

### Lifecycle

| Resource | Created by | Deleted by |
|----------|-----------|------------|
| Upstream pipe | Tool | Tool (on stop) |
| Downstream pipe (`-{pid}`) | Client | Client (on disconnect) |

### Subscription Flow

1. Client creates its downstream pipe at `/tmp/tool-{name}-{pid}`.
2. Client sends a `subscribe` message to the upstream pipe.
3. Tool opens the downstream pipe and responds with a `subscribed` event sent **only to the subscribing client**. The tool never creates this pipe: a `subscribe` whose pipe does not exist, or whose `pid` is not a positive integer, is ignored.
4. Subsequent responses are routed to the **sender's** downstream pipe only, not broadcast to all subscribers.

---

## Message Protocol

All messages are **JSON objects**, one per write.

### Message Shapes

**Client → Server (commands)**
```json
{ "pid": 1234, "cmd": "<command name>", "<key>": "<value>", "...": "..." }
```
The `pid` field identifies the calling client. Additional key-value pairs are command-specific.

**Server → Client (events)**
```json
{ "event": "<event name>", "<key>": "<value>", "...": "..." }
```
Additional key-value pairs are event-specific.

### Routing Rule

For every command received **except `unsubscribe`**, the tool must send a response event to the **sender's** downstream pipe only (identified by the `pid` field). The sole exception is `state_changed`: the tool broadcasts that event to **all** subscribed clients whenever the tool's state changes.

A command that carries no usable `pid` has no sender: it is carried out, but its answer is dropped rather than broadcast.

### Request IDs

Any command may carry a `req_id` (a string or a number, chosen by the client). The tool echoes it, unchanged, in the events that answer that command, including an `error`. Broadcasts never carry one. This is how a client tells the answer to its request from the transcripts, state changes and other clients' traffic that arrive in between:

```json
// Command
{ "pid": 1234, "cmd": "get_state", "req_id": "1234-7" }
// Event (to sender only)
{ "event": "state", "state": "idle", "req_id": "1234-7" }
```

### Required Commands

Every tool must handle these commands.

#### `subscribe`
```json
// Command
{ "pid": 1234, "cmd": "subscribe" }

// Event (to subscribing client only)
{ "event": "subscribed" }
```
Opens the client's downstream pipe.

#### `unsubscribe`
```json
// Command
{ "pid": 1234, "cmd": "unsubscribe" }

// No event (downstream pipe is now closed)
```
Closes the client's downstream pipe. An `unsubscribe` from a client that is not subscribed is ignored.

A tool must not wait for ever on a client that has stopped reading its downstream pipe (killed, hung or suspended): the pipe fills, and a blocking write would stop the tool for every other client. The Python server writes without blocking and drops a subscriber whose pipe has stayed full for 2 seconds (`SEND_TIMEOUT_S`). A client that was dropped receives nothing more until it sends `subscribe` again.

#### `ping`
```json
// Command
{ "pid": 1234, "cmd": "ping" }

// Event (to sender only)
{ "event": "pong" }
```
Health check. Confirms the tool is alive and processing messages.

#### `get_state`
```json
// Command
{ "pid": 1234, "cmd": "get_state" }

// Event (to sender only)
{ "event": "state", "state": "<value>" }
```
Returns the tool's current state (e.g. `"running"`). Subclasses may define additional states beyond the base set.

#### `get_description`
```json
// Command
{ "pid": 1234, "cmd": "get_description" }

// Event (to sender only)
{ "event": "description", "description": "Natural language description of when to use this tool" }
```

#### `get_help`
```json
// Command
{ "pid": 1234, "cmd": "get_help" }

// Event (to sender only)
{ "event": "help", "help": "<full help text, usually the tool's HELP.md>" }
```

#### `get_config`
```json
// Command
{ "pid": 1234, "cmd": "get_config" }

// Event (to sender only)
{ "event": "config", "<key>": "<value>", "...": "..." }
```
Returns the tool's current configuration as key-value pairs.

#### `list_interfaces`
```json
// Command
{ "pid": 1234, "cmd": "list_interfaces" }

// Event (to sender only)
{ "event": "interfaces", "interfaces": ["base", "chat"] }
```
Returns the names of the interfaces (machine-readable command/event schemas) the tool implements.

#### `get_interface`
```json
// Command
{ "pid": 1234, "cmd": "get_interface", "name": "chat" }

// Event (to sender only)
{ "event": "interface", "interface": { "name": "chat", "description": "...", "commands": [...], "events": [...] } }
```
Returns one interface definition. Unknown names, or interfaces the tool does not implement, produce an `error` event.

#### `stop`
```json
// Command
{ "pid": 1234, "cmd": "stop" }

// No direct response — tool changes state, which broadcasts state_changed to all subscribers
```
The tool transitions to the `stopping` state, which triggers a `state_changed` broadcast to all subscribed clients, then shuts down.

### Error (unknown or invalid command)

If the tool receives a command it does not recognise, it sends an error event to the requesting client:

```json
// Event (to sender only)
{ "event": "error", "message": "unknown command '<cmd>'" }
```

A command whose handler fails is answered the same way, with the command's name, and the tool carries on:

```json
// Event (to sender only)
{ "event": "error", "cmd": "<cmd>", "message": "<ErrorType>: <what went wrong>" }
```

A line that is not a JSON object is discarded. Nothing a client sends may stop the tool.

---

## Tool State

Every tool tracks a current state and broadcasts a `state_changed` event to all subscribers whenever it changes.

### `state_changed` event

```json
{ "event": "state_changed", "state": "<value>" }
```

Broadcast to **all** subscribers whenever the tool's state changes. Clients can use this to track the tool's lifecycle without polling `get_state`.

### Base states

All tools expose at minimum:

| State | When |
|-------|------|
| `running` | Tool is initialised and ready to handle commands |
| `stopping` | Tool has received `stop` and is shutting down |

### Extended states

Subclasses may define additional states. These are returned by `get_state` and included in `state_changed` broadcasts.

| Tool | Additional states | Meaning |
|------|-------------------|---------|
| **chat** | `loading` | Model is being loaded |
| | `idle` | Model loaded; no inference in progress |
| | `inferring` | Generating tokens |
| | `error` | Unrecoverable error during load or inference |
| **stt** | `loading` | Pipeline components are being loaded |
| | `ready` | Pipeline loaded; microphone not started |
| | `listening` | Microphone open; waiting for speech |
| | `transcribing` | Speech detected; decoding tokens |
| | `paused` | Microphone stopped by `pause` |
| | `error` | Unrecoverable error |
| **tts** | `loading` | TTS model is being loaded |
| | `idle` | Model loaded; sentence queue empty |
| | `synthesizing` | Generating audio for a sentence |
| | `error` | Unrecoverable error during load |
| **ardy** | `loading` | Motion model is being loaded |
| | `idle` | Model loaded; no request in progress |
| | `evaluating` | Running a forward pass |
| | `error` | Unrecoverable error |

---

## Custom Commands and Events

Tools may define additional commands and events. The only constraints are:

- All commands must match the shape `{ "pid": <int>, "cmd": "<name>", ... }`.
- All events must match the shape `{ "event": "<name>", ... }`.
- Responses must be sent only to the requesting client (via its `pid`), except for broadcast events like `state_changed`.

---

## Binary Data Protocol

When binary data is sent upstream (client → tool), the frame format is:

```
[4-byte PID big-endian][4-byte length big-endian][payload]
```

When the tool sends binary data downstream to a specific client, the frame format is:

```
[4-byte length big-endian][payload]
```

The downstream direction needs no PID because each client has its own dedicated downstream pipe.

---

## Shared-Memory Audio Rings

Audio that several processes read at once does not travel on a pipe: a pipe is consume-once, and a slow reader holds the writer up. A tool that implements the optional `playback` interface writes the audio it plays to a memory-mapped ring file and reports where it is:

```json
{ "pid": 1234, "cmd": "get_playback_ring" }
{ "event": "playback_ring", "path": "/tmp/tool-tts.playback.ring", "sample_rate": 24000, "channels": 1, "capacity": 240000, "format": "f32le" }
```

`path` is `null` when the tool is not publishing. By convention the file is `/tmp/tool-<name>.<stream>.ring`; it is a regular file, so pipe discovery ignores it.

The file is `128 + capacity × channels × 4` bytes, all integers little-endian:

| Offset | Type | Field |
|---|---|---|
| 0 | 8 bytes | magic `NPRING01` |
| 8 | u32 | version (`1`) |
| 12 | u32 | header size (`128`), the offset of the first sample |
| 16 | u32 | sample rate, Hz |
| 20 | u32 | channels |
| 24 | u32 | sample format (`1` = float32) |
| 32 | u64 | capacity, in frames |
| 40 | u64 | epoch: random, non-zero, differs between a ring and its replacement |
| 48 | u64 | writer PID |
| 64 | u32 | `seq`: odd while the writer is updating |
| 68 | u32 | flags; bit 0 = closed by the writer |
| 72 | u64 | `write_pos`: frames written since creation (never wraps) |
| 80 | i64 | anchor frame |
| 88 | i64 | anchor time: Unix nanoseconds at which the anchor frame is heard (`0` = unknown) |
| 128 | f32 | samples; frame `f`, channel `c` at index `(f mod capacity) × channels + c` |

To read: (1) read `seq`, retrying while it is odd; read `write_pos`; read `seq` again and retry if it changed. (2) Frames `[write_pos − capacity, write_pos)` exist: copy what you need. (3) Repeat step 1; frames below the new `write_pos − capacity` were overwritten during the copy and must be discarded. The writer never blocks and is not told about readers.

A tool replaces the file when it restarts (create under a temporary name, then rename) and deletes it when it stops, after setting the closed flag. Readers that hold a mapping should re-open the path when the file's inode changes.

---

## Future Work

- **Browser integration**: Determine whether and how a browser could interact with a named pipe tool.
