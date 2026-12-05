# named_pipes.app

User-facing interfaces for managing and interacting with named-pipe tool servers. Provides a CLI (`cpipe`) and an interactive TUI dashboard.

## CLI — `cpipe`

`cpipe` is a `curl`-like tool for sending commands to named-pipe servers and reading their responses.

### Usage

```bash
cpipe                                  # no PIPE/CMD: open the TUI dashboard
cpipe [server] [command] [data] [options]
cpipe --serve {chat,tts,stt} [server options]
cpipe --tts-models
cpipe --stt-components
cpipe --list [root]
cpipe --pid [root]
cpipe --clear [root]
cpipe --version
```

### Management flags

| Flag | Description |
|---|---|
| `--serve {chat,tts,stt}` | Launch a server with default config and block |
| `--tts-model`, `--tts-voice`, `--isolate`, `--no-speakers` | With `--serve tts`: model, voice, child-process isolation, no local playback |
| `--chat-json` | With `--serve chat`: extra `ChatConfig` fields as a JSON object |
| `--asr`, `--vad`, `--turn`, `--denoiser`, `--isolator`, `--align`, `--aligner`, `--stt-json` | With `--serve stt`: voice-pipeline components and extra `STTConfig` fields |
| `--tts-models` | List the TTS model catalogue and exit |
| `--stt-components` | List STT pipeline components and exit |
| `--list [root]` | List all tool pipes under `root` (fast probe) |
| `--pid [root]` | List pipes with owning PIDs (full `psutil` scan) |
| `--clear [root]` | Delete orphaned pipe files |

### Sending commands

```bash
# One-shot command (waits for the command's reply event, then exits; broadcasts
# such as state_changed that arrive first are ignored)
cpipe chat ping

# Pass JSON arguments
cpipe chat chat -j '{"messages": [{"role": "user", "content": "Hello"}]}'

# Pass a value as the "data" field (parsed as JSON if possible, else a string)
cpipe tts text -d "Hello, world."

# Fire-and-forget (send without waiting for the reply)
cpipe tts cancel --no-wait

# Custom timeout (default 5 s)
cpipe chat chat -j '{"messages": [...]}' --timeout 30
```

Other options: `--no-subscribe` (skip the handshake), `--tool` / `--basic` (force a protocol), `-v` (log sent messages to stderr).

### Protocol detection

`cpipe` decides the protocol from the pipe name: a bare name (`chat` → `/tmp/tool-chat`) or a path whose last component starts with `tool-` uses the Named Pipe Tools protocol (`subscribe` / `subscribed`); any other path uses the basic `SUBSCRIBE` / `SUBSCRIBED` handshake. Streaming events (`done: false` … `done: true`) are printed incrementally.

### `_CpipeClient`

Internal single-shot `TextNamedPipe` client. Sends one command, collects responses until a done-flag or timeout, and exits. Not part of the public API.

---

## TUI — `tui.py`

Interactive dashboard built with [Textual](https://textual.textualize.io/). Launch with:

```bash
cpipe
```

(i.e. `cpipe` with no `PIPE` and `CMD`).

### Layout

```
┌─────────────────────────────────┐
│  Tabs: Tools │ Launch │ Info    │
├─────────────────────────────────┤
│  [Tools tab]                    │
│  ┌──────────┐  ┌─────────────┐  │
│  │ Tools    │  │ Output log  │  │
│  │ table    │  │             │  │
│  └──────────┘  └─────────────┘  │
└─────────────────────────────────┘
```

**Tools tab** — live table of discovered tool servers with state, description, and ping latency. Selecting a row opens a detail panel showing events in real time.

**Launch tab** — config builder for starting new chat, TTS, or STT servers as subprocesses.

**Info tab** — system hardware and installed library versions (from `named_pipes.system`).

### `_ManagedClient`

Persistent `ToolClient` that maintains a long-lived connection to a single server. Features:

- Caches description and interface definitions after first fetch
- Polls state and sends periodic pings
- Routes interface-discovery events to the TUI reactively

### `_ToolsTable`

Textual `DataTable` widget listing all discovered servers. Auto-refreshes on pipe discovery events.

### `widgets.py`

| Widget | Description |
|---|---|
| `AutoTextArea` | Self-sizing textarea that resizes to fit its content; pressing Escape blurs focus |
