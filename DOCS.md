# Documentation

Full architecture, API reference, protocol details, and design rationale for the named-pipes library.

## Table of contents

- [What are named pipes?](#what-are-named-pipes)
- [Why one process per model?](#why-one-process-per-model)
- [Why named pipes?](#why-named-pipes)
- [Why not CLI or MCP?](#why-not-cli-or-mcp)
- [Architecture](#architecture)
- [API reference](#api-reference)
  - [TextNamedPipe and DataNamedPipe](#textnamedpipe-and-datanamedpipe)
  - [ToolServer](#toolserver)
  - [ToolClient](#toolclient)
  - [ChatServer](#chatserver)
  - [TTSServer](#ttsserver)
  - [STTServer](#sttserver)
- [cpipe CLI reference](#cpipe-cli-reference)
- [Installation details](#installation-details)

---

## What are named pipes?

A named pipe (FIFO) is a special file in the filesystem that acts as a one-way channel between two processes: one process writes to it, the other reads from it. Unlike anonymous pipes (`|` in a shell), named pipes have a path on disk, so unrelated processes can open them by name without a parent–child relationship. On Linux and macOS they are created with `mkfifo` and live under `/tmp` (or anywhere else on the filesystem). Data flows through kernel memory — no disk I/O — making them fast and simple for same-machine IPC.

## Why one process per model?

This library hosts local AI models and model pipelines as independent server processes on one machine. Each model loads once into its own process and stays resident.

- **Fault isolation**: Native model runtimes crash, hang and run out of memory. In a separate process, that leaves the orchestrator and the other models running, and you restart only the server that failed.
- **Apple Silicon**: Metal does not require separate processes, but in practice they are the reliable way to run several Metal-backed models at once. Evaluating two MLX models from different threads of one process can deadlock the Metal command queue, and macOS does not support forking workers (fork without exec) from a process that has already initialised Metal. Independently launched servers avoid both problems.
- **Real parallelism**: Servers do not share a Python GIL, so speech recognition is not held up while the LLM is generating.
- **Separate dependencies**: Each server can run in its own Python environment, so models with conflicting package requirements can work side by side.
- **Independent lifecycles**: Swap or restart one model without reloading the others, and restart the orchestrator without reloading any of them. Stopping a server returns all of its memory to the system.

The bundled servers follow the same rule internally: the STT server runs its forced aligner in a spawned child, and `TTSConfig(isolate=True)` does the same for a TTS backend.

Isolation does not include failure detection. All FIFOs are opened `O_RDWR`, so a client sees no EOF when a server exits. Use the `ping` command or `cpipe --pid` to check that a server is alive. The processes still share the machine's GPU and memory, so isolation adds no capacity.

## Why named pipes?

- **Statefulness**: Each server runs as a persistent process with in-memory state, unlike a CLI that must reload state from disk or an API on every invocation.
- **Low latency**: Named pipes are the fastest IPC mechanism after shared memory — critical for real-time applications like voice agents.

## Why not CLI or MCP?

**CLI tools** spawn a new process on every invocation. They pay startup cost each time, must reload any state they need from disk, and exit when the call completes. For lightweight commands that is fine, but for capabilities like LLM inference, vector search, or browser automation — where the expensive part is loading model weights, building an index, or launching a browser — that per-call overhead is prohibitive. A named-pipe server starts once, holds everything in memory, and stays resident between calls. The orchestrator sends a message and gets a response; no process is spawned, no state is reloaded.

**MCP** is built around a different assumption: the model lives elsewhere (in the cloud, behind an API), and tools run as local or remote servers that the framework discovers and manages. That architecture introduces JSON-RPC framing, a process-spawning and discovery protocol, and a framework intermediary sitting between the model and the tool. For a self-hosted agent running entirely on one machine, all of that is overhead with no benefit. Named pipes skip the protocol layer entirely — the orchestrator opens a file path, writes a message, and reads the reply. The execution loop stays in the orchestrator's hands, with no framework in the middle and no network stack involved.

## Architecture

The library builds a hierarchy of abstractions over named pipes, from low-level I/O up to application-level protocols:

```
                 TextNamedPipe (ABC)          DataNamedPipe (ABC)
                  ↓               ↓            (binary frames, optional)
             ToolServer       ToolClient
   ↓          ↓          ↓          ↓              ↓
ChatServer TTSServer STTServer ArdyServer      ArdyClient
```

### Pipe layout

Each tool exposes one shared upstream pipe and one downstream pipe per subscribed client. A `ToolServer` named `chat` uses:

| Pipe path | Direction | Format |
|---|---|---|
| `/tmp/tool-chat` | client → server | Newline-delimited JSON `{"pid": ..., "cmd": "...", ...}` |
| `/tmp/tool-chat-<pid>` | server → client | Newline-delimited JSON `{"event": "...", ...}` (one pipe per subscribed client) |

The server creates the upstream pipe; each client creates its own downstream pipe before subscribing. `DataNamedPipe` uses the same layout for binary data, framed as `[4-byte PID][4-byte length][payload]` upstream and `[4-byte length][payload]` downstream (big-endian).

All FIFOs are opened `O_RDWR`, by both servers and clients, so `open()` never blocks and the read end never sees EOF when the remote writer closes.

---

## API reference

### TextNamedPipe and DataNamedPipe

These are the two abstract base classes. All higher-level protocols are built on top of one or both of them.

**`TextNamedPipe`** manages a pair of named pipes for JSON message exchange:
- Upstream pipe (`/tmp/<name>`) — shared; all clients write here
- Downstream pipe (`/tmp/<name>-<pid>`) — one per subscribed client; the server writes here

Each client creates its downstream pipe and subscribes with its PID; the server opens that pipe and keeps it keyed by PID. This allows one server to handle multiple concurrent clients, routing responses back to the correct client. Subclasses implement `msg_handler_fn(msg: dict, pid: int | None)` to define message handling logic.

**`DataNamedPipe`** provides the same multiplexing model for binary data, using length-prefixed frames. Subclasses implement `data_handler_fn(data: bytes, pid: int | None)`.

### ToolServer

`ToolServer` extends `TextNamedPipe` with a standardized protocol for building **model servers** — persistent processes that expose a model or other capability to one or more clients (e.g. an orchestrator or an agent). It defines a set of built-in commands (`subscribe`, `unsubscribe`, `ping`, `get_state`, `get_description`, `get_help`, `get_config`, `list_interfaces`, `get_interface`, `stop`) and allows tools to register custom commands with the `@server.handler("cmd")` decorator:

```python
from named_pipes import ToolServer

with ToolServer("demo", description="Greets people by name.") as server:

    @server.handler("greet")
    def _(msg, pid):
        server.send_event(
            "greeting", pid, message=f"Hello, {msg.get('name', 'World')}!"
        )

    server.listen().wait()
```

The full protocol specification is in [`named-pipe-tools.md`](named-pipe-tools.md).

### ToolClient

`ToolClient` extends `TextNamedPipe` with the client side of the Named Pipe Tools protocol. It connects to a `ToolServer` at `/tmp/tool-{name}`, handles subscribe/unsubscribe automatically via the context manager, and provides `send_command` for building well-formed requests.

Register event handlers with the `@client.on("event")` decorator; each handler receives the event dict:

```python
import threading

from named_pipes import ToolClient

done = threading.Event()

with ToolClient("chat") as client:

    @client.on("token")
    def _(msg):
        if msg.get("done"):
            done.set()
        else:
            print(msg.get("text", ""), end="", flush=True)

    client.send_command("chat", messages=[{"role": "user", "content": "Hello"}])
    done.wait()
    print()
```

Handlers run on the client's listener thread, so keep them short and thread-safe.

The context manager calls `listen()` and `subscribe()` on entry, and `unsubscribe()` on exit. Without the context manager, call these manually, then `_close()` to stop the listener and remove the downstream pipe.

### ChatServer

`ChatServer` inherits from `ToolServer` and implements an LLM inference tool. It registers two commands:

- **`chat`** — streaming inference; sends `{"event": "token", "text": ..., "done": false}` events as chunks are generated, followed by a `done: true` sentinel
- **`chat_blocking`** — non-streaming inference; returns the full reply in one `reply` event

Backends:

- **`Backend.MLX_LM`** — mlx-lm on Apple Silicon (default on macOS)
- **`Backend.TRANSFORMERS`** — HuggingFace Transformers with `TextIteratorStreamer`; device is auto-detected (MPS / CUDA / CPU)
- **`Backend.VLLM`** — vLLM for higher-throughput serving (default on Linux)
- **`Backend.VLLM_MLX`** — vLLM on MLX

```python
from named_pipes.chat import Backend, ChatConfig, ChatServer

with ChatServer(
    ChatConfig(
        model="Qwen/Qwen3.5-0.8B",
        backend=Backend.TRANSFORMERS,
        description="Simple LLM chat server powered by Qwen3.5-0.8B.",
        backend_kwargs={"max_new_tokens": 256, "do_sample": False},
    )
) as ch:
    done = ch.listen()
    print("LLM server listening on /tmp/tool-chat ...")
    done.wait()
```

See [`src/examples/chat_client.py`](src/examples/chat_client.py) for a working client example.

### TTSServer

`TTSServer` inherits from `ToolServer` and implements a real-time text-to-speech tool. It accumulates incoming text tokens, normalises them for speech (Markdown, URLs, numbers), releases the first clause early and then whole sentences, and synthesises each chunk on a dedicated owner thread. Audio plays through the speakers and, on request, streams to clients as PCM `audio` events.

Synthesis runs behind a pluggable backend chosen by `TTSConfig.model` — a catalogue alias or any Hugging Face id (`cpipe --tts-models` lists them with their licences):

| Alias | Backend | Notes |
|-------|---------|-------|
| `kokoro` (default) | mlx-audio | 82M, 8 languages, preset voices |
| `phonon` | mlx-audio | Gradium Phonon 31M, English, very low latency, Apache-2.0 |
| `pocket` / `pocket-mlx` | pocket-tts (CPU) / mlx-audio | Kyutai Pocket TTS, streaming + voice cloning, keeps the GPU free |
| `qwen3-tts`, `qwen3-tts-clone` | mlx-audio | 10 languages, voice design / 3-second cloning |
| `ming-0.5b`, `ming-tiny` | mlx-audio | Ant Ming-3.0, MIT, cloning |
| `vibevoice-rt`, `chatterbox`, `moss-nano` | mlx-audio | see `cpipe --tts-models` |
| `voxtral`, `breeze`, `drama3` | mlx-audio | top quality; non-commercial or revenue-capped licences |
| `vllm-omni` | HTTP | Linux: any model served by vLLM-Omni |
| `sine` | none | test tones, for development |

Commands (in addition to `ToolServer` builtins):

| Command | Data | Description |
|---------|------|-------------|
| `text` | token string | Append tokens; speech starts at the first clause |
| `flush` | — | Speak what remains and close the utterance |
| `speak` | text, optional `id`/`voice`/`lang`/`speed` | One-shot utterance |
| `cancel` | — | Stop now (barge-in) |
| `set_voice` | `voice`, `lang`, `speed` | Change defaults |
| `list_voices` / `clone_voice` | — / `name`, `wav`, `text` | Voices and voice cloning |
| `set_output` | `pcm: bool` | Receive PCM `audio` events |
| `get_metrics` / `list_models` | — | Latency of the last utterance / the catalogue |

```python
from named_pipes.tts import TTSConfig, TTSServer

with TTSServer(TTSConfig(model="phonon")) as ch:
    done = ch.listen()
    print("TTS server listening on /tmp/tool-tts ...")
    done.wait()
```

See [`src/examples/tts_client.py`](src/examples/tts_client.py) for an LLM→TTS pipeline client that streams tokens directly into the TTS server, and [`src/examples/tts_barge_in.py`](src/examples/tts_barge_in.py) for cancelling speech when STT hears the user.

### STTServer

`STTServer` inherits from `ToolServer` and implements a real-time speech-to-text tool. It captures the microphone and runs a configurable voice pipeline:

```
isolator → denoiser → VAD → streaming recognizer → end-of-turn
```

Transcripts and turn events are broadcast to all subscribers as JSON.

The default pipeline is the vendored [Voxtral](https://mistral.ai/news/voxtral) Mini 4B Realtime recognizer (MLX), Silero VAD, and silence endpointing. You can swap in other components with `STTConfig`, `cpipe --serve stt --asr … --turn …`, or the `set_pipeline` command on a running server. Alternatives include:
- recognizers: Nemotron, Parakeet, Moonshine, Kyutai, and sherpa-onnx models
- end-of-turn models: Smart Turn, turn-1-mini
- denoisers
- VoxLock target-speaker isolation

`cpipe --stt-components` lists the full catalogue.

Broadcast events:

| Event | Description |
|---------|-------------|
| `speech_start` | VAD opened a turn |
| `token` / `speech` | New text fragment / running transcript |
| `speech_pause` / `speech_resume` | Pause judged mid-turn by the end-of-turn model |
| `speech_end` | Turn complete, with `reason`, `endpoint_ms`, `first_token_ms`, `flush_ms` |

See [`src/named_pipes/stt/README.md`](src/named_pipes/stt/README.md) for commands, config, components and measured latencies.

```python
from named_pipes.stt import STTServer

with STTServer() as ch:
    done = ch.listen()
    print("STT server listening on /tmp/tool-stt ...")
    done.wait()
```

See [`src/examples/stt_client.py`](src/examples/stt_client.py) for a working subscriber client.

---

## cpipe CLI reference

`cpipe` is installed as a console script and lets you send commands to any `ToolServer` from the terminal, like `curl` for pipes. Discovery commands (`--list`, `--pid`, `--clear`) only show pipes following the `tool-*` naming convention.

```bash
# Send a command (subscribe → send → wait for response → unsubscribe)
cpipe /tmp/tool-chat chat -j '{"messages": [{"role":"user","content":"Hello"}]}'

# Discover running ToolServer instances
cpipe --list            # tool pipes (tool-*) connected / orphaned under /tmp
cpipe --pid             # same, plus the PIDs that have each pipe open
cpipe --clear           # delete orphaned tool pipes (no process has open)

# Options
cpipe --timeout 30      # seconds to wait for response (default: 5)
cpipe --no-subscribe    # skip subscribe/unsubscribe handshake
cpipe --no-wait         # fire and forget
cpipe -v                # verbose: print sent/received messages to stderr
```

For the Claude Code skill that teaches the assistant to use `cpipe`, see [`.claude/skills/cpipe/SKILL.md`](.claude/skills/cpipe/SKILL.md).

---

## Installation details

```bash
pip install -e .            # core library only
pip install -e ".[llm]"     # LLM inference support
pip install -e ".[tts]"     # TTS (macOS: mlx-audio + sounddevice)
pip install -e ".[pocket]"  # Kyutai Pocket TTS on the CPU (TTSConfig(model="pocket"))
pip install -e ".[stt]"     # STT (sounddevice; Voxtral weights vendored)
pip install -e ".[kokoro]"  # Kokoro phonemiser (English misaki frontend)
pip install -e ".[dev]"     # dev tools
```

**Platform-specific dependencies:**

| Extra | macOS | Linux |
|-------|-------|-------|
| `[llm]` | `mlx-lm`, `transformers>=5.5.0`, `torch` | `vllm`, `transformers>=5.5.0`, `torch` |
| `[tts]` | `mlx-audio>=0.6.8`, `sounddevice` | `vllm-omni`, `sounddevice` |
| `[pocket]` | `pocket-tts>=4` | `pocket-tts>=4` |
| `[stt]` | `sounddevice` (Voxtral vendored under `named_pipes/stt/voxtral/`) | — |
