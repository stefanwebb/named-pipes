<div align="center">
<img src="https://raw.githubusercontent.com/stefanwebb/named-pipes/main/MascotAnimation.gif" width="75%"></img>
</div>

<h1 align="center">Named Pipes for Local Model Servers</h1>

<p align="center">
Run each local AI model in its own persistent process — LLM, TTS, STT and more — and connect them with low-latency named pipes. One machine, no network stack.
</p>

---

## ✨ Highlights

- **One process per model** — each model runs in its own server process, so a crash, hang or out-of-memory in one leaves the orchestrator and the other models running
- **Reliable on Apple Silicon** — two Metal-backed models evaluated in one process can deadlock; separate processes give each model its own Metal context
- **Persistent servers** — model weights and state stay loaded between calls and across orchestrator restarts; no per-request startup cost
- **Independent lifecycles** — restart or swap one model while the others stay warm; each server can run in its own Python environment
- **Kernel-speed IPC** — named pipes route through kernel memory, not a network stack; lower latency than local HTTP
- **Multi-client fanout** — one server handles many concurrent clients; each gets its own downstream pipe
- **Decorator API** — register command handlers with a single `@ch.handler("CMD")` line
- **`cpipe` CLI** — send ad-hoc commands to any running server from the terminal, like `curl` for pipes
- **Ready-made servers** — drop-in pipes for LLM chat, text-to-speech, and speech-to-text
- **Swappable TTS models** — Kokoro, Phonon, Pocket TTS, Qwen3-TTS, Ming-3.0, Voxtral, Breeze, Fish Audio Drama 3 and more, with streaming, barge-in and voice cloning
- **Claude Code skill** — an included skill teaches the assistant to discover and query live servers without leaving the session

## Overview

This library hosts local AI models and model pipelines as **independent server processes** on one machine. Each model — an LLM, a speech recognizer, a voice synthesizer — loads once into its own process and stays resident. An orchestrator in Python or C# talks to it through a pair of named pipes.

### Why one process per model

- **Fault isolation** — native model runtimes crash, hang and run out of memory. When that happens in a separate process, the orchestrator and the other models keep running, and you restart only the server that failed. Use the `ping` command or `cpipe --pid` to check that a server is alive.
- **Apple Silicon** — Metal does not require separate processes, but in practice they are the reliable way to run several Metal-backed models at once. Evaluating two MLX models from different threads of one process can deadlock the Metal command queue, and macOS does not support forking workers (fork without exec) from a process that has already initialised Metal. Independently launched servers avoid both problems.
- **Real parallelism** — servers do not share a Python GIL, so speech recognition is not held up while the LLM is generating.
- **Separate dependencies** — each server can run in its own Python environment, so models with conflicting package requirements can work side by side.
- **Independent lifecycles** — swap or restart one model without reloading the others, and restart the orchestrator without reloading any of them. Stopping a server returns all of its memory to the system.

### Why named pipes

Named pipes route data through kernel memory rather than a network stack. They offer lower latency than local HTTP and far less complexity than shared memory — a practical sweet spot for real-time applications like voice agents.

### Use with agents

The same servers work as tools for an agent. An included Claude Code skill teaches the assistant how to discover running pipe servers with `cpipe --list`, inspect their capabilities, and send commands.

For a deeper look at the design decisions and API reference, see [DOCS.md](DOCS.md).

## Installation

```bash
# Core library only
pip install -e .

# With LLM inference support
pip install -e ".[llm]"

# With TTS support (macOS: mlx-audio + sounddevice)
pip install -e ".[tts]"

# Kyutai Pocket TTS on the CPU (optional TTS backend)
pip install -e ".[pocket]"

# With STT support (sounddevice; Voxtral weights vendored)
pip install -e ".[stt]"
```

Requires **Python 3.11+**. See [DOCS.md](DOCS.md) for platform-specific dependency details.

## Quick start

**1. Start a server** (Terminal 1):

```bash
conda activate named-pipes
cpipe --serve chat   # LLM server on /tmp/tool-chat
```

**2. Query it from the CLI** (Terminal 2):

```bash
cpipe /tmp/tool-chat chat -j '{"messages": [{"role":"user","content":"Hello!"}]}'
```

**3. Or write a client in Python:**

```python
import threading

from named_pipes import ToolClient

done = threading.Event()

with ToolClient("chat") as ch:

    @ch.on("token")
    def _(msg):
        if msg.get("done"):
            done.set()
        else:
            print(msg.get("text", ""), end="", flush=True)

    ch.send_command("chat", messages=[{"role": "user", "content": "Hello!"}])
    done.wait(timeout=30)
```

## Voice cockpit demo

See the whole voice pipeline at work in one terminal, with no microphone or models needed:

```bash
python src/examples/voice_cockpit.py --simulate
```

<div align="center">
<img src="https://raw.githubusercontent.com/stefanwebb/named-pipes/main/docs/images/voice-cockpit.svg" width="90%"></img>
</div>

It shows live captions with word timings, the end-of-turn decision, a latency breakdown from your last word to the first audio, and barge-in. Drop `--simulate` to talk to the real STT, chat and TTS servers. See [`src/examples/README.md`](src/examples/README.md#voice-cockpit).

## Examples

Start order matters — **server first**, then client (server creates the FIFOs).

```bash
# LLM chat
cpipe --serve chat                      # Terminal 1
python src/examples/chat_client.py     # Terminal 2

# LLM → TTS pipeline (spoken output)
cpipe --serve chat                      # Terminal 1: LLM  (/tmp/tool-chat)
cpipe --serve tts                       # Terminal 2: TTS  (/tmp/tool-tts)
python src/examples/tts_client.py      # Terminal 3: pipeline client

# Pick a TTS model (cpipe --tts-models lists them with licences)
cpipe --serve tts --tts-model phonon

# Speech-to-text
cpipe --serve stt                       # Terminal 1: STT  (/tmp/tool-stt)
python src/examples/stt_client.py      # Terminal 2: subscriber

```

## `cpipe` — CLI tool

```bash
cpipe /tmp/tool-chat chat -j '{"messages": [{"role":"user","content":"Hello"}]}'

cpipe --version  # show installed version
cpipe --list     # discover running ToolServer instances (tool-* pipes)
cpipe --pid      # same, plus PIDs that have each pipe open
cpipe --clear    # delete orphaned tool pipes
```

See [DOCS.md](DOCS.md) for all options and the full protocol reference.

## Claude Code skill

An included skill at [`.claude/skills/cpipe/SKILL.md`](.claude/skills/cpipe/SKILL.md) teaches Claude Code how to use `cpipe` to discover, inspect, and interact with live servers — so the LLM can query a local inference server or trigger TTS playback without leaving the coding session.

## Resources

- [DOCS.md](DOCS.md) — architecture, API reference, protocol spec, and design rationale
- [`named-pipe-tools.md`](named-pipe-tools.md) — `ToolServer` protocol specification
- [`src/examples/chat_client.py`](src/examples/chat_client.py) — LLM chat example
- [`src/examples/tts_client.py`](src/examples/tts_client.py) — TTS example
- [`src/examples/stt_client.py`](src/examples/stt_client.py) — STT example
