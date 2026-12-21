# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Overview

Hosts local AI models and model pipelines (LLM chat, TTS, STT, motion diffusion) as independent, persistent server processes on one machine, connected by low-latency named pipes, with Python servers/clients and a C# (.NET 10) client. One process per model gives fault isolation, avoids concurrent Metal use in one process on Apple Silicon, and lets each server be restarted on its own. Named pipes give lower latency than local HTTP. Agents are one kind of client.

## Commands

```bash
pip install -e ".[dev]"            # core + pytest/ruff (add llm, tts, stt, ... extras as needed; all = llm,tts,stt)
uv run cpipe --serve tts           # with uv: dev tools and the three servers install by default, no --extra needed
pytest tests/                      # model-dependent tests skip when weights/packages are missing
pytest tests/ --group stt-aec      # one CI test group; groups are in tests/conftest.py, every test file needs one
ruff check . && ruff format --check .
mypy                               # the files listed under [tool.mypy] in pyproject.toml

cpipe --serve chat|tts|stt         # start a bundled server
cpipe chat ping                    # send one command (like curl for pipes)
cpipe --list                       # discover running tool-* servers
cpipe --models                     # the model registry: what each server may load, vetted or not, installed or not
cpipe --installed                  # the registry's models that are on this machine, with size and location
cpipe                              # no args: TUI dashboard
```

### Minimal ToolServer demo

```bash
python src/examples/demo_server.py          # Terminal 1 — /tmp/tool-demo with a `greet` command
cpipe demo greet -j '{"name": "Ada"}'       # Terminal 2
```

### C# client

```bash
cpipe --serve stt                           # Terminal 1
cd src/MyClientConsole && dotnet run        # Terminal 2 — Program.cs is a streaming STT client
```

**Startup order matters:** the server creates the upstream FIFO (`/tmp/tool-{name}`) before a client opens it. `ToolClient` raises `ServerNotFoundError` otherwise.

### Vetting a model

```bash
cpipe --models                                             # the model registry: status, pinned revision, licence
uv run python vetting/vet.py stt-batch.model.cohere-transcribe-2-6bit --write
```

`vetting/vet.py` loads the real weights through the real server and records a passing run as the entry's `vetted` block in `src/named_pipes/models.toml`, then rewrites the docs' catalogue (after any other change to `models.toml`, run `python -m named_pipes.catalog docs/catalog`). It runs by hand, one model at a time (it refuses below 35% free memory), and never in CI: `vetting/` is outside `tests/`. See `vetting/README.md`.

### Docs site

```bash
cd docs && npx mint dev                     # Mintlify preview; `npx mint validate` / `npx mint broken-links` to check
```

## Architecture

### Named Pipe Tools protocol

Each tool exposes two kinds of named pipe:

| Pipe path | Direction | Format |
|---|---|---|
| `/tmp/tool-{name}` | client → server | Newline-delimited JSON `{"pid": ..., "cmd": "...", ...}` |
| `/tmp/tool-{name}-{pid}` | server → client | Newline-delimited JSON `{"event": "...", ...}` |

The server creates the upstream FIFO.  Each client creates its own downstream
FIFO, which the server opens after receiving a `subscribe` command.  Replies go
to the sender only; `state_changed` and producer events (STT transcripts, TTS
playback) are broadcast to all subscribers.

All FIFOs are opened `O_RDWR` (using `FileAccess.ReadWrite` in C#) so open
calls never block and the read end never sees EOF when the remote writer closes.

See `named-pipe-tools.md` for the full protocol specification and `docs/` for the Mintlify site.

#### Python side (`src/named_pipes/`)
- `paths.py`: every pipe, lock and ring path is built here (`tool_pipe_path`, `client_pipe_path`, `lock_path`, `ring_path`); `NAMED_PIPES_DIR` moves them out of `/tmp`. `errors.py`: the exceptions the library raises (`ServerNotFoundError`, `ServerAlreadyRunningError`, `ServerNotRespondingError`, ...); only the command-line entry points turn them into an exit status. `logs.py`: library code logs, it does not print.
- `pipes/text.py`, `pipes/data.py`: transport layer (`TextNamedPipe`, `DataNamedPipe`, `Role`) — role-based pipe management, background listener thread with `select` on a non-blocking descriptor. `pipes/subscribers.py`: `SubscriberTable`, the per-PID downstream pipes both transports share. Anything on a pipe that is not a JSON object is discarded, and a handler that raises is reported, never fatal to the listener.
- `pipes/ring.py`: `SharedAudioRing` — single-writer, multi-reader audio ring in a memory-mapped file (`/tmp/tool-{name}.playback.ring`), for audio several processes read at once. The TTS server publishes its playback there; the STT echo canceller reads it. Needs NumPy, so it is not imported by `named_pipes/__init__.py`.
- `tools/server.py`: `ToolServer` — listens on `/tmp/tool-{name}` and holds `/tmp/tool-{name}.lock` (one server per name).  Register custom commands with `@server.handler("cmd")` (handlers take `(msg, pid)`); answer with `server.reply(pid, event, ...)`, tell everyone with `server.broadcast(event, ...)`.  A command's `req_id` is echoed in its replies.  Built-in: `subscribe`, `unsubscribe`, `ping`, `get_state`, `get_description`, `get_help` (serves `HELP.md` beside the subclass), `get_config`, `list_interfaces`, `get_interface`, `stop`.
- `tools/client.py`: `ToolClient` — creates the per-PID downstream FIFO and subscribes.  Register event handlers with `@client.on("event")` or `client.on_any(fn)`; `client.request(cmd)` sends a command and returns its answer.
- `tools/model_server.py`: `ModelServer` — what the bundled servers share: the model loads off the listener thread, `load_error`, `wait_until_ready()`, and one policy for a load that fails. `ModelWorker` is the single thread that loads a model and runs its requests. `tools/launch.py`: the entry point behind every `launch.py` and `cpipe --serve` (SIGTERM stops a server cleanly).
- `interfaces/`: Pydantic `Interface` schemas (`BASE`, `CHAT`, `TTS`, `STT`, `ARDY`, `MOTION`, `PLAYBACK`, `JOBS`, `MODELS`, `AMT`, `STT_BATCH`); `registry.INTERFACES` must contain every interface a server advertises via `_list_interfaces()`. `tests/test_interface_conformance.py` fails when a server sends an event or field, or handles a command, that no interface declares.
- `chat/`, `tts/`, `stt/`, `ardy/`: bundled servers (each has a Pydantic config, `launch.py` subprocess entry point, `HELP.md`). `chat/backends.py`: one class per LLM backend.
- `motion/`: the shared `motion` interface: `serving.py` (`add_motion_handlers`, `parse_synthesize` with every refusal, the `MotionBackend` protocol), a stub server (`stub.py`, `launch.py`) and `MotionClient`. `tensors.py`: the tensor codec `ardy` and `motion` share; needs NumPy, so not imported by `named_pipes/__init__.py`.
- `stt_batch/`: file transcription. `backends.py`: the backend interface (`STTBatchBackend`, `Capabilities`), the stub and Parakeet; `mlx_backend.py`: the `mlx_audio` backend, the default on macOS (its default model is Cohere Transcribe 2.0, 6-bit): one `Family` per kind of recognizer mlx-audio loads (how it is called, what it can do). A backend without the `word_times` capability sends segments with no words, and the server times them with the forced aligner (`_AlignedContext` in `server.py`). Streaming recognizers are refused.
- `stt/aec/`: echo cancellation (`STTConfig(aec="kalman")`) — ring reference, GCC-PHAT delay tracking, frequency-domain Kalman filter, residual suppressor. Tests use simulated rooms and a simulated playback process (`tests/_stt_aec_helpers.py`).
- `app/cli.py`, `app/tui.py`: `cpipe` CLI and Textual TUI.
- `models.py`, `models.toml`: the model registry, `[server.slot.alias]` entries for every model and STT component a bundled server may load, each Hugging Face repository pinned to a full commit id. A config that names an unlisted model is refused unless it sets `allow_unvetted` (the chat server only warns); download sites pass `models.revision_of(repo)` or `**models.pin(repo)`. A `url` entry lists each file under `[[...downloads]]` with its `url`, `sha256` and `path`; components get it with `models.download(path)` and `stt/enhance/_download.fetch`, which checks the SHA-256 on every load. An entry's status is derived, never written: `vetted` only while its `vetted` block matches the pinned revision. `tests/test_model_registry.py` covers reading and enforcement and loads no model.
- `catalog.py`: writes the docs' model catalogue (`docs/catalog/`, one page per modality) from the registry: `python -m named_pipes.catalog docs/catalog`. The pages are generated, never edited; a test fails when they are not what the registry gives, and `vetting/vet.py --write` rewrites them.
- `installed.py`: whether an entry's weights are on this machine (`installed(entry)`), without downloading or importing anything: the Hugging Face cache at the pinned revision for `hub`, the entry's `downloads` under `paths.downloads_dir()` for `url`, package metadata for `package`.
- `registry.py`: server types, backends and interfaces; `REGISTRY` is built from the model registry.  `utils.py`: FIFO creation and checks, the server lock, `scan_pipes()` (only `tool-*` directly in the pipe directory), `get_pids_for_pipe()`, orphan detection.

#### C# side (`src/MyClientConsole/`)
- `ToolClient.cs`: mirrors `tools/client.py`.  Creates `/tmp/tool-{name}-{pid}` via `mkfifo` P/Invoke, opens both FIFOs `O_RDWR`, runs a background `ToolClientListener` thread.  Register handlers with `On("event", handler)`.  Call `StartListening()`, then `Subscribe()` before sending commands.  Throws `ServerNotFoundException` when the server is not running.
- `Program.cs`: streaming STT client (mirror of `src/examples/stt_client.py`) — lists devices, starts transcription, redraws the transcript in place.
- `tests/ToolClient.Tests/`: xUnit tests against `tests/tool_stub_server.py` (`pip install -e .` first, then `dotnet test`).
