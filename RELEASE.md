## Breaking changes

- **A missing server raises, it does not exit** — `ToolClient(name)` (and `TextNamedPipe` / `DataNamedPipe` in the client role) raised `SystemExit(1)` from the constructor when the server's pipe was not there. They now raise `ServerNotFoundError` (a `ConnectionError`, in `named_pipes.errors`). Code that relied on the process ending should catch it; `except Exception` now does
- **A server no longer creates a client's pipe** — `subscribe(pid)` on a server used to create `/tmp/tool-NAME-PID` if it was missing, which left a stray pipe behind for every bogus or dead pid. It now raises `FileNotFoundError`; the client creates its pipe before it subscribes, as the protocol always said
- **Tool names are checked** — letters, digits, `_`, `.` and `-`, and not ending in `-<digits>` (the protocol's existing naming constraint, now enforced: such a server was invisible to `cpipe --list` and the dashboard). Anything else raises `InvalidToolNameError`
- **One server per name** — a second server with a name that is being served raises `ServerAlreadyRunningError` instead of starting. Before, the two shared one pipe, each reading part of the traffic, and the first to exit deleted the pipe the other was serving
- **`vllm_mlx` is not a chat backend** — it was in the `Backend` enum but nothing implemented it, so the server failed with "unknown backend" once it tried to load. `ChatConfig` now rejects it. The registry's `"vlm_mlx"` typo is corrected
- **The TTS server stops when its model cannot be loaded**, as the chat server does, and `cpipe --serve tts` exits with status 1. It used to stay up answering every command with the same error
- **`chat_blocking` waits for a model that is still loading**, as `chat` does, instead of answering `model is still loading`
- **`cpipe --basic` is gone**, with the upper-case `SUBSCRIBE` protocol it spoke, which no server in this package has spoken since `BasicPipeChannel` was removed. `--tool` is accepted and ignored
- **`scan_pipes` and `list_fifos` look only at `tool-*` pipes directly inside the directory** (`prefix=""` lists every FIFO there). `cpipe --list DIR` no longer searches subdirectories
- **Pipes are created with mode `0600`** (they were `0644` under the usual umask), and `ensure_pipe` raises `NotAPipeError` for a path that is a regular file, a symlink or another user's
- **The C# `PipeChannel` class is removed**, with its tests and `tests/server_llm.py`. `ToolClient.Subscribe` now returns `bool`
- Subclasses that override `_close()` should override `close()`; `_close()` still works and is still what leaving a `with` block calls
- Servers and the library log (`logging.getLogger("named_pipes")`) instead of printing. A server with `verbose=True`, `cpipe --serve` and the `launch` modules send the log to stderr, where part of it used to go to stdout

## Fixes

- **A message could leave a server running but deaf.** Valid JSON that was not an object (`[1]`), a `cmd` that was not a string, a `pid` that was not a pid, a missing `sounddevice`, or any exception in any handler killed the listener thread: the process stayed up, its pipe stayed "connected", and nothing was ever answered again. Messages are now checked before a handler sees them, and a handler that raises is answered with an `error` event (`cmd`, `message`) while the listener carries on. The same holds for `DataNamedPipe` handlers and for the C# client, where either ended the process
- **A line with no newline blocked shutdown.** A sender that died half-way through a message left the listener inside `readline()`, where `stop()` could not reach it, and `close()` waited for ever. The pipe is now read without blocking and lines are assembled in a buffer
- **Starting a server, `cpipe --list` and the dashboard disturbed other programs.** `scan_pipes` walked all of `/tmp` and probed every FIFO it found by opening and closing its write end, which gives a read-only reader end-of-file: an unrelated `cat fifo` exited. The dashboard did this once a second
- **An answer to a command without a `pid` went to every subscriber.** `send_event(event, None)` means "broadcast", so an "unknown command" error for a message that named no sender was sent to all clients. Handlers now answer with `reply(pid, ...)`, which sends nothing when there is no sender
- **Two chat requests could run on one model at once**, each on a thread of its own — the concurrent Metal use the one-process-per-model design exists to avoid — and an exception during generation left the client waiting for a `done` that never came. The chat server now loads and runs its model on a single worker thread; a request that fails is answered with `error` and, for `chat`, the `done: true` sentinel
- **Transformers chat backend with the default config** — `backend_kwargs` defaults to `{"max_tokens": 4096}`, which `model.generate()` rejects. It is now read as `max_new_tokens`. A generation thread that dies no longer leaves the stream waiting
- **STT `start` and `set_pipeline` blocked the listener** while models loaded, so `ping` and `get_state` went unanswered for as long as that took. Both now return at once and load on their own threads; `set_pipeline` answers with `pipeline` when the swap is done and refuses a second swap meanwhile. A preload that failed is now reported by `start` (the error was stored and never read). A capture thread that outlives `pause` is kept instead of forgotten, so a second can no longer open the same microphone. Utterance audio for the aligner is no longer rebuilt with `np.append` on every block
- **`DataNamedPipe.unsubscribe` deleted the client's pipe**, so a client that subscribed again never received anything. A frame's length prefix is now bounded (`MAX_FRAME_BYTES`); it was trusted up to 4 GiB
- **The wheel had no `HELP.md`**, so `get_help` fell back to the one-line description for anyone who installed from PyPI, and it installed `src/examples` and `src/scratch` as top-level `examples` and `scratch` packages
- **Interface definitions disagreed with the servers** — `help` was declared with a `text` field but sent as `help`; `config` was declared as one nested field but sent flat; `speech` did not declare `words_source`; `error` was missing from `base`
- **The dashboard could stop updating for good** when a server went away between being found and being connected to (`SystemExit` on its polling thread ended the thread silently), and stalled on a server that did not answer
- **`kill` left a server's pipes behind.** `launch` and `cpipe --serve` now stop cleanly on SIGTERM
- `tests/test_stt_pipeline_engine.py::test_stt_config_maps_legacy_keys` failed where `sounddevice` is installed without PortAudio; it did not need `sounddevice`

## New features

- **Request IDs** — any command may carry `req_id`, which the server echoes in the events that answer it (errors included), so a reply can be told from the broadcasts around it. `ToolClient.request(cmd, timeout=5.0, **fields)` sends a command and returns its answer
- **`ToolServer.reply(pid, event, ...)` and `broadcast(event, ...)`** say which is meant; `ToolServer.close()`, `name` and `pipe_path` are public
- **`ToolClient.on_any(fn)`** — a handler for every event. The context manager raises `ServerNotRespondingError` when the server does not confirm the subscription within `SUBSCRIBE_TIMEOUT_S`
- **`NAMED_PIPES_DIR`** moves the pipes, lock files and rings out of `/tmp` (Python and C#). Every path is built in `named_pipes.paths`
- **`ModelServer`** (`named_pipes.tools.model_server`) — the lifecycle the bundled servers now share: the model loads off the listener thread, `load_error`, `wait_until_ready()`, one policy for a load that fails. `ModelWorker` is the single thread that loads a model and runs its requests in order. The motion server now loads in the background too, and tells a client that is early that the model is still loading
- **`named_pipes.tools.launch`** — `serve(server, label)` and `start(make_server, label)`: what the four `launch` modules and `cpipe --serve` have in common
- The chat server answers `get_config` (model, backend and their settings)
- C# `ToolClient`: `Subscribe(timeout)`, `HandlerFailed`, `ServerNotFoundException`, `PipePath(name)`

## Improvements

- `cli.main` (394 lines) is a parser plus one function per mode; invalid `--chat-json` / `--stt-json` and an invalid server config are reported instead of raised; a stream may outlast `--timeout` only while chunks keep arriving
- Chat backends are classes (`named_pipes.chat.backends`), as the TTS backends are
- `_repair_spoken` (forced-alignment repair) and `stream_transcribe` (the console transcriber) are split into named stages. Both were checked against the code they replace: identical output on 6,000 random alignments, and an identical trace of every callback and model call on 13 scripted sessions
- CI runs the Python tests on Linux and macOS, on Python 3.11 and 3.13; type-checks the transport and tool protocol with mypy; builds the wheel and checks what is in it; and builds and tests the C# solution, which was only format-checked
- New tests: what a server survives on its pipe, the interface definitions against the servers' source, the chat worker, STT responsiveness, the dashboard (headless), and the console transcriber without MLX
