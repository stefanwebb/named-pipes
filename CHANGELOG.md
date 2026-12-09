# Changelog

## 0.10.0 — 2026-12-08

### Breaking changes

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

### Fixes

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

### New features

- **Request IDs** — any command may carry `req_id`, which the server echoes in the events that answer it (errors included), so a reply can be told from the broadcasts around it. `ToolClient.request(cmd, timeout=5.0, **fields)` sends a command and returns its answer
- **`ToolServer.reply(pid, event, ...)` and `broadcast(event, ...)`** say which is meant; `ToolServer.close()`, `name` and `pipe_path` are public
- **`ToolClient.on_any(fn)`** — a handler for every event. The context manager raises `ServerNotRespondingError` when the server does not confirm the subscription within `SUBSCRIBE_TIMEOUT_S`
- **`NAMED_PIPES_DIR`** moves the pipes, lock files and rings out of `/tmp` (Python and C#). Every path is built in `named_pipes.paths`
- **`ModelServer`** (`named_pipes.tools.model_server`) — the lifecycle the bundled servers now share: the model loads off the listener thread, `load_error`, `wait_until_ready()`, one policy for a load that fails. `ModelWorker` is the single thread that loads a model and runs its requests in order. The motion server now loads in the background too, and tells a client that is early that the model is still loading
- **`named_pipes.tools.launch`** — `serve(server, label)` and `start(make_server, label)`: what the four `launch` modules and `cpipe --serve` have in common
- The chat server answers `get_config` (model, backend and their settings)
- C# `ToolClient`: `Subscribe(timeout)`, `HandlerFailed`, `ServerNotFoundException`, `PipePath(name)`

### Improvements

- `cli.main` (394 lines) is a parser plus one function per mode; invalid `--chat-json` / `--stt-json` and an invalid server config are reported instead of raised; a stream may outlast `--timeout` only while chunks keep arriving
- Chat backends are classes (`named_pipes.chat.backends`), as the TTS backends are
- `_repair_spoken` (forced-alignment repair) and `stream_transcribe` (the console transcriber) are split into named stages. Both were checked against the code they replace: identical output on 6,000 random alignments, and an identical trace of every callback and model call on 13 scripted sessions
- CI runs the Python tests on Linux and macOS, on Python 3.11 and 3.13; type-checks the transport and tool protocol with mypy; builds the wheel and checks what is in it; and builds and tests the C# solution, which was only format-checked
- New tests: what a server survives on its pipe, the interface definitions against the servers' source, the chat worker, STT responsiveness, the dashboard (headless), and the console transcriber without MLX

## 0.9.0 — 2026-12-06

### New features

- **Echo cancellation** — `STTConfig(aec="kalman")` or `cpipe --serve stt --aec kalman` removes the TTS server's voice from the microphone, so the VAD no longer opens a turn on the agent's own speech and users can interrupt without headphones. A new first pipeline stage (`EchoCanceller`, registry kind `aec`) feeds both the recognizer and the VAD path. `kalman` (`named_pipes.stt.aec`, NumPy only) reads the loudspeaker signal from the TTS server's playback ring, lines it up with the microphone by timestamps and then by measuring the echo's delay (GCC-PHAT, re-aligning when the delay moves), subtracts the echo with a partitioned-block frequency-domain Kalman filter, and removes the remainder with a residual suppressor that refills with comfort noise. 16 ms delay; about 3% of a core while the agent speaks. `get_stats` reports `aec` (`erle_db`, `attenuation_db`, `bulk_delay_ms`, `realignments`, `rescues`, `restarts`, reference state). Tested on simulated rooms only, not yet on real loudspeakers and microphones
- **Shared-memory audio ring** (`named_pipes.pipes.ring.SharedAudioRing`) — a single-writer, multi-reader ring in a memory-mapped file, for audio that several processes read at once. Unlike a FIFO, reading does not consume, any number of readers attach without the writer knowing, and the writer never blocks (safe in an audio callback); a slow reader loses the oldest audio instead of stalling the server. Frames carry a wall-clock anchor so a reader can line them up with another audio stream. The file format is documented for other languages
- **TTS playback ring** — the TTS server publishes everything its speakers play, silence included, to `/tmp/tool-NAME.playback.ring`. New `playback` interface with `get_playback_ring`; `get_config` reports `playback_ring`. `TTSConfig.playback_ring` (default on; no ring without speakers) and `playback_ring_seconds`. `SpeakerPlayer.tap` exposes each block as it goes to the device, with the time it is heard
- **What the user heard of a cancelled reply** — `cancelled`, and the interrupted `speech_end`, now carry `played_s` and `spoken_text`: how much of the utterance came out of the loudspeaker (output latency excluded) and the text for it, in the client's own words and cut back to a whole word. Both are `null` without speakers. The voice cockpit stores that as the assistant's turn after a barge-in, drops a reply of which nothing was heard, shows the unheard rest struck out, and starts the user's next message to the model with a note that they interrupted. Before, the model was given the whole reply it had written, as if the user had heard it
- **Cockpit health check** — `voice_cockpit.py` pings each server every 2 seconds. A server that has sent nothing for 6 seconds, or broadcasts `stopping`, is shown as down; turns waiting on it are released and nothing more is written to its pipe. The cockpit reconnects when the server is started again. Before, a dead server looked healthy and commands to it vanished
- **`ToolClient.subscribe(timeout=...)`** — returns `False` when the server does not confirm in time, where it used to wait forever on a pipe left behind by a crashed server
- **`CommandSpec.reply`** — an interface can name the event that answers each command (`"state_changed"` for a command answered only by a change of state, `NO_REPLY` for one that is not answered). `get_interface` returns it, and the BASE interface now lists the `interface` event that `get_interface` has always sent
- **Install hints** — when a server's packages are missing, `cpipe --serve` and the servers' load errors name the extra to install (`pip install "named-pipes[tts]"`) instead of showing `ModuleNotFoundError`. The STT server prints the hint without `-v`, and the chat server now prints a failed model load to stderr
- **`all` extra and uv defaults** — `pip install "named-pipes[all]"` installs the three bundled servers (`llm`, `tts`, `stt`). In a checkout, `uv run` and `uv sync` install `dev` and `all` by default through dependency groups, so `uv run cpipe --serve tts` needs no `--extra`; `--no-default-groups` gives the core only
- `voice_cockpit.py` turns barge-in on by itself when the STT server runs an echo canceller
- **Pluggable TTS backends** — `TTSServer` is now a protocol front end over a `TTSBackend` interface (`named_pipes.tts.backends`). Backends: `mlx_audio` (any mlx-audio model), `pocket_tts` (Kyutai Pocket TTS on the CPU), `vllm_omni` (Linux, over `/v1/audio/speech`) and `sine` (test tones, no model)
- **TTS model catalogue** (`named_pipes.tts.catalog`) — aliases with licence, voices, language mapping, streaming and cloning settings: `kokoro` (default), `phonon`, `phonon-40m-multilingual`, `pocket`, `pocket-mlx`, `moss-nano`, `qwen3-tts`, `qwen3-tts-clone`, `vibevoice-rt`, `ming-0.5b`, `ming-tiny`, `chatterbox`, `voxtral`, `breeze`, `drama3`, `vllm-omni`, `sine`. Any other Hugging Face id runs through mlx-audio's loader. Restricted licences are printed at load and reported in `get_config`. The registry's TTS entries are generated from the catalogue
- **New TTS commands** — `speak`, `cancel` (barge-in), `set_voice`, `list_voices`, `clone_voice`, `set_output` (PCM `audio` events to clients), `get_metrics`, `list_models`. New events: `tts_metrics` (time to first audio, RTFx), `audio`, `voice`, `voices`, `voice_cloned`, `speaking`, `cancelled`, `output`, `models`; `speech_start`/`speech_end` now carry `utterance_id`, and `speech_end` carries `interrupted`
- **Lower time to first audio** — the first clause of each utterance is released early (`first_chunk_min_words`), and streaming-capable models stream audio in sub-second chunks. Optional `idle_flush_ms`
- **Text normalisation for speech** — strips Markdown, code fences, links and emoji; spells out numbers, years, ordinals, percentages and currency in English
- **Process isolation** — `TTSConfig(isolate=True)` runs the backend in a spawned child and streams PCM back
- **`cpipe --serve tts` options** — `--tts-model`, `--tts-voice`, `--isolate`, `--no-speakers`; `cpipe --tts-models` lists the catalogue
- **`named-pipes[pocket]` extra** (`pocket-tts>=4`); `[tts]` now needs `mlx-audio>=0.6.8`
- `src/examples/tts_barge_in.py` — cancels TTS when the STT server hears the user
- **Word timings from streaming recognizers** — `ASRUpdate.timings` (`TokenTiming`) and `StreamingASR.emits_timings`. Voxtral, Nemotron EN/3.5/Unified, Parakeet TDT/EOU, the sherpa-onnx recognizers and Kyutai now report per-token times, each with a calibrated `timing_offset_ms`. The server sends them live as `speech` events with `words` and `words_source: "asr"`, and `speech_end` carries `asr_words`. Word starts are accurate to roughly 45–150 ms depending on the model; ends are early for all but Parakeet TDT
- **Forced aligners as registry components** (`kind="aligner"`): `qwen3` (default, MLX 4-bit), `qwen3-8bit`, `ctc-en` (wav2vec2, Apache-2.0) and `mms` (1,130 languages, non-commercial). Shared postprocessing normalises numbers and punctuation (mapped back to the original words), repairs outliers such as Qwen3's occasional >1 s misplacements, and applies calibrated offsets. Choose one with `STTConfig(aligner=...)` or `cpipe --serve stt --aligner NAME`; aligned words are sent with `words_source: "aligner"`. New `align` extra
- **Batch forced alignment** — `python -m named_pipes.stt.align` aligns files to a given transcript (or a recognizer's), cuts long audio at silences, and writes JSON, SRT, VTT, CTM or TSV
- **`ChatConfig.template_kwargs`** — passed to the tokenizer's chat template on every backend (as `chat_template_kwargs` for vLLM). `{"enable_thinking": False}` stops a reasoning model from streaming its scratchpad as ordinary tokens, which `mlx-lm` turns on by default for the default model. `cpipe --serve chat --chat-json JSON` sets this and any other `ChatConfig` field
- `src/examples/voice_cockpit.py` — a full-screen voice agent that draws the pipeline as it runs: live captions with word timings (recognizer first, then the forced aligner, with a timed replay), pauses the turn model held open, a latency waterfall from the end of speech to the first audio, barge-in, and the traffic on all three pipes. `t` swaps the turn detector on the live STT server. `--simulate` runs it against scripted servers (`voice_sim.py`) with no microphone or models

### Fixes

- **`speech_end` carries `text`** — the STT server documented the final transcript as a `speech_end` field but removed it before sending, so a client that waited for `speech_end` saw no text. The field is now sent and is part of the `stt` interface
- **`stt` extra installs the default pipeline** — `pip install "named-pipes[stt]"` left out packages the default pipeline imports, so `cpipe --serve stt` failed on a fresh install. The extra now also includes `silero-vad` and `onnxruntime` (the default VAD), `numpy`, `soundfile`, `huggingface_hub` and, on macOS, `mlx-audio` (the default aligner, and MLX for the Voxtral recognizer)
- **`tts` extra runs the default model** — Kokoro, the default TTS model, needs `misaki[en]`, which was only in the `kokoro` extra, so `cpipe --serve tts` failed to load on a `[tts]` install. It is now part of `tts` on macOS
- **`cpipe` prints the answer, not the first event** — a server broadcasts `state_changed` and producer events to every subscriber, and `cpipe` took whichever event arrived first as the reply. `cpipe chat chat_blocking` printed `inferring` and exited before the reply, `cpipe chat chat` exited before the first token, and every Ardy command printed `evaluating`. Each command in the bundled interfaces now declares its reply event (`CommandSpec.reply`), and `cpipe` waits for it; for other commands it skips `state_changed`. Commands declared unanswered (`tts text`, `tts flush`) return at once
- **`DataNamedPipe` frames larger than the pipe buffer** — `recv_data` did one `read()` per frame, which returns at most what the pipe holds (16 to 64 KiB), so a larger frame was truncated and the next read mistook payload for a header. Frames are now read and written in full, and `stop_data()` no longer waits for a frame that never finishes
- **Sending while clients subscribe or unsubscribe** — a worker thread broadcasting while the listener thread handled `subscribe` or `unsubscribe` raised `dictionary changed size during iteration` and killed the worker (in the chat server, leaving the state on `inferring`). `TextNamedPipe` and `DataNamedPipe` now guard their subscriber table and writes with a lock
- **A client that stops reading no longer blocks the server** — a client that was killed, hung or suspended without unsubscribing left a pipe nobody read. Once it filled, the server's next write to it blocked for good, and with it every other client. Subscriber pipes are now written without blocking, and a subscriber whose pipe stays full for `SEND_TIMEOUT_S` (2 s) is dropped with a line on stderr. An `unsubscribe` from a client the server does not know used to raise on the listener thread and stop the server; it is now ignored, and subscribing a PID again closes its old pipe
- **A chat server whose model cannot be loaded stops** — it used to stay up in the `error` state, answering every command with the load error. It now stops, and `cpipe --serve chat` and `named_pipes.chat.launch` exit with status 1. `ChatServer.load_error` holds the reason
- **`TTSServer.wait_until_ready()` returned too early** — the worker marked itself ready before the server had started the audio player and opened the playback ring, so a caller could ask for the ring and be told there was none. Ready is now set after that setup, and a failure during it is reported as a load error
- **A server starting while a pipe is being removed** — `ToolServer` scans `/tmp` for orphaned pipes when it starts. A pipe removed by its owner between the listing and the check (a client exiting at that moment) raised `FileNotFoundError` and the server failed to start. `scan_pipes` now skips pipes it cannot open
- **Parakeet TDT memory** — the MLX buffer cache is released between utterances and capped at 1 GB between re-decoding passes; an 18 s utterance peaked at 6.6 GB of memory before and 2.8 GB after
- **MLX thread affinity** — the TTS model was loaded on the constructor thread and run on a worker thread, which fails on current MLX ("There is no Stream(gpu, 0) in current thread"). Loading, warm-up and synthesis now all run on one owner thread
- The TTS server no longer imports `mlx_audio` or `sounddevice` at module import, so `named_pipes.tts` imports on Linux and in the TUI without the model stack. Model loading happens in the background (state `loading`); a load failure sets state `error` and is reported to clients instead of crashing the constructor
- The TTS server falls back to no speakers (instead of failing) when no audio device is available
- Voice, language and speed are no longer hard-coded (`lang_code="a"`, `speed=1.0`)
- `tts_client.py` example no longer exits on a speech underrun before the utterance is finished

### Changed

- `TTSConfig.model_id` is replaced by `model` (alias or Hugging Face id); `model_id` still works. `voice` defaults to the model's default voice, and `sample_rate` defaults to the model's native rate
- The TUI's TTS launcher has model, voice, language, speakers and isolate fields
- A TTS server with speakers now creates `/tmp/tool-NAME.playback.ring` (about 1 MB, owner-only, removed on shutdown). `TTSConfig(playback_ring=False)` turns it off
- `VoicePipeline.feed()` takes an optional `capture_time` (Unix time of the chunk's first sample), which the microphone loop now supplies for every chunk
- The `llm` extra no longer installs `torch`. The default chat backends (MLX-LM on macOS, vLLM on Linux) do not need it; for `Backend.TRANSFORMERS`, install the new `transformers` extra: `pip install "named-pipes[transformers]"`

### Documentation

- The docs site covers this release: dropped clients, ignored `unsubscribe`, chat stopping on a failed load, install hints and exit status for `cpipe --serve`, `write_all` and `install_hint`, the cockpit health check, and `pause_ms` with a faster SAVA setup for voice agents
- New "np" monogram icon for the favicon, docs logo and README, drawn as one length of pipe

## 0.8.0 — 2026-11-29

### New features

- **Composable realtime voice pipeline (`named_pipes.stt.pipeline`)**
  - `VoicePipeline` runs isolator → denoiser → VAD → streaming ASR → end-of-turn on one thread. The denoiser feeds only the VAD/turn path by default (`denoise_asr=True` to change that).
  - When a turn model judges a pause incomplete, the server sends `speech_pause` and the turn continues instead of splitting the transcript.
  - Every `speech_end` carries `reason`, `turn_prob`, `endpoint_ms`, `first_token_ms`, `flush_ms` and compute times.
  - A registry (`pipeline/registry.py`) catalogues every component with licence, runtime, requirements and cautions.
- **Streaming recognizers**
  - On MLX via mlx-audio: Nemotron Speech Streaming EN, Nemotron 3.5, Nemotron/Parakeet Unified, Voxtral Realtime.
  - Parakeet TDT v2/v3 (parakeet-mlx). Parakeet Realtime EOU 120M is converted from `.nemo` to MLX, and its `<EOU>` token drives `turn="asr-eou"`.
  - On CPU via sherpa-onnx: Parakeet Unified, Nemotron Streaming, Nemotron 3.5, Zipformer, Kroko.
  - Moonshine v2 tiny/small/medium.
  - Kyutai STT 1B, in-process or as a worker in a pinned venv (`NAMED_PIPES_KYUTAI_PYTHON`), exposing its end-of-speech head as `eou`.
  - Voxtral is now an incremental recognizer, and utterances shorter than about 0.5 s are flushed instead of dropped.
- **VADs:** Silero v6 (ONNX, without torch), Silero on MLX, TEN, FireRedVAD (NumPy), Inworld SAVA, MarbleNet v2 (NumPy, without NeMo), WebRTC, and an energy baseline.
- **End-of-turn:**
  - Smart Turn v3.2 (ONNX and MLX)
  - turn-1-mini (streaming; barge-in via torch)
  - NAMO (text)
  - SAVA turn head
  - recognizer EOU
  - silence
- **Denoisers:** DPDFNet (+ lite), GTCRN, UL-UNAS, RNNoise, Hush, and a spectral-gate baseline.
- **VoxLock target-speaker isolation:** it auto-enrolls from the call, and supports `enroll()` and `reset_speaker`.
- **Server commands:**
  - `set_pipeline` swaps components on a live server
  - `get_pipeline`
  - `list_components`
  - `reset_speaker`
  - `get_stats`
- **New events:** `speech_pause`, `speech_resume`, and `speech` with `revised: true` when a recognizer rewrites earlier text.
- **CLI:** `cpipe --serve stt --asr … --vad … --turn … --denoiser … --isolator …` and `cpipe --stt-components`. The TUI STT launcher has a selector for each component.
- **A/B harness:** `python -m named_pipes.stt.bench` reports WER, RTF and latency for every listed combination, with optional noise mixing.

### Improvements

- `STTConfig` now extends `PipelineConfig`. Legacy keys (`model_path`, `temperature`, `vad_onset`, `vad_offset`) are still accepted.

### Infrastructure / Documentation

- `named_pipes/stt/README.md` rewritten for the pipeline, including measured numbers, setup notes and licence cautions.
- Tests for every component. Each one skips cleanly when its weights or packages are missing.

## 0.7.0 — 2026-09-14

### New features

- **ARDY motion-diffusion interface (`named_pipes.ardy`)** — `ArdyServer` serves NVIDIA ARDY autoregressive motion-diffusion inference over a named pipe as a stateless evaluator with five commands: `model_info`, `tokenize`, `detokenize`, `requantize`, and `denoise` (one sampler step). No text encoder is loaded, so the process stays near the ~0.8 GB motion model; `text_feat` is supplied by the caller. Model loading is inlined from the checkpoint's Hydra config so the server imports neither Hydra nor OmegaConf. Launch with `python -m named_pipes.ardy.launch`
- **`ArdyClient` / `ArdySession`** — the client owns all session state (hybrid history tokens, accumulated world translation, first-frame heading) and runs the denoising loop itself via `denoise_loop`, so one loaded model serves many characters and the server can be restarted mid-take. Blocking request/response correlated by `req_id`; tensors travel as base64 little-endian payloads with shape/dtype
- **`ARDY` interface spec** registered in `named_pipes.interfaces`, driving the TUI Messenger's command UI
- **mlx_lm chat backend** — `ChatServer` gains `Backend.MLX_LM` with streaming via `stream_generate`; HuggingFace kwargs (`max_new_tokens`, `do_sample`) are remapped to mlx_lm conventions. `mlx-community/Qwen3.5-2B-OptiQ-4bit` is registered as the default Mac chat model, and `ChatConfig` / the TUI launcher default to it with `max_tokens=4096`
- **`named-pipes[ardy]` extra** (numpy)

### Improvements

- **Transport robustness** — `TextNamedPipe` now reassembles messages larger than one atomic pipe write (a non-blocking `readline()` can return a torn line while a large payload is still being written) and discards malformed JSON with a logged preview instead of letting a `JSONDecodeError` kill the listener thread. This affects every interface

### Infrastructure / Documentation

- `named_pipes/ardy/README.md` and `HELP.md` document the protocol, wire format, and client/server division of labour
- `src/examples/ardy_stub_server.py` stub for exercising the client without the `ardy` package; `tests/test_ardy_client.py`
- Scratch assets: CoreSkeleton27 and Unity-humanoid joint-hierarchy SVG diagrams, FBX build/verify scripts
- Terminal AppleScripts, Claude Code notification hooks, and Moonshine TTS scratch


## 0.6.0 — 2026-06-22

### New features

- **Per-word forced-alignment timestamps for STT** — set `align=True` (`STTConfig.align`) to attach absolute-epoch word timestamps to `speech` events; backed by a new `ForcedAligner` wrapper around `mlx-audio`'s `Qwen3-ForcedAligner-0.6B-4bit` and a `CoalescingAligner` background worker that re-aligns on word boundaries plus once at `speech_end`
- **Out-of-process aligner** — `SubprocessAligner` runs the forced aligner in a spawned child process, since concurrent Metal use by the decoder and aligner in one process hangs the server
- **`--align` flag for `cpipe --serve stt`**, and an align toggle in the TUI's STT launcher (now defaulting to on)
- **STT model caching across pause/resume** — Voxtral and Silero VAD are now cached on the server and reused across `pause`/`start` instead of reloading from disk; both load eagerly in a background thread at construction (state `loading` until ready), with the forced aligner warmed concurrently
- **STT console clients rewritten** — `Program.cs` (the C# `ToolClient` demo) and `src/examples/stt_client.py` now list/select an input device, stream live transcription with word timings in place, and detect an already-running session (via `get_state`) to attach to it instead of restarting it; Ctrl+C only sends `pause` if the client itself started the session

### Improvements

- Clients only print word-level timestamps once `speech_end` has fired, instead of re-printing the live partial transcript a second time when the (asynchronous, out-of-process) alignment result arrives late
- Added a wall-clock anchor, `abs_start`, and an `on_audio` callback to `stream_transcribe`, needed to compute absolute word timestamps
- Fixed `pre_roll_starts` falling out of lockstep with `pre_roll` in `flush_and_reset`

### Infrastructure / Documentation

- Added design spec and implementation plan docs for STT per-word forced-alignment timestamps
- Made `named_pipes.stt`'s package `__init__` lazy; repaired a stale `STTServer` test for the lazy-start architecture

## 0.5.0 — 2026-06-21

### New features

- **C# `ToolClient`** — .NET client mirroring `tool_client.py`: creates the per-PID downstream FIFO via P/Invoke `mkfifo`, opens both FIFOs `O_RDWR`, and runs a background listener thread; `Program.cs` demo exercises `ping`, `get_state`, `get_description`, and a custom `greet` command
- **Textual TUI (`named_pipes.app`)** — full terminal app with a Tools panel (live state/health polling), a Launcher modal for Chat/TTS/STT with per-backend config forms, a Messenger for sending commands/viewing streamed events and stdout logs, and an Info modal
- **Interface system (`named_pipes.interfaces`)** — `Interface`/`CommandSpec`/`EventSpec`/`ArgSpec` describe each server's commands and events; new `list_interfaces`/`get_interface` built-in commands and an `INTERFACES` registry drive the Messenger's interface-aware command UI (arg defaults, caching, type coercion)
- **`SystemInfo`** — platform-aware system info module, displayed in the TUI
- **Model/backend registry** — unified `Backend` enum and `BackendEntry` registry for selecting platform-specific chat backends and default models from the Launcher
- **STT interface expanded** — `start`/`pause`/`list_devices`/`get_device`/`set_device` commands, with `speech`/`devices`/`device` response/update events, implemented by both the Voxtral-backed `STTServer` (`server.py`) and an alternate Moonshine Voice backend (`server_moonshine.py`); microphone/model loading is now deferred until `start` is received

### Improvements

- Voxtral's `stream_transcribe` gained a `device` parameter, threaded through to `sounddevice.InputStream`, so `set_device` actually selects the input device
- Fixed an event-ordering bug where `state_changed("listening")` was broadcast before `speech_end`, leaving client transcript lines unterminated
- Promoted the STT test client into `src/examples/stt_client.py`: lists/selects an input device interactively before starting transcription, replacing the old producer-only example
- Numerous TUI layout/styling fixes: panel borders and separator junctions, scrollbar suppression on `AutoTextArea`, Commands/stdout panel sizing and padding, stable tool-selection highlighting, `ListView` replacing `DataTable` in the Tools panel

### Infrastructure / Documentation

- Reorganised `named_pipes` into `named_pipes.pipes`, `named_pipes.tools`, and `named_pipes.app` packages; `cpipe` moved into `named_pipes.app.cli`
- `SKILL.md` renamed to `HELP.md` across all tool packages
- Added CC-BY-SA-4.0 copyright headers to all Python files
- Added `moonshine-voice` to the `stt` extras

## 0.4.0 — 2026-04-20

### New features

- **`state_changed` handler in `stt_client`** — `_STTClient` now prints server state transitions (`[state_changed] <state>`) as they arrive
- **`speech_start` / `speech_end` events in `TTSServer`** — server broadcasts these events at the boundaries of each synthesis pass; `tts_client` handles them
- **KokoroPipeline warm-up** — `TTSServer` now pre-warms the Kokoro pipeline during `__init__`, reducing first-synthesis latency

### Improvements

- **`@self.on()` decorator in clients** — `stt_client`, `tts_client`, and `chat_client` all migrated from `on_message` callbacks to the `@self.on()` decorator pattern introduced in `ToolClient`
- **`--verbose` flag forwarding** — `cpipe --serve` now correctly passes the `--verbose` flag through to the server config
- **Error event documentation** — protocol spec now documents the `error` event emitted for unknown commands

## 0.3.1 — 2026-04-19

### New features

- **`cpipe --version`** — prints the installed package version; on editable installs, appends git commit info when not on a tagged commit (e.g. `0.3.0-3-gabcdef`)
- **`get_version()`** — new public helper in `named_pipes.utils` (and re-exported from `named_pipes`) that implements the version-resolution logic above

## 0.3.0 — 2026-04-17

### New features

- **`STTState` enum** — `STTServer` now tracks lifecycle state: `loading` (models loading), `listening` (waiting for speech), `transcribing` (speech detected, decoding tokens), `error`
- **`TTSState` enum** — `TTSServer` now tracks lifecycle state: `loading` (model loading), `idle` (queue empty), `synthesizing` (generating audio for a sentence), `error`
- **`verbose` flag** — `ChatConfig`, `STTConfig`, and `TTSConfig` each gain a `verbose: bool = False` field; when enabled, servers print inference output and progress to stdout

### Improvements

- **Handler refactor** — `ChatServer` and `ToolServer` built-in handlers moved from inline closures to named methods (`_handle_chat`, `_handle_chat_blocking`, `_register_builtin_handlers`), making them independently testable
- **`on_ready` callback** — `stream_transcribe` now accepts an optional `on_ready` callback invoked after both the Voxtral ASR model and Silero VAD finish loading, used by `STTServer` to transition from `loading` to `listening`
- **`state_changed` broadcasts** — all three concrete servers (`chat`, `stt`, `tts`) now broadcast `{"event": "state_changed", "state": "<value>"}` to subscribers on every state transition

### Infrastructure / Documentation

- **Protocol spec** (`named-pipe-tools.md`) — new "Tool State" section documenting the `state_changed` broadcast, base states, and extended states for all three tools
- **Tool READMEs** (`chat`, `stt`, `tts`) — each README now includes a States section describing valid state values and when each occurs

## 0.2.0 — 2026-04-16

### New features

- **`ping` command** — built-in health check on every `ToolServer` server; responds with `"pong"`
- **`status` command** — built-in state query; responds with the server's current `ToolState` value (e.g. `"running"`)
- **`ToolState` enum** — `ToolServer` now tracks its lifecycle state via a `_state` field; base state is `RUNNING`

### Improvements

- `cpipe --list`, `--pid`, `--clear` now filter to `tool-*` pipes only, ignoring unrelated FIFOs under `/tmp`
- `cpipe --pid` prints a progress message before the slow process scan
- `ToolServer` loads `SKILL.md` via the concrete subclass's module file (fixes `cpipe chat help` returning wrong content when launched via `cpipe --serve`)
- Restructured chat and TTS servers into subpackages (`named_pipes/chat/`, `named_pipes/tts/`) matching the STT layout
- Removed `BasicPipeChannel` and legacy example scripts; `cpipe` and docs updated to reflect `ToolServer`-only scope

### Infrastructure / Documentation

- Added `README.md` for chat, STT, and TTS servers covering startup, commands, and `cpipe` examples
- `ping` and `status` documented in protocol spec (`named-pipe-tools.md`), all `SKILL.md` files, and server READMEs
- Fixed CI dependency install (`--no-deps` dropped; now installs via `.[dev]` to include `pydantic`)

## 0.1.2 — 2026-04-16

### New features

- **`STTServer`** — real-time speech-to-text server over a named pipe; captures the default microphone and streams transcribed tokens and VAD lifecycle events (`speech_start`, `speech_end`) to all subscribers
- **Voxtral backend** — Voxtral Mini 4B Realtime (6-bit) vendored under `named_pipes/stt/voxtral/`; switched from Whisper to Voxtral Realtime with progressive token streaming
- **Silero VAD** — replaced RMS silence detection with Silero VAD for more accurate speech onset/end detection
- **STT callbacks** — `on_token`, `on_speech_start`, `on_speech_end` callbacks and a `stop_event` for clean shutdown of the transcription thread
- **`ex_stt_pipe` example** — server and subscriber client demonstrating STT broadcast

### Improvements

- Parallelised STT partial transcriptions via `ThreadPoolExecutor`
- `STT` optional dependency group added to `pyproject.toml`

### Infrastructure

- Switched CI from pip to `uv`; fixed mlx test skipping on Linux, ruff invocation via `uvx`, and vllm resolution in the pytest step

### Documentation

- Rewrote `README.md` following a highlights-first structure; moved detailed architecture, API reference, and design rationale into a new `DOCS.md`
- Added `SKILL.md` files for the chat and TTS servers (loaded from the caller's directory)

## 0.1.1 — 2026-04-12

### New features

- **`cpipe` CLI** — command-line tool for discovering, inspecting, and sending commands to named-pipe servers (`--list`, `--pid`, `--clear` flags)
- **`TTSServer`** — real-time text-to-speech server over a named pipe, supporting mlx-audio (macOS) and vllm-omni (Linux)
- **`ChatServer`** — LLM chat server with streaming inference via `TextIteratorStreamer`; LLM tokens stream directly to a TTS server in real time
- **`ToolServer`** — named-pipe server variant for tool-calling workflows
- **Sender-targeted routing** — PID is threaded through all pipe classes (`TextNamedPipe`, `DataNamedPipe`, `BasicPipeChannel`, `ChatServer`) so handlers can route replies back to a specific client
- **Pipe scanning** — fast `O_WRONLY` probe + `lsof`-based PID lookup to detect and clear orphaned pipes under `/tmp`
- **Streaming timeout fix** — response timeout is suspended once streaming begins so long LLM outputs don't time out mid-stream

### Improvements

- Refactored `PipeChannel` into `TextNamedPipe` / `DataNamedPipe` hierarchy with cleaner multiple-inheritance support
- Idempotent `close()` guards and destructor to prevent double-close errors
- Skill/help text auto-loaded from `SKILL.md` in the caller's directory
- `subscribe` / `unsubscribe` added to `BasicPipeChannel`

### Infrastructure

- GitHub Actions workflows for Ruff lint, CSharpier format, and Python tests
- PyPI publish workflow via OIDC trusted publisher (triggers on GitHub release)

## 0.1.0 — initial release

- Four-pipe IPC protocol (`cmd-upstream`, `cmd-downstream`, `data-upstream`, `data-downstream`)
- `BasicPipeChannel` with decorator-based command handlers (`@ch.handler("CMD")`)
- C# `PipeChannel` client with background listener threads and `MessageReceived` / `DataReceived` events
- `PING`, `GREET`, `TIME`, `ECHO`, `SEND_BYTES`, `QUIT` built-in commands
- `psutil`-based `get_pids_for_pipe()` utility
