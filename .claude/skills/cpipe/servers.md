# Starting, configuring and fixing servers

## Two ways to start a server

`cpipe --serve` starts a server with its defaults and a few flags:

| Server | Flags |
|---|---|
| `chat` | `--chat-json JSON` (any `ChatConfig` field) |
| `tts` | `--tts-model MODEL`, `--tts-voice VOICE`, `--isolate` (model in a child process), `--no-speakers` |
| `stt` | `--asr`, `--vad`, `--turn`, `--denoiser`, `--isolator`, `--aec`, `--align`, `--aligner NAME`, `--stt-json JSON` (any `STTConfig` field) |
| `amt` | `--amt-backend NAME` (`dettato`, `muscriptor`, `stub`) |
| `stt-batch` | `--stt-batch-model NAME` (a name from `cpipe --models stt-batch`), `--stt-batch-backend NAME` (`parakeet`, `mlx_audio`, `stub`), `--stt-batch-json JSON` (any `STTBatchConfig` field) |

Add `-v` to log every command and event the server handles.

## Which models a server loads

Each server loads only what the model registry lists for it, at a pinned revision:

```bash
cpipe --models                 # every server
cpipe --models stt-batch       # one server: chat, tts, stt, stt-batch, amt or ardy
cpipe --installed              # only what is already on this machine, with sizes
```

In `cpipe --models`, the `INSTALLED` column says whether the pinned weights are on disk: `yes`, `no`, `other rev` (cached at another revision, so the pinned one is downloaded first), `?` (cannot tell) or `-` (no weights). A model that is not installed downloads when its server first starts, which can take minutes and gigabytes: tell the user before starting one.

| Status | Meaning |
|---|---|
| `vetted` | Tested on this exact revision by the vetting suite. Prefer these |
| `experimental` | Listed but not vetted. Loads, with a warning in the log |
| `builtin` | No weights: a stub or plain signal processing |

A model that is not listed is refused when the server starts. Do not work around that on your own: tell the user, since loading an unvetted model is their decision. If they want it, add `--allow-unvetted` to `cpipe --serve`, or `"allow_unvetted": true` to a launch config. The chat server is the exception and takes any model.

For any setting without a flag, start the server from its whole config as JSON. The argument is required, so pass `'{}'` for the defaults:

```bash
python -m named_pipes.stt_batch.launch '{"aligner": "ctc-en", "out_dir": "/abs/captions"}'
python -m named_pipes.amt.launch '{"backend": "muscriptor", "model": "small"}'
python -m named_pipes.tts.launch '{"model": "kokoro", "speed": 1.1}'
```

The module is `named_pipes.<server>.launch`, with `stt_batch` for `stt-batch`. Every config has a `name` field: give it to run a second server of the same kind under another name (`{"name": "stt-batch-2"}` listens on `/tmp/tool-stt-batch-2`). `cpipe <tool> get_config` shows what a running server uses.

`ardy` and `motion` start only this way; see [motion.md](motion.md).

## Packages

A server whose packages are missing names the extra to install and does not start.

| Server | Install |
|---|---|
| `chat` | `pip install "named-pipes[llm]"` |
| `tts` | `pip install "named-pipes[tts]"` (`[pocket]` for the Pocket TTS model) |
| `stt` | `pip install "named-pipes[stt]"` (`[align]` for the `ctc-en` and `mms` aligners) |
| `stt-batch` | `pip install "named-pipes[stt-batch]"`, plus `ffmpeg`; `[diarize]` for speaker labels |
| `amt` | `pip install "named-pipes[amt]"`; `[muscriptor]` for the MuScriptor backend |

In a checkout, use `pip install -e ".[<extra>]"`, or `uv run --extra <extra> cpipe ...`. `uv run` alone installs the `llm`, `tts` and `stt` extras and the test tools, not the `amt`, `stt-batch` or `diarize` extras.

## Lifecycle

- Start in the background and keep the log: `cpipe --serve tts > /tmp/tts.log 2>&1 &`.
- The pipe appears first, then the model loads. `get_state` reports `loading` until it is ready (`idle`, or `ready` for `stt`).
- If the model fails to load, the server stops, its pipe disappears and the log says why. The `stt` server instead stays up in state `error`, because `set_pipeline` can give it other components.
- Stop with `cpipe <tool> stop`. `kill <pid>` (SIGTERM) does the same and removes the pipes. Avoid `kill -9`, which leaves them behind.
- Stop only servers you started. `cpipe --pid` shows which process holds each pipe.
- Each server holds a model in memory. On a 16 GB machine, start them one at a time and only the ones needed.

## A private pipe folder

Pipes, locks and default output folders live in `/tmp`. Set `NAMED_PIPES_DIR` to move them, for a test that must not touch the servers already running. The server and every `cpipe` call need the same value:

```bash
export NAMED_PIPES_DIR=/abs/scratch/pipes
mkdir -p "$NAMED_PIPES_DIR"
cpipe --serve stt-batch --stt-batch-backend stub > /abs/scratch/server.log 2>&1 &
cpipe stt-batch ping
```

## When something goes wrong

| What you see | Cause and fix |
|---|---|
| `cpipe: pipe not found: /tmp/tool-<name>` | No server of that name is running. Start it, or check `cpipe --list` for the name in use |
| `cpipe: timed out waiting for subscribe acknowledgement` | The pipe was left by a server that crashed. `cpipe --clear`, then start the server again |
| `cpipe: timed out waiting for response` | The server is busy or the command is slow. Raise `-t`; check `get_state` |
| `The <kind> server needs the '<module>' module` | Install the extra the message names |
| `'<name>' is not a model the model registry lists for the <kind> server` | The model is not in the registry. Pick one from `cpipe --models <kind>`, or ask the user about `--allow-unvetted` |
| The server refuses to start because the name is taken | One is already running. Use it, or stop it first |
| The pipe disappears soon after starting, or `stt` reports state `error` | The model failed to load. Read the server's log, fix the cause, restart |
| A message is printed and the exit status is 1 | The server refused the command, or the job failed or was cancelled. The message says why |
| `unknown command '<cmd>'` | The server has no such command. `cpipe <tool> get_help` lists them |
