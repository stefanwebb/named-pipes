---
name: cpipe
description: Drive the local named-pipe model servers with the cpipe command line - find, start and stop servers and send them commands. Covers transcribing audio and video files to captions (SRT, VTT, Premiere) with speaker labels, timing an existing script against a recording, audio-to-MIDI, text-to-speech, live microphone speech-to-text, and the local LLM. Use when asked to transcribe or caption a file, turn audio into MIDI, speak text aloud, query the local LLM, or see which tool servers are running.
allowed-tools: [Bash, Read]
---

# cpipe

`cpipe` sends one command to a named-pipe tool server and prints the answer, like curl for pipes. Each server is a separate process that holds one model and listens on `/tmp/tool-<name>`.

## Read only the file the task needs

This file covers what every server shares. Each task area has its own file beside this one. Read the one for the task before sending commands, and leave the others unread.

| Task | Read |
|---|---|
| Transcribe or caption an audio or video file, label speakers, correct a transcript, time a script you already have | [stt-batch.md](stt-batch.md) |
| Turn an audio file into MIDI | [amt.md](amt.md) |
| Cancel a job, list the queue, find a finished job's result | [jobs.md](jobs.md) |
| Speak text aloud, change or clone a voice | [tts.md](tts.md) |
| Transcribe the microphone live | [stt.md](stt.md) |
| Ask the local LLM | [chat.md](chat.md) |
| Motion models (`motion`, `ardy`) | [motion.md](motion.md) |
| Start a server with other settings, install its packages, fix a server that will not start or answer | [servers.md](servers.md) |

For a server not listed here, `cpipe <tool> get_description` says when to use it and `cpipe <tool> get_help` prints its full command reference.

## Running cpipe

Call `cpipe` directly when it is on `PATH`. In a checkout of the named-pipes repository, `uv run cpipe ...` runs the checkout's own version with its packages.

## Find servers

```bash
cpipe --list          # tool pipes in the pipe folder (fast)
cpipe --pid           # the same, with the PIDs that hold each pipe open (slow)
cpipe --clear         # delete pipes left behind by a crashed server
cpipe --models        # what each server may load: vetted or not, installed or not, pinned revision
cpipe --installed     # only the models already on this machine, with their size and location
```

Each takes an optional folder, e.g. `cpipe --list /var/tmp`.

## Send a command

```bash
cpipe <tool> <cmd>                    # cpipe chat ping
cpipe <tool> <cmd> -j '<json object>' # named fields, merged into the request
cpipe <tool> <cmd> "<data>"           # one value, sent as the "data" field (-d works too)
```

`<tool>` is a bare name (`stt-batch` means `/tmp/tool-stt-batch`) or a pipe path. Most commands take named fields, so they need `-j`. Only a command documented as taking `data` (such as `tts speak`) takes the positional form.

Every server answers these:

```bash
cpipe <tool> ping                 # pong
cpipe <tool> get_state            # loading, idle, error, ... (each server has its own busy states)
cpipe <tool> get_description      # one line: when to use the tool
cpipe <tool> get_help             # the full reference: every command, field and event
cpipe <tool> get_config           # the running configuration (backend, model, ...)
cpipe <tool> list_interfaces      # e.g. ["base", "jobs", "models", "stt-batch"]
cpipe <tool> list_models          # model servers: the models it may load, and the ones loaded
cpipe <tool> get_interface -j '{"name": "stt-batch"}'   # machine-readable schema
cpipe <tool> stop                 # shut the server down
```

## What cpipe prints

| Answer | Printed |
|---|---|
| No fields | The event's name, e.g. `pong` |
| One field | The value alone: text as it is, anything else as JSON (`["base", "chat"]`, `true`, `null`) |
| Several fields | A JSON object |
| A stream (`chat`) | The chunks as they arrive, then a newline |
| A job (`transcribe`, `align`) | Nothing until the job ends, then its last event as JSON. See [jobs.md](jobs.md) |

The exit status is 0 when the command was answered. It is 1 when the server refused the command, a job failed or was cancelled, the pipe was not found, or nothing answered in time. The server's message is printed on stdout in each case.

## Flags

| Flag | Effect |
|---|---|
| `-t SECS` | How long to wait for the answer (default 5). For a job, it bounds only the wait for the job to be queued |
| `-n` | Send and return without waiting for an answer |
| `-v` | Show what is sent and, for a job, its progress events, on stderr |
| `--no-subscribe` | Skip the subscribe handshake (no answers can arrive) |

## Start and stop a server

```bash
cpipe --serve chat|tts|stt|amt|stt-batch
```

A server blocks its terminal, so start it in the background and keep its log:

```bash
cpipe --serve stt-batch > /tmp/stt-batch.log 2>&1 &
```

- The model loads after the pipe appears. Poll `cpipe <tool> get_state` until it leaves `loading`. If the load fails, the server stops and its pipe disappears; the log says why.
- One server per name: starting a name that is already served is refused.
- A server loads only models the model registry lists. `cpipe --models [server]` prints them with their status (`vetted`, `experimental`, `builtin`); prefer a vetted one, and one that `cpipe --installed` shows, since anything else is downloaded first (often gigabytes). See [servers.md](servers.md) for a model that is not listed.
- Each server holds a model in memory. Start only the ones the task needs, one at a time, and stop the ones you started with `cpipe <tool> stop`.
- `cpipe` with no arguments opens an interactive dashboard. Do not run it from a non-interactive shell.

Settings, packages and troubleshooting are in [servers.md](servers.md).
