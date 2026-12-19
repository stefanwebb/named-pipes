# named_pipes.amt

Automatic music transcription server over named pipes. Clients queue audio files by absolute path; the server transcribes them one at a time, streams each job's tracks and notes to the client that sent it, and writes a MIDI file.

Pipe: `/tmp/tool-amt`

## Classes

### `AMTServer`

`ModelServer` subclass. Implements the `jobs` and `AMT` interfaces on top of the base `ToolServer` commands. The queue is the shared `JobQueue` (`named_pipes.tools.jobs`), `server.jobs`; the server adds checking `transcribe`, running the backend, writing the MIDI file and checking and slicing `tracks` and `notes`.

**Supported commands**

| Command | Description |
|---|---|
| `transcribe` | Queue an audio file — answered at once with `job_queued`, then `job_started`, `progress`, `tracks`, `notes`, `job_done` (`files.midi`, `result.n_notes`) |
| `cancel` | Cancel any queued or running job, from any client — `cancelled` is the job's last event, for the canceller and the job's sender alike |
| `list_jobs` | Every queued and running job, in queue order, then the last 100 finished jobs, newest first |
| `get_job` | One queued, running or remembered finished job: its state, progress, files, result or error |
| `list_components` | The backends, with their licence, runtime and capabilities |

One `ModelWorker` thread loads the model (after checking that `mido` is installed) and runs every job, in the order they arrive. A job sent while the model loads waits for it.

```
LOADING → IDLE ⇄ TRANSCRIBING
        → ERROR
```

If the model cannot be loaded, the server prints the reason, goes to `ERROR` and stops; `load_error` holds the reason, and `cpipe --serve amt` exits with status 1.

Each job has a lock that is held while its events are sent and while it is cancelled, so nothing follows `cancelled`. Jobs outlive their client: when the client that sent a job unsubscribes or its pipe is gone, the job's events are skipped and the job runs on to the end and writes its file. Only `cancel` or stopping the server ends a job early; `close()` quietly cancels every queued and running job so that it stops promptly. Finished jobs live in memory only (the last 100), so a result can be found later with `list_jobs` or `get_job` until the server restarts.

---

### `AMTConfig`

| Field | Type | Default | Description |
|---|---|---|---|
| `name` | `str` | `"amt"` | Tool name; the pipe is `/tmp/tool-{name}` |
| `backend` | `str` | `"dettato"` | Transcription backend (see `backends.BACKENDS`) |
| `model` | `str \| None` | `None` | Model id; `None` for the backend's default |
| `backend_kwargs` | `dict` | `{}` | Options for the backend |
| `out_dir` | `str \| None` | `None` | Absolute folder for MIDI files; `None` for `tool-{name}.out/<job_id>/` beside the pipe (`paths.job_output_dir`), in `/tmp` by default: set it for anything worth keeping |
| `max_active_per_pid` | `int \| None` | `None` | Most queued and running jobs one client pid may have; a `transcribe` over it is refused with `error`. `None`: no limit. The pid is what the client claims, so this stops a careless client, not a hostile one |
| `description` | `str` | `"🎼 Audio-to-MIDI transcription server over a named pipe."` | Returned by `get_description` |
| `help_text` | `str \| None` | `None` | Overrides `HELP.md` for `get_help` |
| `verbose` | `bool` | `True` | Log commands and events to stdout |

An unknown `backend`, a relative `out_dir` or a `max_active_per_pid` below 1 fails validation.

---

### Backends (`backends.py`)

A backend subclasses `AMTBackend`: constructed with `(model, options)`, it declares its `Capabilities` (`velocity`, `multitrack`, `drums`, `confidence`, `instrument_hint`, `progressive`), `license`, `runtime`, `description`, `default_model` and `instruments`, and implements `load()` and `transcribe(path, options, ctx)`. It sends results only through the `JobContext`: `started`, `progress`, `tracks` and `notes`, checking `ctx.cancel_event` between steps. The server checks what it sends, nulls the fields it lacks, slices big batches and writes the MIDI file with the shared `midi.write_midi`.

`DettatoBackend` (`dettato`, the default; Apache-2.0) runs [Dettato](https://pypi.org/project/dettato/) on PyTorch, installed with `pip install "named-pipes[amt]"`. `load()` imports `dettato` and `torch` (a missing one gives the install hint) and calls `Dettato.from_pretrained(device)` once. The weights (about 112 MB) download from the Hugging Face Hub on the first start while the server is `LOADING`; `DETTATO_WEIGHTS` loads them from disk. The device is `backend_kwargs["device"]`, else MPS, then CUDA, then CPU (`pick_device`), and the loaded backend's `runtime` becomes `torch/<device>`, which `list_components` reports. It gives one named track per instrument with its program, a drum track and velocities; it gives no confidence, takes no instrument hint (`instruments` is ignored with a warning) and is not progressive: all notes come in one batch after the model call, and a cancel takes effect only when that call returns. Drums need audio recorded at 40 kHz or more. No tracks (silence) gives one empty `Piano` track.

`StubBackend` (`stub`) returns a fixed 4 s piece (piano and drums, eight notes) for any file without reading it, for tests and client development (`cpipe --serve amt --amt-backend stub`). Options: `step_delay_s`, `fail_load` and `capabilities`.

## Launching

### From Python

```python
from named_pipes.amt import AMTConfig, AMTServer

with AMTServer(AMTConfig(out_dir="/abs/midi")) as server:
    server.listen().wait()  # blocks until `stop`
```

### From the CLI

```bash
pip install "named-pipes[amt]"
cpipe --serve amt
cpipe amt transcribe -j '{"path": "/abs/song.wav"}'
```

`cpipe amt transcribe` waits until the job ends and prints the `job_done` payload (`job_id`, `files`, `result`, `seconds`, `rtf`) as one JSON line, or the job's `error` or `cancelled`. `-t` limits only the wait for `job_queued`; `-v` shows the job's other events on stderr, without the note rows. The job outlives `cpipe`: `--no-wait` returns at once and the file is still written, and Ctrl-C prints the job's id and the `cpipe amt cancel -j '{"job_id": "…"}'` command that stops it. `cpipe amt list_jobs` and `cpipe amt get_job -j '{"job_id": "…"}'` find the result later. With `--no-subscribe` the job's events can't reach `cpipe`.

### Via `launch.py`

`named_pipes.amt.launch` reads a JSON-serialised `AMTConfig` from `argv[1]`.

## Wire Example

```
→ {"pid": 1234, "cmd": "transcribe", "path": "/abs/song.wav", "req_id": 1}
← {"event": "job_queued", "job_id": "9f…", "position": 0, "warnings": [], "req_id": 1}
← {"event": "job_started", "job_id": "9f…", "backend": "stub", "duration_s": 4.0, "req_id": 1}
← {"event": "progress", "job_id": "9f…", "stage": "transcribing", "done_s": 0.0, "total_s": 4.0, "req_id": 1}
← {"event": "tracks", "job_id": "9f…", "tracks": [{"id": 0, "name": "Piano", "program": 0, "is_drum": false}, …], "req_id": 1}
← {"event": "notes", "job_id": "9f…", "t0": 0.0, "t1": 2.0, "columns": ["onset", "offset", "pitch", "velocity", "track", "conf"], "rows": [[0.0, 0.1, 36, 100, 1, 0.9], …], "req_id": 1}
← …
← {"event": "job_done", "job_id": "9f…", "files": {"midi": "/tmp/tool-amt.out/9f…/song.mid"}, "result": {"n_notes": 8}, "seconds": 0.01, "rtf": 0.0025, "req_id": 1}
```
