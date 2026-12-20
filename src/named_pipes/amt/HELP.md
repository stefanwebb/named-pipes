# amt — audio-to-MIDI transcription over a named pipe

Turns audio files into MIDI files. A client sends the absolute path of an audio file; the server queues a job, answers at once, then sends the job's progress, tracks and notes to that client alone, writes a `.mid` file and says where. Jobs run one at a time, in the order they arrive, on the thread that loaded the model. `get_config` reports the backend.

The queue is the shared `jobs` interface (`cancel`, `list_jobs`, `get_job` and the job events). A job keeps running when the client that sent it leaves: only `cancel`, from any client, or stopping the server ends it early. A client that comes back, or any other, finds the result with `list_jobs` and `get_job`; the last 100 finished jobs are remembered until the server stops.

Pipe: `/tmp/tool-amt`

## Built-in commands

| Command | Request | Response event |
|---|---|---|
| `subscribe` | `{"pid": <int>, "cmd": "subscribe"}` | `{"event": "subscribed"}` |
| `unsubscribe` | `{"pid": <int>, "cmd": "unsubscribe"}` | *(none)*; the client's jobs run on, and their events are no longer sent |
| `ping` | `{"pid": <int>, "cmd": "ping"}` | `{"event": "pong"}` |
| `get_state` | `{"pid": <int>, "cmd": "get_state"}` | `{"event": "state", "state": "<value>"}` — `loading`, `idle`, `transcribing` or `error` |
| `list_interfaces` | `{"pid": <int>, "cmd": "list_interfaces"}` | `{"event": "interfaces", "interfaces": ["base", "jobs", "models", "amt"]}` |
| `get_interface` | `{"pid": <int>, "cmd": "get_interface", "name": "amt"}` | `{"event": "interface", "interface": {...}}` |
| `get_description` | `{"pid": <int>, "cmd": "get_description"}` | `{"event": "description", "description": "<one-line description>"}` |
| `get_help` | `{"pid": <int>, "cmd": "get_help"}` | `{"event": "help", "help": "<this text>"}` |
| `get_config` | `{"pid": <int>, "cmd": "get_config"}` | `{"event": "config", "backend": ..., "model": ..., "backend_kwargs": ..., "out_dir": ..., "max_active_per_pid": ..., "registry": ...}` |
| `stop` | `{"pid": <int>, "cmd": "stop"}` | `{"event": "state_changed", "state": "stopping"}` broadcast to all subscribers, then server exits |

## AMT commands

### `transcribe` — queue an audio file

```json
{"pid": 12345, "cmd": "transcribe", "path": "/abs/song.wav", "out_dir": "/abs/midi", "instruments": ["piano"]}
```

- `path` (required): the audio file's **absolute** path. The server's working directory is not the client's, so a relative path is refused, never resolved.
- `out_dir` (optional): an absolute folder for the MIDI file.
- `instruments` (optional): instruments expected in the piece, from the backend's list (`list_components`). A backend that takes no hint ignores them and says so in `warnings`. An empty list is the same as none.

Answered at once:

```json
{"event": "job_queued", "job_id": "<hex>", "position": 0, "warnings": []}
```

`position` is the number of jobs ahead of this one, the running job included. A job sent while the model loads is queued behind the load.

A request that cannot be served gets `{"event": "error", "message": "..."}` with no `job_id`, and no job is made: the model failed to load; `path` is not absolute, not a file or not readable; `out_dir` is not absolute; `instruments` is not a list of strings or names an instrument the backend does not know; the output file already exists or another queued or running job will write it; or this client already has the limit of queued or running jobs (`max_active_per_pid`, unset by default: no limit). The limit counts jobs by the `pid` a client sends, which it chooses itself, so it stops a careless client, not a hostile one.

### `list_components` — the backends

```json
{"event": "components", "components": {"backend": {"stub": {"description": "...", "license": "Apache-2.0", "runtime": "python", "default_model": null, "capabilities": {"velocity": true, "multitrack": true, "drums": true, "confidence": true, "instrument_hint": true, "progressive": true}, "instruments": ["piano", "bass", "guitar", "drums", "vocals"]}}}}
```

`instruments` is `null` for a backend that takes no instrument hint.

## Job commands (the `jobs` interface)

### `cancel` — cancel any job

```json
{"pid": 12345, "cmd": "cancel", "job_id": "<hex>"}
```

Any client may cancel any queued or running job. The canceller is answered with `{"event": "cancelled", "job_id": "<hex>"}`. If another client sent the job and is still connected, it gets `cancelled` too, with its `transcribe` request's `req_id`. That is the job's last event: a queued job never starts, and a running one stops, sends nothing more and leaves no file. A job that is not queued or running (unknown or finished) gets `{"event": "error", "message": "no queued or running job '<hex>'"}`.

### `list_jobs` — the queue and the finished jobs

```json
{"event": "jobs", "jobs": [{"job_id": "<hex>", "pid": 12345, "path": "/abs/song.wav", "state": "running", "position": 0, "stage": "transcribing", "done_s": 2.0, "total_s": 4.0, "files": null, "result": null, "message": null}]}
```

Every queued and running job, of every client, in queue order (the running one first), then the remembered finished jobs, newest first.

### `get_job` — one job

```json
{"pid": 12345, "cmd": "get_job", "job_id": "<hex>"}
```

Answered with `{"event": "job", ...}` and the same fields as a `list_jobs` entry, or `{"event": "error", "message": "no job '<hex>'"}` for a job it does not know. Every field is always there:

- `job_id`, `pid` (the client that sent it), `path` (the input) and `state`: `queued`, `running`, `done`, `failed` or `cancelled`.
- `position`: the index in the queue; `null` once finished.
- `stage`, `done_s`, `total_s`: from the latest `progress`; `null` before it.
- `files`, `result`: as in `job_done`, for a `done` job; otherwise `null`.
- `message`: why a `failed` job failed; otherwise `null`.

Finished jobs are kept in memory only: the last 100 are remembered, and all are forgotten when the server stops. The files they wrote stay.

## Job events

Sent only to the client that sent the job, each with its `job_id` and the request's `req_id` if it had one, in this order. If that client has gone, they are skipped and the job runs on.

| Event | Fields | When |
|---|---|---|
| `job_started` | `job_id`, `backend`, `duration_s` (`null` if unknown) | The job begins |
| `progress` | `job_id`, `stage` (always `transcribing`), `done_s`, `total_s` (`null` if unknown) | At the start (`done_s: 0`), as the backend goes, and at the end (`done_s` = `total_s`) |
| `tracks` | `job_id`, `tracks: [{id, name, program, is_drum}]` | Once, before any notes |
| `notes` | `job_id`, `t0`, `t1`, `columns`, `rows` | One or more, in time order; `progress` may come in between |
| `job_done` | `job_id`, `files: {midi}`, `result: {n_notes}`, `seconds`, `rtf` | The MIDI file is written |

A job that fails after it was queued (the backend raised or sent something unusable, the file appeared meanwhile, an I/O error) ends with `{"event": "error", "job_id": "<hex>", "message": "..."}` instead of `job_done`, and leaves no file. The next job runs as usual.

### `notes`

```json
{"event": "notes", "job_id": "<hex>", "t0": 0.0, "t1": 2.0, "columns": ["onset", "offset", "pitch", "velocity", "track", "conf"], "rows": [[0.0, 0.5, 60, 90, 0, 0.9]]}
```

- `columns` is always `["onset", "offset", "pitch", "velocity", "track", "conf"]`; each row lists one note's values in that order. Times are in seconds, `pitch` is a MIDI note number and `track` is an id from `tracks`.
- `velocity` is `null` when the backend gives no velocities, and `conf` is `null` when it gives no confidence.
- Every row's onset is within `[t0, t1]`, **both ends included**.
- A batch of more than 1000 notes is split into events of at most 1000 rows, sorted by onset. The first event keeps the batch's `t0`, each later one starts at its first onset, and each ends where the next one starts (the last at the batch's `t1`).

### `job_done`

```json
{"event": "job_done", "job_id": "<hex>", "files": {"midi": "/tmp/tool-amt.out/<hex>/song.mid"}, "result": {"n_notes": 8}, "seconds": 0.01, "rtf": 0.0025}
```

- `files.midi`: the MIDI file's absolute path.
- `result.n_notes`: how many notes it holds.
- `seconds`: wall time from the start of the job to the file being written.
- `rtf`: `seconds / duration_s`, or `null` if the duration is unknown.

## Where the MIDI file goes

The folder is the request's `out_dir`, else the server's `AMTConfig.out_dir`, else `<pipe dir>/tool-<name>.out/<job_id>/` (`/tmp/tool-amt.out/<job_id>/` by default). That default sits beside the pipes in `/tmp`, which the system may clear, so give `out_dir` for anything worth keeping. The file is the input's name with `.mid` (`/a/song.mp3` → `song.mid`). The folder is made when the job writes its file. An existing file is never overwritten.

The file is type 1, with one MIDI track per transcribed track, each named and with its program. Times use 480 ticks per beat at 120 bpm (MIDI's default tempo, so no tempo message). Drums are on MIDI channel 10; the other tracks take channels 1, 2, 3, … in order, skipping 10. A note without a velocity is written at 80.

## Backends

### `dettato`

The default: [Dettato](https://pypi.org/project/dettato/), a multi-instrument transcription model (Apache-2.0, about 28M parameters, PyTorch). Install it with `pip install "named-pipes[amt]"`, which brings PyTorch. Its weights (about 112 MB) download from the Hugging Face Hub on the first start, and the server stays `loading` until they are in; set the `DETTATO_WEIGHTS` environment variable to a folder to load them from disk instead. `model` must be `kobimusic/dettato` (or unset).

- Device: `backend_kwargs.device` (e.g. `{"device": "cpu"}`), else MPS, then CUDA, then CPU. `list_components` reports the runtime as `torch/<device>` once the model is loaded (`torch` before).
- What it gives: one track per instrument, each with its name and General MIDI program, plus a `Drums` track (`is_drum: true`), and a velocity for every note. A recording with no notes gives one empty `Piano` track.
- What it leaves out: no confidence (`conf` is `null`); no instrument hint, so `instruments` is ignored with a warning in `job_queued`; no progressive notes, so every note arrives in one `notes` batch once the model has finished; a `cancel` takes effect only when the model call returns.
- Drums are transcribed only from audio recorded at 40 kHz or more.

### `muscriptor`

[MuScriptor](https://pypi.org/project/muscriptor/), by Kyutai and Mirelo: a multi-instrument transcription model on PyTorch that can be told which instruments to expect, and sends notes as it goes. Start it with `cpipe --serve amt --amt-backend muscriptor`.

- **Licence**: the code is MIT, but the weights are **CC BY-NC 4.0**: non-commercial use only, and only on audio you have the rights to. This is why it is not the default and not in the `amt` or `all` extras.
- **Install**: `pip install "named-pipes[muscriptor]"`, which brings PyTorch.
- **Hugging Face login**: the weights are gated. Run `hf auth login` (or set `HF_TOKEN`), and accept the terms on the model page of the size you use, e.g. https://huggingface.co/MuScriptor/muscriptor-medium. The weights then download on the first start, and the server stays `loading` until they are in. Without the login the load fails with a message saying so.
- **Sizes**: `model` is `small` (103M parameters), `medium` (307M, the default) or `large` (1.4B). Any other value is refused when the config is checked. `large` may not fit beside other model servers on a 16 GB Mac.
- **Device**: `backend_kwargs.device` (e.g. `{"device": "cpu"}`), else MPS, then CUDA, then CPU. `list_components` reports the runtime as `torch/<device>` once loaded. If PyTorch can't run one of MuScriptor's operations on MPS, the load or the job fails with a message saying to set `{"device": "cpu"}`; it never falls back to the CPU by itself, which would hide a much slower run.
- **Instrument hint**: `instruments` takes MuScriptor's own class names, such as `acoustic_piano`, `electric_bass` or `drums`; `list_components` lists all 35. With a hint, the model transcribes only those instruments, and the job has one track per name. Without one, the model decides, and `tracks` lists every class (most of them empty). Each class has a fixed track id and a General MIDI program; `drums` is `is_drum: true`, on channel 10.
- **Progressive notes**: the model works through the audio about 5 s at a time, and each chunk's notes are sent as soon as it is done, with `progress` after them. A note still sounding at the end of a chunk holds back the notes from its onset on until it ends. A `cancel` takes effect within about one chunk.
- **What it leaves out**: no velocities, so `velocity` is `null` and the MIDI file writes every note at 80; no confidence, so `conf` is `null`.

### `stub`

For tests and for building clients without a model: `cpipe --serve amt --amt-backend stub`. It never opens the input: for any file it returns the same 4-second piece, a piano track (`Piano`, id 0) and a drum track (`Drums`, id 1) with eight notes in two batches (0–2 s and 2–4 s). It declares every capability and accepts the hints `piano`, `bass`, `guitar`, `drums` and `vocals` (and ignores them). Options, in `AMTConfig.backend_kwargs`:

- `step_delay_s` (default 0): seconds to wait between steps, to watch a job run or cancel it.
- `fail_load`: a message; the load then fails with it.
- `capabilities`: overrides, e.g. `{"velocity": false}` or `{"instrument_hint": false}`.

## The model registry

The server loads only the models the model registry lists (`cpipe --models amt`). A config that names anything else is refused when the server starts, unless it sets `allow_unvetted` (`cpipe --serve amt --allow-unvetted`). A listed model is downloaded at the revision the registry pins.

| Command | Request | Response event |
|---|---|---|
| `list_models` | `{"pid": <int>, "cmd": "list_models"}` | `{"event": "models", "models": [{"slot", "alias", "model", "source", "revision", "license", "status", ...}], "current": "dettato"}` |

`status` is `vetted` (the vetting suite ran on the pinned revision), `experimental` (listed, not vetted; loads with a warning), `builtin` (no weights) or `deprecated`. `get_config` reports the same for what is loaded, as `registry`: `{"<slot>": {"alias", "status", "revision"}}`, with `"status": "unlisted"` for a model loaded with `allow_unvetted`.
