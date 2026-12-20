# amt: audio to MIDI

The `amt` server transcribes an audio file into a `.mid` file, one MIDI track per instrument.

Full reference, every field and event: `cpipe amt get_help`.

## Start the server

```bash
cpipe --serve amt > /tmp/amt.log 2>&1 &                        # Dettato, the default
cpipe --serve amt --amt-backend muscriptor > /tmp/amt.log 2>&1 &
cpipe --serve amt --amt-backend stub > /tmp/amt.log 2>&1 &     # no model, fixed 8-note answer
cpipe amt get_state                                            # loading, then idle
```

| Backend | Install | Notes |
|---|---|---|
| `dettato` (default) | `pip install "named-pipes[amt]"` | Apache-2.0. Tracks per instrument plus drums, with velocities. All notes arrive at the end. Drums only from audio recorded at 40 kHz or more. Weights (about 112 MB) download on the first start |
| `muscriptor` | `pip install "named-pipes[muscriptor]"` | Weights are CC BY-NC 4.0: non-commercial use only. Gated: run `hf auth login` and accept the terms on the model page. Takes an instrument hint and sends notes as it goes. No velocities |
| `stub` | `pip install mido` | For testing a workflow. Never opens the input |

A job sent while the model loads is queued behind the load.

## Transcribe a file

```bash
cpipe amt transcribe -j '{"path": "/abs/song.wav", "out_dir": "/abs/midi"}'
```

| Field | Meaning |
|---|---|
| `path` (required) | The audio file's absolute path. A relative path is refused |
| `out_dir` | An absolute folder for the MIDI file. Without it the file goes under `/tmp/tool-amt.out/<job_id>/`, which the system may clear, so give it for anything worth keeping |
| `instruments` | Instruments to expect, from the backend's own list (`cpipe amt list_components`). Only `muscriptor` uses it, with names such as `acoustic_piano`, `electric_bass`, `drums`. Dettato ignores it, with a warning |

`cpipe` waits for the job, then prints its last event:

```json
{"job_id": "<hex>", "files": {"midi": "/abs/midi/song.mid"}, "result": {"n_notes": 812}, "seconds": 3.1, "rtf": 0.02}
```

- `files.midi` is the MIDI file's absolute path, named after the input (`song.wav` gives `song.mid`).
- A job that fails prints `{"job_id": ..., "message": ...}`, leaves no file and exits with status 1.
- A refused request prints only the message, makes no job and exits with status 1.
- An existing file is never overwritten: the request is refused. Use another `out_dir`.
- Add `-v` to watch `progress`, `tracks` and `notes` events on stderr (note rows are shown as a count).

## The MIDI file

Type 1, 480 ticks per beat at 120 bpm, one named track per instrument with its General MIDI program. Drums are on channel 10. A note without a velocity is written at 80. No sheet music is produced.

## Jobs

`transcribe` is a job: it queues, runs one at a time, and keeps running if `cpipe` exits. To cancel one, list the queue or fetch a result later, see [jobs.md](jobs.md).

## Settings the command line does not have

`cpipe --serve amt` sets only the backend. For the MuScriptor size, the device, a default output folder or a per-client job limit, start the server from a config instead:

```bash
python -m named_pipes.amt.launch '{"backend": "muscriptor", "model": "small", "backend_kwargs": {"device": "cpu"}}' > /tmp/amt.log 2>&1 &
```

Fields: `backend`, `model` (MuScriptor: `small`, `medium`, `large`), `backend_kwargs` (`device`), `out_dir`, `max_active_per_pid`. `cpipe amt get_config` shows what is running. MuScriptor `large` may not fit beside other model servers on a 16 GB machine.
