# named_pipes.stt_batch

Speech-to-text server for recorded audio and video files, over named pipes. Clients queue files by absolute path; the server decodes each to 16 kHz mono, transcribes it, streams the transcript's segments to the client that sent the job, and writes the transcript as JSON, an Adobe Premiere Pro static transcript, SRT, WebVTT and plain text.

Pipe: `/tmp/tool-stt-batch`

## Classes

### `STTBatchServer`

`ModelServer` subclass. Implements the `jobs` and `stt-batch` interfaces on top of the base `ToolServer` commands. The queue is the shared `JobQueue` (`named_pipes.tools.jobs`), `server.jobs`; the server adds checking `transcribe`, decoding the file, running the backend, checking and numbering its segments, and writing the files.

**Supported commands**

| Command | Description |
|---|---|
| `transcribe` | Queue a file — answered at once with `job_queued`, then `job_started`, `progress` (`decoding`, `transcribing`, `writing`), `segment`, `job_done` (`files.{json,premiere,srt,vtt,txt}`, `result.{duration_s,n_segments,language,speakers,failed,warnings}`) |
| `render` | Write the files again from an edited JSON transcript, with new speaker names if asked — answered at once with `rendered {files, warnings}`, without the queue or the model |
| `cancel` | Cancel any queued or running job, from any client |
| `list_jobs` | Every queued and running job, then the last 100 finished jobs |
| `get_job` | One queued, running or remembered finished job |
| `list_components` | The backends, with their licence, runtime, capabilities and languages |

One `ModelWorker` thread loads the backend and runs every job, in the order they arrive. A job sent while the model loads waits for it.

```
LOADING → IDLE ⇄ TRANSCRIBING
        → ERROR
```

Each output file is created exclusively and its path added to the job's `outputs` as soon as it exists. A job that fails or is cancelled, even while writing, leaves no files, and a file that appears at an output path after the job was queued fails the job and is left untouched.

---

### `STTBatchConfig`

| Field | Type | Default | Description |
|---|---|---|---|
| `name` | `str` | `"stt-batch"` | Tool name; the pipe is `/tmp/tool-{name}` |
| `backend` | `str` | `"parakeet"` on macOS, `"stub"` elsewhere | Recognition backend (see `backends.BACKENDS`) |
| `model` | `str \| None` | `None` | Model id; `None` for the backend's default |
| `backend_kwargs` | `dict` | `{}` | Options for the backend |
| `out_dir` | `str \| None` | `None` | Absolute folder for the files; `None` for `tool-{name}.out/<job_id>/` beside the pipe |
| `description` | `str` | `"📝 Speech-to-text server for audio and video files, …"` | Returned by `get_description` |
| `help_text` | `str \| None` | `None` | Overrides `HELP.md` for `get_help` |
| `verbose` | `bool` | `True` | Log commands and events to stdout |

An unknown `backend` or a relative `out_dir` fails validation.

---

### Decoding (`decode.py`)

`find_ffmpeg()` is the one place that looks for `ffmpeg` and `ffprobe`. `probe(path)` runs `ffprobe` (an argument list, JSON output) to find the audio streams, pick the default one (else the first, with a warning when there are several) and the offset of its start from the file's. `decode_file(path, cancel_event, on_progress, info)` runs `ffmpeg … -ac 1 -ar 16000 -f f32le -` and reads its output in 1 s blocks, checking the cancel event between blocks (cancelling terminates ffmpeg), and prepends the offset as silence. Without ffmpeg, files `soundfile` can open are read in blocks, downmixed and resampled with `StreamResampler`; anything else fails with `DecodeError` saying to install ffmpeg.

### Formats (`formats.py`)

`build_document(...)` makes the JSON document; `to_json`, `to_premiere`, `to_srt`, `to_vtt` and `to_txt` each take only that document, so an edited JSON file can be rendered again. `render(doc, output)` gives the contents of one output file; jobs and `render` both write through it. SRT and VTT use `cues(..., speakers=...)` and `subtitles` from `named_pipes.stt.align.batch`, so captions also break where the speaker changes.

### Rendering again (`render.py`)

What `render` does, with no server imports: `load_transcript` reads and checks a transcript (format, version 1, the shape of every field); `rebuild_words` rebuilds a segment's words from its edited `text` by matching normalised words with `difflib` (matched words keep their times, replaced words share the span of those they replace, added words fill the gap, removed words are dropped); `reconcile` does that for a whole copy of the document; `apply_speaker_names` renames speakers; `render_files` renders the files in memory with `formats.render`, leaving segments without words out of all but `json`; and `write_atomic` writes each file through a temporary file in its folder, moved into place with `os.replace` (`overwrite`) or `os.link` (never replacing a file).

### Backends (`backends.py`)

A backend subclasses `STTBatchBackend`: constructed with `(model, options)`, it declares its `Capabilities` (`diarization`, `vocabulary`, `confidence`, `language_detection`), `license`, `runtime`, `description`, `default_model` and `languages`, and implements `load()` and `transcribe(audio, duration_s, options, ctx)`. It sends results only through the `JobContext`: `progress`, `segment`, `failed` and `language`, checking `ctx.cancel_event` between steps. The server checks every segment (in order, non-negative times, word times for every segment), nulls confidence the backend lacks, and maps speaker labels to `S1`, `S2`, … in order of first appearance.

`MLXAudioBackend` (`mlx_audio`, the default on macOS; `mlx_backend.py`) runs the offline recognizers mlx-audio loads, Cohere Transcribe 2.0 unless another model is named. A `Family` holds how each kind of model is called and what it can do; a family that times no words sends segments without them, and the server times them with the forced aligner.

`ParakeetBackend` (`parakeet`) runs NVIDIA Parakeet TDT 0.6B v3 through `parakeet-mlx` on Apple silicon. `plan_pieces` (`pieces.py`) cuts the file at silences into pieces of at most `max_piece_s` (VAD run once, replayed into `plan_chunks`); pieces without speech are skipped, and each other piece gets one model pass, its times shifted to count from the start of the file. Options: `max_piece_s`, `vad` and `dtype`.

`StubBackend` (`stub`, the default elsewhere) returns a fixed 6 s conversation with two speakers for any file, for tests and client development. Options: `step_delay_s`, `fail_load`, `capabilities`, `fail_span`, `no_speech` and `fail_all`.

## Launching

```bash
pip install "named-pipes[stt-batch]"     # and ffmpeg, for video and compressed audio
cpipe --serve stt-batch
cpipe stt-batch transcribe -j '{"path": "/abs/talk.mp4", "outputs": ["premiere", "srt"]}'
```

```python
from named_pipes.stt_batch import STTBatchConfig, STTBatchServer

with STTBatchServer(STTBatchConfig(out_dir="/abs/captions")) as server:
    server.listen().wait()  # blocks until `stop`
```

`named_pipes.stt_batch.launch` reads a JSON-serialised `STTBatchConfig` from `argv[1]`.
