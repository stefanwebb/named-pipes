# stt-batch — speech-to-text for audio and video files over a named pipe

Transcribes recorded audio and video files. A client sends the absolute path of a file; the server queues a job, answers at once, then sends the job's progress and the transcript's segments to that client alone, writes the transcript files and says where. Jobs run one at a time, in the order they arrive, on the thread that loaded the model. `get_config` reports the backend.

The files are our own `json` (everything, and the source of every other format), an Adobe Premiere Pro static transcript (`premiere`), `srt` and `vtt` captions, and plain text (`txt`).

The queue is the shared `jobs` interface (`cancel`, `list_jobs`, `get_job` and the job events). A job keeps running when the client that sent it leaves: only `cancel`, from any client, or stopping the server ends it early. The last 100 finished jobs are remembered until the server stops.

Pipe: `/tmp/tool-stt-batch`

## Built-in commands

| Command | Request | Response event |
|---|---|---|
| `subscribe` | `{"pid": <int>, "cmd": "subscribe"}` | `{"event": "subscribed"}` |
| `unsubscribe` | `{"pid": <int>, "cmd": "unsubscribe"}` | *(none)*; the client's jobs run on, and their events are no longer sent |
| `ping` | `{"pid": <int>, "cmd": "ping"}` | `{"event": "pong"}` |
| `get_state` | `{"pid": <int>, "cmd": "get_state"}` | `{"event": "state", "state": "<value>"}` — `loading`, `idle`, `transcribing` or `error` |
| `list_interfaces` | `{"pid": <int>, "cmd": "list_interfaces"}` | `{"event": "interfaces", "interfaces": ["base", "jobs", "models", "stt-batch"]}` |
| `get_interface` | `{"pid": <int>, "cmd": "get_interface", "name": "stt-batch"}` | `{"event": "interface", "interface": {...}}` |
| `get_description` | `{"pid": <int>, "cmd": "get_description"}` | `{"event": "description", "description": "<one-line description>"}` |
| `get_help` | `{"pid": <int>, "cmd": "get_help"}` | `{"event": "help", "help": "<this text>"}` |
| `get_config` | `{"pid": <int>, "cmd": "get_config"}` | `{"event": "config", "backend": ..., "model": ..., "backend_kwargs": ..., "diarizer": ..., "diarizer_kwargs": ..., "aligner": ..., "out_dir": ..., "registry": ...}` |
| `stop` | `{"pid": <int>, "cmd": "stop"}` | `{"event": "state_changed", "state": "stopping"}` broadcast to all subscribers, then server exits |

## STT-batch commands

### `transcribe` — queue a file

```json
{"pid": 12345, "cmd": "transcribe", "path": "/abs/talk.mp4", "language": "en", "diarize": true, "outputs": ["premiere", "srt"], "out_dir": "/abs/captions"}
```

- `path` (required): the file's **absolute** path. The server's working directory is not the client's, so a relative path is refused, never resolved.
- `language` (optional): a code such as `en` or `pt-BR`. It must be one the backend lists in `list_components`, or a regional form of one (`en-GB` for `en`); an empty list means any. Default: the backend detects it if it can (`language_detection` in `list_components`). The default model, Cohere Transcribe, cannot: it assumes English, so pass `language` for anything else.
- `diarize` (optional, default `false`): label who speaks when. A backend without diarization (such as `parakeet`) uses the server's diarizer first (see **Speaker labels**); refused only when that diarizer is not installed.
- `num_speakers` (optional): a whole number of speakers, at least 1, if known; passed to the diarizer. Ignored, with a warning, without `diarize: true`.
- `vocabulary` (optional): a list of words and names to expect. Ignored, with a warning, by a backend that takes no vocabulary. An empty list is the same as none.
- `spans` (optional): `[[start, end], ...]` in seconds, in time order and not overlapping. Only these stretches are transcribed, each on its own, as if it were a whole file: the model hears nothing of its neighbours. Use the spans `detect_speech` finds, or your own. Default: the whole file.
- `outputs` (optional, default all): any of `json`, `premiere`, `srt`, `vtt` and `txt`. `json` is always written.
- `out_dir` (optional): an absolute folder for the files.

Answered at once with `{"event": "job_queued", "job_id": "<hex>", "position": 0, "warnings": []}`. `warnings` lists the parts of the request that were ignored.

A request that cannot be served gets `{"event": "error", "message": "..."}` with no `job_id`, and no job is made: the model failed to load; `path` is not absolute, not a file or not readable; `out_dir` is not absolute; `language` is malformed or not supported; `diarize` is not a bool, or the backend has no diarization and the configured diarizer is not installed (the message gives `pip install "named-pipes[diarize]"`); `num_speakers` is not a whole number of at least 1; `spans` is not a list of pairs as described, or comes with `diarize` on a backend that labels speakers itself; `vocabulary` or `outputs` is not a list of strings; `outputs` names an unknown format; or an output file already exists or another queued or running job will write it.

With `spans`, times still count from the start of the file, and every segment and word lies inside the span it came from. A span can give several segments, or none if nothing was heard in it. A span that ends after the file fails the job.

### `detect_speech` — find where there is speech

```json
{"pid": 12345, "cmd": "detect_speech", "path": "/abs/talk.mp4", "min_silence_ms": 300}
```

Runs a voice activity detector over the file and transcribes nothing. Use it to cut a recording at its pauses, then pass the spans to `transcribe` to hear each stretch on its own. That keeps repeats and false starts that a recognizer given a longer stretch may smooth over.

- `path` (required): the file's **absolute** path, as for `transcribe`.
- `threshold` (optional, default 0.5): the speech probability, 0 to 1, from which a moment counts as speech.
- `min_silence_ms` (optional, default 300): the shortest pause that separates two spans.
- `min_speech_ms` (optional, default 100): spans shorter than this are dropped.
- `pad_ms` (optional, default 100): added to both ends of a span, but never past the middle of the pause beside it, so spans never overlap.

Answered at once with `job_queued`, as for `transcribe`, on the same queue. The job writes no files. It ends with:

```json
{"event": "job_done", "job_id": "<hex>", "files": {}, "result": {"duration_s": 7.0, "spans": [[0.31, 2.4], [3.02, 6.5]], "speech_s": 5.57, "warnings": []}, "seconds": 0.4, "rtf": 0.06}
```

`spans` are `[start, end]` in seconds and `speech_s` is their total length. A file with no speech gives an empty list and a warning. A request is refused for a bad `path`, a setting that is not a number in its range, or a model that failed to load.

The detector is the backend's `vad` option (`backend_kwargs`, default `silero`), so spans agree with the silences the backend cuts at.

### `render` — write the files again from an edited transcript

```json
{"pid": 12345, "cmd": "render", "transcript": "/abs/captions/talk.json", "outputs": ["premiere", "srt", "txt"], "speaker_names": {"S1": "Ada"}, "overwrite": true}
```

- `transcript` (required): the **absolute** path of a JSON transcript this server wrote (`"format": "named-pipes/stt-batch"`, `"version": 1`).
- `outputs` (required): a non-empty list of `json`, `premiere`, `srt`, `vtt` and `txt`.
- `speaker_names` (optional): new names by speaker id, e.g. `{"S1": "Ada"}`. Every id must be one of the transcript's `speakers`; names must not be empty.
- `out_dir` (optional): an absolute folder for the files. Default: the transcript's folder. Files are named after the transcript: `talk.json` gives `talk.srt`, `talk.premiere.json`, and so on.
- `overwrite` (optional, default `false`): replace existing files, and save new speaker names and rebuilt words in the transcript itself. Without it, an existing output file is refused, and the transcript is never changed.

Answered at once with `{"event": "rendered", "files": {"premiere": "/abs/captions/talk.premiere.json", ...}, "warnings": []}`, straight from the server: no job is queued and no model is used, so `render` answers while a job runs, while the model loads and after it failed to load.

Edit only a segment's `text`. When its `words` no longer spell it, they are rebuilt from it: words still there keep their times, a changed word takes the time of the word it replaces, an added word fills the gap between its neighbours, and a removed word is dropped. New words have a `null` confidence. A segment whose text is emptied is left out of every file but the JSON. Times are never edited by hand: those in the JSON are used as they are.

Each file is written to a temporary file in its folder, then moved into place, so a file is written whole or not at all. Without `overwrite` a file that appears in the meantime is never replaced.

A request that cannot be served gets `{"event": "error", "message": "..."}` and nothing is written: `transcript` is not absolute, not a readable file, not JSON, not an stt-batch transcript or not version 1, or a field is malformed (the message names it, e.g. `segments[3].words[1].start must be a number`); `outputs` is missing, empty or names an unknown format; `out_dir` is not absolute; `overwrite` is not a bool; `speaker_names` is not a map of ids to names or names an unknown id; an output file exists without `overwrite`; or an output file (or, with `overwrite`, the transcript) is in use by a queued or running job. If a write fails part-way, the message names the file and lists those already written.

Without `overwrite`, `warnings` notes that new speaker names were not saved in the transcript.

#### Correcting a transcript

1. Transcribe: `{"cmd": "transcribe", "path": "/abs/talk.mp4", "diarize": true, "out_dir": "/abs/captions"}`. Keep `talk.json`; every other file is made from it.
2. Open `/abs/captions/talk.json` and fix a misheard word in a segment's `text`, e.g. `"Hello and welcome."` to `"Hello and goodbye."`. Leave `words` alone.
3. Render again, naming `S1`: `{"cmd": "render", "transcript": "/abs/captions/talk.json", "outputs": ["premiere", "srt", "txt"], "speaker_names": {"S1": "Ada"}, "overwrite": true}`. The files and the transcript are replaced; import `talk.premiere.json` again.

### `align` — time a script you already have

```json
{"pid": 12345, "cmd": "align", "path": "/abs/talk.mp4", "text_path": "/abs/talk.txt", "language": "en", "outputs": ["premiere", "srt"], "out_dir": "/abs/captions"}
```

For a recording whose words you already have (a read script, edited captions, a court record): the server puts times on your words instead of transcribing again, and writes the same files as `transcribe`, which `render` reads too. The job uses the same queue, so `cancel`, `list_jobs` and `get_job` work on it.

- `path` (required): the file's **absolute** path, as for `transcribe`.
- `text` or `text_path` (exactly one): the script, or the **absolute** path of a UTF-8 file of it (at most 10 MB; a BOM is dropped). The file is read when the request arrives; later changes to it have no effect.
- `language` (optional): a code such as `en`. If the configured aligner lists its languages (`qwen3`: `zh`, `en`, `yue`, `fr`, `de`, `it`, `ja`, `ko`, `pt`, `ru`, `es`), it must be one of them or a regional form of one. Default: the aligner's own.
- `outputs`, `out_dir` (optional): as for `transcribe`.

`diarize`, `num_speakers` and `vocabulary` are not part of `align` and are ignored. Answered at once with `job_queued`, as for `transcribe`.

A request that cannot be served gets `{"event": "error", "message": "..."}` and no job is made: every `transcribe` refusal of `path`, `out_dir`, `outputs`, the model and the output files, with the same message; both `text` and `text_path`, or neither; `text` not a string; `text_path` not absolute, not a readable file, larger than 10 MB or not UTF-8; a text with no words; a language the aligner does not support; or an aligner whose package is not installed (the message gives the `pip install` line).

The aligner (`aligner` in `STTBatchConfig`, reported by `get_config`: `qwen3`, the default, `qwen3-8bit`, `ctc-en` or `mms`) runs in a child process made for the job and stopped when it ends. A file no longer than the aligner takes at once (300 s for `qwen3`) is aligned in one piece. A longer file is first transcribed by the backend (stage `transcribing`; its words are never used in the result) and cut in the pauses it hears: each cut is at the middle of the widest gap between segments in the second half of the window, else anywhere in it, else hard at the limit. Your text is then shared among the pieces by matching it to what the backend heard. If the backend hears no speech in a long file, the job fails.

Each piece is then aligned (stage `aligning`, `done_s` the end of the piece aligned). The words of the result are your words exactly, spelling, punctuation and case kept; only the times come from the aligner, and `confidence` is `null`. Segments are sentences: one ends after a word ending in `.`, `?`, `!` or `…` (closing quotes or brackets allowed), and at the end of each piece. `speaker` is `null`, and `language` is the requested code or `null`. A piece the aligner fails on, or that comes back with a different number of words, is listed in `result.failed` as `{start, end, message}` and its words are left out; if every piece fails, the job fails and leaves no files.

### `list_components` — the backends and diarizers

```json
{"event": "components", "components": {"diarizer": {"pyannote": {"description": "...", "license": "CC-BY-4.0 weights (gated on Hugging Face); pyannote.audio MIT", "runtime": "torch", "default_model": "pyannote/speaker-diarization-community-1"}, "stub": {"description": "...", "license": "Apache-2.0", "runtime": "python", "default_model": null}}, "backend": {"parakeet": {"description": "...", "license": "CC-BY-4.0 weights (credit NVIDIA); parakeet-mlx Apache-2.0", "runtime": "mlx", "default_model": "mlx-community/parakeet-tdt-0.6b-v3", "capabilities": {"diarization": false, "vocabulary": false, "confidence": true, "language_detection": false, "word_times": true}, "languages": ["bg", "cs", "...", "uk"]}, "stub": {"description": "...", "license": "Apache-2.0", "runtime": "python", "default_model": null, "capabilities": {"diarization": true, "vocabulary": true, "confidence": true, "language_detection": true, "word_times": true}, "languages": ["en", "de", "fr", "es"]}}}}
```

An empty `languages` list means the backend takes any language. The loaded backend's `capabilities` and `languages` are those of its model; `word_times` false means the server times the words with the aligner. `diarizer` lists the diarizers that label speakers for a backend without diarization.

## Job commands (the `jobs` interface)

`cancel {job_id}`, `list_jobs` and `get_job {job_id}` work as on every job server: any client may cancel any queued or running job, `cancelled` is the job's last event, and a cancelled job leaves no files.

## Job events

Sent only to the client that sent the job, each with its `job_id` and the request's `req_id` if it had one, in this order:

| Event | Fields | When |
|---|---|---|
| `job_started` | `job_id`, `backend`, `duration_s` (the file's length, `null` if unknown) | The job begins |
| `progress` | `job_id`, `stage`, `done_s`, `total_s` | `stage` is `decoding` while the file is read, `diarizing` while the server's diarizer runs (only with `diarize` on a backend without diarization; sent when it starts and when it ends), `transcribing` while the backend runs, then `writing`. An `align` job has `decoding`, `transcribing` (only for a file longer than the aligner takes at once), `aligning` (sent at `done_s: 0`, then after each piece) and `writing`. A `detect_speech` job has `decoding` and `detecting` |
| `segment` | `job_id`, `id`, `start`, `end`, `text`, `language`, `speaker`, `words` | One per segment, in time order, during `transcribing` (for `align`, one per sentence, during `aligning`) |
| `job_done` | `job_id`, `files`, `result`, `seconds`, `rtf` | The files are written |

### `segment`

```json
{"event": "segment", "job_id": "<hex>", "id": 0, "start": 0.0, "end": 1.4, "text": "Hello and welcome.", "language": "en", "speaker": "S1", "words": [{"word": "Hello", "start": 0.0, "end": 0.47, "confidence": 0.9}]}
```

- Times are seconds from the start of the file, as a player or Premiere shows them.
- `id` counts from 0, in time order. A segment is final when it is sent.
- `speaker` is an id such as `S1` (see `result.speakers`), or `null` without `diarize`.
- `confidence` is `null` when the backend gives none; it is never made up.

### `job_done`

```json
{"event": "job_done", "job_id": "<hex>", "files": {"json": "/abs/captions/talk.json", "premiere": "/abs/captions/talk.premiere.json", "srt": "/abs/captions/talk.srt"}, "result": {"duration_s": 7.0, "n_segments": 4, "language": "en", "speakers": [{"id": "S1", "name": "Speaker 1"}, {"id": "S2", "name": "Speaker 2"}], "failed": [], "warnings": []}, "seconds": 0.02, "rtf": 0.003}
```

- `files`: the absolute path of each file written, by format.
- `result.failed`: `[{start, end, message}]`, spans the backend could not transcribe (for `align`, pieces the aligner failed on). The job goes on without them; if every span fails, the job ends with `error`.
- `result.warnings`: what happened while reading and transcribing, e.g. a file with several audio tracks (the default one, else the first, is used).
- A file with no speech gives `job_done` with only the `json` file (no segments) and a warning.

A job that fails ends with `{"event": "error", "job_id": "<hex>", "message": "..."}` instead, and leaves no files: the file has no audio track, ffmpeg or ffprobe could not read it, its format needs ffmpeg and ffmpeg is not installed, the backend failed or sent something unusable, or a file appeared at one of its output paths after the job was queued (`the output file '<path>' already exists`; that file is left as it is).

## Files

The folder is the request's `out_dir`, else the server's `out_dir`, else `<pipe dir>/tool-<name>.out/<job_id>/` (in `/tmp` by default, which the system may clear). The files are named after the input: for `talk.mp4`, `talk.json`, `talk.premiere.json`, `talk.srt`, `talk.vtt` and `talk.txt`. A job never overwrites an existing file; only `render` with `overwrite` does.

- `json`: `{"format": "named-pipes/stt-batch", "version": 1, "source", "duration_s", "backend", "model", "language", "speakers", "segments", "failed"}`. Every other file is rendered from it alone.
- `premiere`: Premiere Pro's static transcript (Text panel → Import → Import Static Transcript). Languages map to Premiere's list (`en` → `en-us`, `pt` → `pt-br`); anything else is `??-??`. A null confidence is written as 1.0. Without diarization, every segment belongs to one `Speaker 1`.
- `srt`, `vtt`: captions of at most 42 characters and 5 s, breaking at sentence ends, pauses and speaker changes. No speaker names or styling.
- `txt`: paragraphs headed `[H:MM:SS]`, with the speaker's name when diarized; without speakers, a pause of 2 s starts a new paragraph.

For an `align` job, the document's `backend` is the aligner's name and `model` its default model.

## Reading the file

With `ffmpeg` and `ffprobe` installed, any audio or video file they read works: the server picks the audio track, decodes it straight to 16 kHz mono through a pipe (no temporary file), and keeps a late-starting audio track's offset as leading silence, so every time counts from the start of the file. Without ffmpeg, only what `soundfile` opens (WAV, FLAC, Ogg, …) works; anything else fails with a message saying to install ffmpeg (`brew install ffmpeg`, `apt install ffmpeg`).

## Speaker labels

A backend that cannot tell speakers apart, such as `parakeet`, still takes `diarize: true`: the server first runs a diarizer on the whole file, in a child process that ends before transcription starts. Each word then gets the speaker whose turn holds its midpoint, and a segment is split where the speaker changes. Speakers are numbered `S1`, `S2`, … in the order they first speak. `num_speakers`, if given, is passed to the diarizer. The job shows a `diarizing` stage between `decoding` and `transcribing`, so expect a wait before the first segment. If the diarizer finds no speakers, the job goes on with `speaker: null` and a warning.

The default diarizer, `pyannote`, runs `pyannote/speaker-diarization-community-1`:

1. Install it: `pip install "named-pipes[diarize]"` (it brings PyTorch, so it is not in `stt-batch` or `all`).
2. Accept the model's terms on its page, https://huggingface.co/pyannote/speaker-diarization-community-1, signed in to Hugging Face.
3. Log in with `hf auth login`, or set the `HF_TOKEN` environment variable for the server. The token is never a request field and never appears in an event or a log.

Without access the job fails before transcribing, with a message giving the model's page and `hf auth login`. Any other diarizer failure fails the job with `diarization failed: …`.

Config (`STTBatchConfig`): `diarizer` (`pyannote`, the default, or `stub`) and `diarizer_kwargs`, both reported by `get_config`.

- `pyannote` options: `model` (default `pyannote/speaker-diarization-community-1`) and `device` (default `cpu`, passed to `torch.device`; `mps` is untested).
- `stub` options, for tests: `turns` (`[[start, end, label], ...]`, default the stub backend's four turns), `delay_s` (seconds the child waits), `fail` (a message the child raises), `fail_access` (fail as pyannote does without access, for `model` if given) and `record` (an absolute path; the child writes `{"pid", "num_speakers"}` there as JSON).

## Backends

The `backend` default is `mlx_audio` on macOS, with Cohere Transcribe 2.0 (`cohere-transcribe-2-6bit`) as its model, and `stub` elsewhere.

### `parakeet`

NVIDIA Parakeet TDT 0.6B v3 through `parakeet-mlx`: `cpipe --serve stt-batch --stt-batch-model parakeet-v3`. It needs macOS on Apple silicon; install it with `pip install "named-pipes[stt-batch]"`. The first run downloads the weights (~2.5 GB) from Hugging Face (`mlx-community/parakeet-tdt-0.6b-v3`; `model` may name the other listed model, the English-only `parakeet-v2`, `mlx-community/parakeet-tdt-0.6b-v2`; any other parakeet-mlx model needs `allow_unvetted`).

The file is cut at silences into pieces of at most 120 s; each piece with speech gets one offline pass, and pieces with no speech are skipped. A piece the model fails on is reported in `result.failed` and the job goes on. Times count from the start of the file. Every word has a confidence (the geometric mean of its tokens' confidences). It has no diarization of its own (with `diarize: true` the server's diarizer labels speakers, see **Speaker labels**) and takes no vocabulary.

Languages: `bg`, `cs`, `da`, `de`, `el`, `en`, `es`, `et`, `fi`, `fr`, `hr`, `hu`, `it`, `lt`, `lv`, `mt`, `nl`, `pl`, `pt`, `ro`, `ru`, `sk`, `sl`, `sv`, `uk`. The model does not report the language it heard, so pass `language` in the request: without it the job's `language` is `null`, and Premiere shows an unknown language (`??-??`).

Licences: the weights are CC-BY-4.0 (credit NVIDIA); parakeet-mlx is Apache-2.0.

Options, in `backend_kwargs`:

- `max_piece_s` (default 120): the longest piece sent to the model, in seconds.
- `vad` (default `silero`): the VAD that finds silences, any VAD of the `stt` server's components (e.g. `energy`).
- `dtype` (default `bfloat16`): `bfloat16`, `float16` or `float32`.

### `mlx_audio`

The default on macOS: offline recognizers that [mlx-audio](https://github.com/Blaizzy/mlx-audio) loads, on Apple silicon: `pip install "named-pipes[stt-batch]"`. With no model named it loads Cohere Transcribe 2.0, 6-bit, whose weights (2.0 GB) download from Hugging Face on the first run. Choose another by its name in the model registry (`cpipe --models stt-batch`):

```bash
cpipe --serve stt-batch --stt-batch-model qwen3-asr-0.6b
```

| Model | Size | Word times | Language | Vocabulary |
|---|---|---|---|---|
| `cohere-transcribe-2-6bit` (the default), `cohere-transcribe-2-8bit` | 2.0 GB, 2.4 GB | Its own | Not detected: pass `language`, or English is assumed. `ar`, `de`, `el`, `en`, `es`, `fr`, `it`, `ja`, `ko`, `nl`, `pl`, `pt`, `vi`, `zh` | No |
| `qwen3-asr-0.6b`, `qwen3-asr-1.7b` | 0.7 GB, 1.5 GB | From the aligner | Detected, or as given; 30 languages and dialects | Yes |
| `granite-speech-5-2b-4bit` | 2.4 GB | From the aligner | Not detected: pass `language` for anything but English. `en`, `fr`, `de`, `es`, `pt`, `ja` | Yes |
| `vibevoice-asr` | 5.3 GB | From the aligner | Not detected, and not taken | Yes |

The file is cut at silences into pieces the model takes at once (120 s; 60 s for Granite); a piece with speech gets one model call, and a piece without is skipped. No model gives word confidences, so `confidence` is `null`. None labels speakers for the server: with `diarize: true` the server's diarizer does (see **Speaker labels**). VibeVoice-ASR's own speaker numbers start afresh in each piece, so they are not used. Its markers of what is not speech (`[Silence]`, `[Music]`) are left out of the transcript.

**Word times.** Cohere Transcribe times its own words. For the others the server times each piece's words with the configured aligner (`aligner` in `STTBatchConfig`, `qwen3` by default), in a child process started at the job's first piece and stopped when the job ends, and cuts the piece into sentences. `list_components` reports this as the capability `word_times`. A request is refused when the aligner's package is not installed, or when `language` is one the aligner does not support (`qwen3`: `zh`, `en`, `yue`, `fr`, `de`, `it`, `ja`, `ko`, `pt`, `ru`, `es`; start the server with `"aligner": "mms"` for others). A piece the aligner fails on is listed in `result.failed` and its words are left out.

**Granite's build.** The Granite repository holds five builds of one model, each in a folder. The registry lists only the 4-bit one, in which the language model is quantized and the speech encoder is not: the model's card measured the same word error rate for all five, and this one is the smallest and fastest. Only its folder, `4bit/`, is downloaded (2.2 GB of the repository's 17 GB).

**Streaming recognizers are refused.** stt-batch runs offline models only: a model the registry lists for the `stt` server alone, or one mlx-audio loads with a streaming session, is refused whatever the config allows.

Options, in `backend_kwargs`:

- `max_piece_s`: the longest piece sent to the model, in seconds.
- `vad` (default `silero`): the VAD that finds silences.
- `build`: the folder to load from a repository that holds several builds; a registry entry names its own (`4bit` for Granite), and another needs `allow_unvetted`.

### `stub`

The default off macOS: for tests and for building clients without a model. It ignores the audio (which is still decoded) and returns the same 6-second conversation, four segments with two speakers taking turns, scaled down to fit a shorter file. It declares every capability and the languages `en`, `de`, `fr` and `es`. Options, in `backend_kwargs`:

- `step_delay_s` (default 0): seconds to wait between segments.
- `fail_load`: a message; the load then fails with it.
- `capabilities`: overrides, e.g. `{"diarization": false}`. With `{"word_times": false}` its segments come without words, for the server's aligner to time.
- `fail_span`: report the second segment's span as failed.
- `no_speech`: return nothing, as for a silent file.
- `fail_all`: report every span as failed.

## The model registry

The server loads only the models and diarizer models the model registry lists (`cpipe --models stt-batch`). A config that names anything else is refused when the server starts, unless it sets `allow_unvetted` (`cpipe --serve stt-batch --allow-unvetted`). A listed model is downloaded at the revision the registry pins. `model` may be the alias of a listed model (`parakeet-v2`) or its repository.

| Command | Request | Response event |
|---|---|---|
| `list_models` | `{"pid": <int>, "cmd": "list_models"}` | `{"event": "models", "models": [{"slot", "alias", "model", "source", "revision", "license", "status", ...}], "current": {"model": "parakeet-v3", "diarizer": "pyannote", "aligner": "qwen3"}}` |

`status` is `vetted` (the vetting suite ran on the pinned revision), `experimental` (listed, not vetted; loads with a warning), `builtin` (no weights) or `deprecated`. `get_config` reports the same for what is loaded, as `registry`: `{"<slot>": {"alias", "status", "revision"}}`, with `"status": "unlisted"` for a model loaded with `allow_unvetted`.
