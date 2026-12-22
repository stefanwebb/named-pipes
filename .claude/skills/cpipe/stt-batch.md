# stt-batch: transcribe audio and video files

The `stt-batch` server turns a recorded file into transcript files: `json` (the master copy), `premiere` (Adobe Premiere Pro static transcript), `srt` and `vtt` captions, and `txt`. For the live microphone, use the `stt` server instead ([stt.md](stt.md)).

Full reference, every field and refusal: `cpipe stt-batch get_help`.

## Start the server

```bash
cpipe --serve stt-batch > /tmp/stt-batch.log 2>&1 &
cpipe stt-batch get_state        # loading, then idle
```

- Default on macOS (Apple silicon only): Cohere Transcribe 2.0, 6-bit, through the `mlx_audio` backend. Elsewhere: `stub`. `--stt-batch-backend stub` gives a model-free server that returns a fixed four-segment conversation, for testing a workflow.
- Other models: `cpipe --serve stt-batch --stt-batch-model NAME`, with a name from `cpipe --models stt-batch` (see **Other models** below). Prefer one that is `vetted` and that `cpipe --installed stt-batch` shows.
- Packages: `pip install "named-pipes[stt-batch]"`. The first run of the default model downloads 2.0 GB of weights.
- Install `ffmpeg` for video and compressed audio. Without it only formats such as WAV, FLAC and Ogg work.
- A job sent while the model loads is queued behind the load, so there is no need to wait for `idle` first.

## Transcribe a file

```bash
cpipe stt-batch transcribe -j '{"path": "/abs/talk.mp4", "language": "en", "outputs": ["srt", "txt"], "out_dir": "/abs/captions"}'
```

| Field | Meaning |
|---|---|
| `path` (required) | The file's absolute path. A relative path is refused |
| `language` | A code such as `en` or `pt-BR`. Always pass it: the default model does not detect the language and assumes English, so a recording in another language is transcribed wrongly without it |
| `outputs` | Any of `json`, `premiere`, `srt`, `vtt`, `txt`. Default: all. `json` is always written |
| `out_dir` | An absolute folder for the files. Without it they go under `/tmp/tool-stt-batch.out/<job_id>/`, which the system may clear, so give it for anything worth keeping |
| `diarize` | `true` to label who speaks when (see below) |
| `num_speakers` | The number of speakers, if known. Only with `diarize` |
| `vocabulary` | A list of words and names to expect. The default model and Parakeet ignore it, with a warning; Qwen3-ASR, Granite and VibeVoice use it |
| `spans` | `[[start, end], ...]` in seconds, in time order and not overlapping: transcribe only these stretches, each on its own (see **Find where there is speech**) |

Languages of the default model: `ar`, `de`, `el`, `en`, `es`, `fr`, `it`, `ja`, `ko`, `nl`, `pl`, `pt`, `vi`, `zh`. For others, start the server with another model (see **Other models**): Parakeet covers 25 European languages, Qwen3-ASR 30 languages and dialects. `cpipe stt-batch list_components` lists the loaded backend's languages and capabilities.

`cpipe` waits for the job, however long it takes, then prints its last event:

```json
{"job_id": "<hex>", "files": {"json": "/abs/captions/talk.json", "srt": "/abs/captions/talk.srt", "txt": "/abs/captions/talk.txt"}, "result": {"duration_s": 7.0, "n_segments": 4, "language": "en", "speakers": [], "failed": [], "warnings": []}, "seconds": 0.02, "rtf": 0.003}
```

- `files` holds the absolute path of each file written. They are named after the input: `talk.json`, `talk.premiere.json`, `talk.srt`, `talk.vtt`, `talk.txt`.
- `result.failed` lists spans the backend could not transcribe; the rest of the file is still there.
- A job that fails prints `{"job_id": ..., "message": ...}` instead, leaves no files and exits with status 1.
- A refused request prints only the message (for example `'path' must be an absolute path...`), makes no job and exits with status 1.
- Add `-v` to watch `progress` and `segment` events on stderr.

A job never overwrites a file. If an output already exists the request is refused; pick another `out_dir`, or use `render` with `overwrite`.

## Find where there is speech

`detect_speech` finds the stretches of speech between pauses, without transcribing. It writes no files; the spans are in the printed event's `result`.

```bash
cpipe stt-batch detect_speech -j '{"path": "/abs/talk.mp4", "min_silence_ms": 300}'
```

```json
{"job_id": "<hex>", "files": {}, "result": {"duration_s": 7.0, "spans": [[0.31, 2.4], [3.02, 6.5]], "speech_s": 5.57, "warnings": []}, "seconds": 0.4, "rtf": 0.06}
```

Optional: `min_silence_ms` (default 300, the shortest pause that separates two spans), `min_speech_ms` (100, shorter spans are dropped), `pad_ms` (100, added to both ends without overlapping) and `threshold` (0.5).

Pass the spans to `transcribe` as `spans` to hear each stretch on its own. Do this when repeats and false starts matter, as when cutting takes: a model given a longer stretch may smooth them over. Times still count from the start of the file, and each segment lies inside its span.

## Speaker labels

```bash
cpipe stt-batch transcribe -j '{"path": "/abs/talk.mp4", "language": "en", "diarize": true, "num_speakers": 2, "out_dir": "/abs/captions"}'
```

No listed model tells speakers apart for the server, so it first runs a diarizer (`pyannote`) over the whole file. Expect a wait before the first segment. Speakers come back as `S1`, `S2`, ... in the order they first speak, named `Speaker 1`, `Speaker 2`.

The diarizer needs three things, once:

1. `pip install "named-pipes[diarize]"` (brings PyTorch).
2. Accept the model's terms at https://huggingface.co/pyannote/speaker-diarization-community-1 while signed in.
3. `hf auth login`, or set `HF_TOKEN` in the server's environment.

Without the package the request is refused; without access the job fails with a message that names the model page.

## Correct a transcript, rename speakers

`render` writes the files again from an edited `json` transcript. It uses no model and no queue, so it answers at once, even while a job runs.

1. Edit only a segment's `text` in `talk.json`. Leave `words` and the times alone; the words are rebuilt from the text.
2. Render:

```bash
cpipe stt-batch render -j '{"transcript": "/abs/captions/talk.json", "outputs": ["premiere", "srt", "txt"], "speaker_names": {"S1": "Ada"}, "overwrite": true}'
```

| Field | Meaning |
|---|---|
| `transcript` (required) | Absolute path of a `json` transcript this server wrote |
| `outputs` (required) | A non-empty list of formats |
| `speaker_names` | New names by speaker id. Every id must exist in the transcript |
| `out_dir` | Default: the transcript's folder |
| `overwrite` | `true` replaces existing files and saves the new names and words in the transcript. Without it, an existing output file is refused and the transcript is never changed |

It prints `{"files": {...}, "warnings": [...]}`.

## Time a script you already have

`align` puts times on your own words (a read script, edited captions) instead of transcribing again. It writes the same files as `transcribe`.

```bash
cpipe stt-batch align -j '{"path": "/abs/talk.mp4", "text_path": "/abs/talk.txt", "language": "en", "outputs": ["srt"], "out_dir": "/abs/captions"}'
```

- Give exactly one of `text` (the script itself) or `text_path` (absolute path of a UTF-8 file, at most 10 MB).
- The result keeps your words exactly, with spelling, punctuation and case. Segments are sentences. There are no speakers and no confidences.
- The default aligner, `qwen3`, supports `zh`, `en`, `yue`, `fr`, `de`, `it`, `ja`, `ko`, `pt`, `ru`, `es`, and takes up to 300 s at once. A longer file is first transcribed by the backend to find pauses to cut at, so it takes longer.
- Pieces the aligner fails on are listed in `result.failed` and their words are left out.
- If the aligner's package is missing, the request is refused with the `pip install` line to run.

## Jobs

`transcribe` and `align` are jobs: they queue, run one at a time, and keep running if `cpipe` exits. To cancel one, list the queue or fetch a result later, see [jobs.md](jobs.md).

## Other models

`cpipe --models stt-batch` lists what the server may load:

| Name | Size | Notes |
|---|---|---|
| `qwen3-asr-0.6b`, `qwen3-asr-1.7b` | 0.7, 1.5 GB | 30 languages; detects the language; takes `vocabulary` |
| `cohere-transcribe-2-6bit` (the default), `-8bit` | 2.0, 2.4 GB | 14 languages; does not detect the language, so pass `language` (English is assumed) |
| `granite-speech-5-2b-4bit` | 2.4 GB | English, French, German, Spanish, Portuguese, Japanese; pass `language` for anything but English; takes `vocabulary` |
| `vibevoice-asr` | 5.3 GB | Large: ask the user before starting it |
| `parakeet-v3` | 2.5 GB | NVIDIA Parakeet: 25 European languages; gives word confidences; needs `parakeet-mlx` |

```bash
cpipe --serve stt-batch --stt-batch-model qwen3-asr-0.6b > /tmp/stt-batch.log 2>&1 &
```

- Commands, fields and output are the same for every model.
- Cohere times its own words. For the others the server runs the forced aligner on each piece, so a job starts a second, smaller model and takes a little longer. The default aligner supports `zh`, `en`, `yue`, `fr`, `de`, `it`, `ja`, `ko`, `pt`, `ru`, `es`: a request in another language is refused unless the server was started with `--stt-batch-json '{"aligner": "mms"}'`.
- Only one of these servers can hold the name `stt-batch` at a time. Stop the running one before starting another model.
- Streaming models (those listed for the `stt` server) are refused: `stt-batch` runs offline models only.

## Other settings

`--stt-batch-json` takes any other config field:

```bash
cpipe --serve stt-batch --stt-batch-json '{"aligner": "ctc-en", "out_dir": "/abs/captions"}' > /tmp/stt-batch.log 2>&1 &
```

Fields: `backend_kwargs`, `diarizer` (`pyannote` or `stub`), `diarizer_kwargs`, `aligner` (`qwen3`, `qwen3-8bit`, `ctc-en`, `mms`), `out_dir`. `cpipe stt-batch get_config` shows what is running.
