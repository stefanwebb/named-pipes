# Vetting

The model registry (`src/named_pipes/models.toml`) lists every model a bundled server may load. A listed model is `experimental` until it has been vetted: loaded for real, at its pinned revision, and held to a bar. This folder is how that is done.

Vetting needs the weights, the server's packages and, for most models, a Mac with Apple silicon. It runs by hand, one model at a time. It is not part of the test suite and never runs in CI: `tests/` checks how the registry is read and enforced without loading anything.

## Run it

```bash
python vetting/vet.py                              # every entry, its status, and whether it has a check
python vetting/vet.py tts.model.kokoro             # run the check and print the result
python vetting/vet.py tts.model.kokoro --write     # ... and record a passing run in models.toml
```

Use an environment that has the server's packages. In a checkout, `uv run` has the chat, TTS and STT servers, and mlx-audio, which the stt-batch server's default model needs; add the others for the run:

```bash
uv run python vetting/vet.py stt-batch.model.cohere-transcribe-2-6bit --write
uv run --with parakeet-mlx python vetting/vet.py stt-batch.model.parakeet-v3 --write
```

A run starts the real server in a child process, in a pipe folder of its own, so it does not touch servers that are already running. It refuses to start when less than 35% of memory is free (`--min-free` changes that). Run one at a time: two models loading at once is how a 16 GB machine runs out of memory.

| Option | Effect |
|---|---|
| `--write` | Record a passing run as the entry's `vetted` block |
| `--clip PATH` | Use a recording of your own in place of the spoken reference |
| `--text "..."` | What `--clip` says, when it is not the reference text |
| `--min-free PERCENT` | Free memory needed before loading (default 35) |
| `--keep` | Keep the working folder (logs, audio, transcripts) |

A failed run always keeps its working folder and prints where it is.

## What a run checks

Every run confirms that the weights in the Hugging Face cache are the revision the registry pins. (A file from a URL is checked against the SHA-256 the registry gives whenever its server loads it, vetting or not.) Then, by kind of entry:

| Entry | Check | Bar |
|---|---|---|
| `stt-batch.model.*` | Transcribe the reference clip through the `stt-batch` server | Word error rate at most 0.15; every word timed, inside the file and in order; captions written |
| `tts.model.*` | Speak a sentence with speakers off, then transcribe the audio with the `stt-batch` server's default model, which must be vetted | Plausible length, not silent, no clipping; read back with word error rate at most 0.15 |
| `stt.aligner.*` | Time the reference text against the clip with `stt-batch`'s `align` | The words are the text's; times in order and spanning the clip; the pause between the sentences found to within a second |
| `stt.asr.*`, `stt.vad.*`, `stt.turn.*`, `stt.denoiser.*`, `stt.isolator.*` | Stream the clip through the voice pipeline (`named_pipes.stt.bench`) with the component in it | Word error rate at most 0.15; two turns for the two sentences |
| `chat.model.*` | Ask one question, blocking and streamed | Both answers are right |

There is no check yet for `amt`, `ardy`, the `stt-batch` diarizer or the echo canceller. Those entries stay `experimental` until one is written.

A check that judges one model with another uses only a vetted one. The TTS check needs a vetted `stt-batch` model, and a pipeline check runs the component beside the default of each other kind if that is vetted, else beside one with no weights (the energy VAD, silence endpointing). So vet in this order on a new machine: `stt-batch.model.cohere-transcribe-2-6bit` (the stt-batch server's default, which reads speech back for the TTS check), `stt.asr.voxtral`, `stt.vad.silero`, then anything else.

## The reference clip

Two sentences with a 2.5 s pause between them, spoken by the macOS `say` command:

> The quick brown fox jumps over the lazy dog. Please ask her to bring these things with her from the store.

The text is plain words on purpose: no numbers, and nothing that may be written joined or apart, which a correct transcript could spell another way and be counted wrong.

A synthetic voice in a quiet room is an easy clip. It shows that a model loads, runs and is wired up correctly end to end; it does not rank models. To hold a model to a harder bar, pass a real recording with `--clip` and `--text`.

## What is recorded

`--write` adds a `vetted` block under the entry:

```toml
[stt-batch.model.parakeet-v3.vetted]
revision = "ed2b7e8c15f9aaa0b5772e2efb986255eaef7e15"
date = "2026-12-19"
version = "0.10.0-31-g0116907"
machine = "Apple M5, 16 GB, macOS 27.2.1"
check = "transcribe the reference clip: words, word timings and captions"
wer = 0.0
rtf = 0.071
load_s = 0.5
peak_rss_gb = 0.84
```

`--write` also rewrites the docs' model catalogue (`docs/catalog/`), which shows each model's status; commit it with `models.toml`.

An entry is `vetted` only while that block's `revision` is the one the entry pins. Change the pin and the entry is `experimental` again until the suite has run on the new weights: nobody marks a model vetted by hand.

The numbers are from one run on one machine. `peak_rss_gb` is the server process's resident memory; on Apple silicon, memory MLX holds on the GPU is not all counted there.

## Add or update a model

1. Add an `[server.slot.alias]` entry to `models.toml`, with `source = "hub"` and the full commit id of the repository as `revision` (a branch or a tag is refused: it can move). For weights at a plain address, use `source = "url"` and a `[[server.slot.alias.downloads]]` table per file, with its `url`, its `sha256` (`shasum -a 256 FILE`) and the `path` to save it at.
2. For a TTS model, add a `ModelProfile` with the same alias to `named_pipes/tts/catalog.py`. For an STT component, give the entry its `target` class.
3. Run `python -m named_pipes.catalog docs/catalog`, so the docs' catalogue lists it (a test fails while the pages are stale).
4. Run `python vetting/vet.py <entry> --write`.
5. Commit `models.toml` and `docs/catalog/`.

To move a model to newer weights, change `revision` and run the suite again.

## Add a check

A check is a function in `vet.py` that takes the entry, a working folder, the reference clip and its text, and returns a `Result` or raises `Failed`. `check_for` chooses the check for an entry. Start the server with `Server`, talk to it with a `ToolClient`, and measure through the server's own interface, so the check covers what a client would get.
