# named_pipes.tts

Real-time text-to-speech server over named pipes, with pluggable model backends.

Pipe: `/tmp/tool-tts`. Wire protocol: see [HELP.md](HELP.md).

## Pipeline

```
text / speak ─► normaliser ─► chunker ─► SynthesisWorker (one owner thread)
                                              │ backend.synthesize()
                                              ▼
                                  SpeakerPlayer (sounddevice) ─► speakers
                                        └─► playback ring (shared memory) ─► echo canceller, …
                                  "audio" events             ─► subscribed clients
```

- **Normaliser** (`normalize.py`) — strips Markdown, code fences, links and emoji; turns bare URLs into their domain; spells out numbers, years, ordinals, percentages and currency for English. Skipped for models that normalise text themselves (Phonon).
- **Chunker** (`chunker.py`) — releases the first clause of an utterance early (at `, ; : —` once it has `first_chunk_min_words` words), then whole sentences. Abbreviations and decimals don't split.
- **SynthesisWorker** (`worker.py`) — owns the backend. It loads, warms up and synthesises on one dedicated thread, because MLX keeps its GPU stream per thread. `cancel` bumps a generation counter: queued work is dropped and the running chunk stops.
- **Players** (`audio.py`) — `SpeakerPlayer` plays at exactly real time, pads underruns with silence, resamples if the model's rate differs from the device's, and can be cleared mid-sentence. `NullPlayer` is used when speakers are off. `SpeakerPlayer.tap` receives every block exactly as it goes to the device, with the time it will be heard.
- **Playback ring** — the server points that tap at a `SharedAudioRing` (`named_pipes.pipes.ring`) at `/tmp/tool-NAME.playback.ring`: a memory-mapped file holding the last `playback_ring_seconds` of what the speakers played, silence included. The audio callback writes to it without ever blocking, and any number of processes read it without consuming it. The STT server's echo canceller (`STTConfig(aec="kalman")`) uses it to remove this server's voice from the microphone. `get_playback_ring` reports the path; the server advertises the `playback` interface.

## Models and backends

`TTSConfig.model` takes a catalogue alias or any Hugging Face id. `catalog.py` holds one `ModelProfile` per model: backend, licence, voices, the keywords its `generate()` takes, language mapping, streaming support and how it clones voices. Run `cpipe --tts-models` for the full list.

| Backend | Module | Models |
|---|---|---|
| `mlx_audio` | `backends/mlx_audio.py` | Kokoro, Phonon, Pocket TTS (MLX), Qwen3-TTS, VibeVoice-Realtime, Ming-3.0, Chatterbox, MOSS-TTS-Nano, Voxtral, Breeze TTS 2, Fish Audio Drama 3, and any other mlx-audio model |
| `pocket_tts` | `backends/pocket.py` | Kyutai Pocket TTS on the CPU (`pip install -e ".[pocket]"`) |
| `vllm_omni` | `backends/vllm_omni.py` | anything served by vLLM-Omni (Linux), over `/v1/audio/speech` |
| `sine` | `backends/sine.py` | test tones, no model |

With `isolate=True`, any backend runs in a spawned child process (`backends/subprocess.py`) and streams PCM back. Use it to keep a second Metal model out of a process that already has one.

Several of the strongest models have restrictive licences: `voxtral` (CC BY-NC), `breeze` (non-commercial), `drama3` (free only under US$500k revenue), and `vibevoice-rt` (research use). The server prints the licence when one of these loads, and reports it in `get_config`.

## `TTSConfig`

| Field | Default | Description |
|---|---|---|
| `model` | `"kokoro"` | Catalogue alias or Hugging Face id (`model_id` is accepted as a deprecated alias) |
| `voice` / `lang` / `speed` | model default / model default / `1.0` | Initial voice settings (`set_voice` changes them) |
| `play_audio` | `True` | Play through the speakers; `False` for headless or PCM-only use |
| `playback_ring` | `True` | Publish what the speakers play to a shared-memory ring (no effect without speakers) |
| `playback_ring_seconds` | `10.0` | Audio the ring holds |
| `sample_rate` | `None` | Output device rate; `None` uses the model's native rate |
| `blocksize` | `1024` | `sounddevice` block size |
| `isolate` | `False` | Run the backend in a child process |
| `warmup` | `True` | Synthesise a short phrase after loading |
| `normalize` | `True` | Normalise text for speech |
| `first_chunk_min_words` | `6` | Early first-clause release; `0` turns it off |
| `max_chunk_chars` | `250` | Split very long runs |
| `idle_flush_ms` | `0` | Speak a pending first chunk after this pause in tokens; `0` turns it off |
| `streaming_interval` | model default | Seconds of audio per streamed chunk |
| `generate_kwargs` | `{}` | Extra keywords for the model's `generate()` (e.g. `{"instruct": "..."}`) |
| `backend_options` | `{}` | Backend-specific options, e.g. `{"base_url": "http://host:8000"}` for `vllm-omni` |

## Launching

```bash
cpipe --serve tts                                  # Kokoro
cpipe --serve tts --tts-model phonon               # another model
cpipe --serve tts --tts-model pocket --no-speakers # CPU model, PCM to clients only
cpipe --tts-models                                 # list models and licences
```

```python
from named_pipes.tts import TTSConfig, TTSServer

with TTSServer(TTSConfig(model="qwen3-tts", voice="Ryan", lang="en")) as server:
    server.listen().wait()
```

`named_pipes.tts.launch` is the subprocess entry point used by the TUI. It reads a JSON-serialised `TTSConfig` from `argv[1]`.
