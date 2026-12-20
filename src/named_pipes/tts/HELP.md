# tts — real-time text-to-speech over a named pipe

Speaks streamed text in real time. Text is normalised for speech, the first clause of each utterance is released early, and later text is spoken sentence by sentence. Synthesis runs on one dedicated thread behind a pluggable model backend (Kokoro by default; see `list_models`).

Pipe: `/tmp/tool-tts`

## Built-in commands

| Command | Request | Response event |
|---|---|---|
| `subscribe` | `{"pid": <int>, "cmd": "subscribe"}` | `{"event": "subscribed"}` |
| `unsubscribe` | `{"pid": <int>, "cmd": "unsubscribe"}` | *(none)* |
| `ping` | `{"pid": <int>, "cmd": "ping"}` | `{"event": "pong"}` |
| `get_state` | `{"pid": <int>, "cmd": "get_state"}` | `{"event": "state", "state": "<value>"}` — `loading`, `idle`, `synthesizing` or `error` |
| `get_description` | `{"pid": <int>, "cmd": "get_description"}` | `{"event": "description", "description": "<one-line description>"}` |
| `get_help` | `{"pid": <int>, "cmd": "get_help"}` | `{"event": "help", "help": "<this text>"}` |
| `get_config` | `{"pid": <int>, "cmd": "get_config"}` | `{"event": "config", "model": ..., "license": ..., "voice": ..., ...}` |
| `stop` | `{"pid": <int>, "cmd": "stop"}` | `{"event": "state_changed", "state": "stopping"}` broadcast, then the server exits |

## TTS commands

| Command | Request | Response |
|---|---|---|
| `text` | `{"cmd": "text", "data": "<token>"}` | *(none)*; speech starts once a chunk is ready |
| `flush` | `{"cmd": "flush"}` | *(none)*; speaks the rest and closes the utterance |
| `speak` | `{"cmd": "speak", "data": "<text>", "id": "u7", "voice": "...", "lang": "en", "speed": 1.0}` | `{"event": "speaking", "utterance_id": "u7"}` |
| `cancel` | `{"cmd": "cancel"}` | `{"event": "cancelled", "utterance_id": ..., "played_s": ..., "spoken_text": ...}`, plus a `speech_end` broadcast with `"interrupted": true` and the same two fields if audio was playing. `spoken_text` is the text that was heard before the cancel; both are `null` without speakers |
| `set_voice` | `{"cmd": "set_voice", "voice": "af_bella", "lang": "en-gb", "speed": 1.1}` (any subset) | `{"event": "voice", "voice": ..., "lang": ..., "speed": ...}` |
| `list_voices` | `{"cmd": "list_voices"}` | `{"event": "voices", "voices": [{"id", "lang", "cloned"}], "current": ...}` |
| `clone_voice` | `{"cmd": "clone_voice", "name": "me", "wav": "/path/ref.wav", "text": "<transcript>"}` | `{"event": "voice_cloned", "voice": {...}}` or `{"event": "error", ...}` |
| `set_output` | `{"cmd": "set_output", "pcm": true}` | `{"event": "output", "pcm": true, "speakers": true}` |
| `is_speaking` | `{"cmd": "is_speaking"}` | `{"event": "is_speaking", "speaking": <bool>}` |
| `get_metrics` | `{"cmd": "get_metrics"}` | `{"event": "metrics", "metrics": {...}}` |
| `list_models` | `{"cmd": "list_models"}` | `{"event": "models", "models": [...], "current": "<alias>"}`; each model has its registry fields (`alias`, `model`, `revision`, `license`, `status`) and how it is called (`voices`, `languages`, ...) |
| `get_playback_ring` | `{"cmd": "get_playback_ring"}` | `{"event": "playback_ring", "path": "/tmp/tool-tts.playback.ring", "sample_rate": 24000, "channels": 1, "capacity": 240000, "format": "f32le"}`; `"path": null` when not publishing |

Every request also carries `"pid": <int>`.

`clone_voice` works only with models that support cloning. Some need the reference transcript (`text`); Phonon takes a `.safetensors` voice file instead of a recording. Cloned voices are saved under `~/.cache/named-pipes/voices/` and can be selected with `set_voice`.

## Playback ring

Everything the speakers play (speech and the silence between) is also written to a shared-memory ring, a memory-mapped file any process can read without consuming it. The STT server's echo canceller (`cpipe --serve stt --aec kalman`) uses it to remove this server's voice from the microphone. `get_playback_ring` says where it is; there is none without speakers or with `playback_ring: false`.

## Broadcast events

| Event | Fields | When |
|---|---|---|
| `speech_start` | `utterance_id` | audio starts playing |
| `speech_end` | `utterance_id`, `interrupted`; when interrupted also `played_s`, `spoken_text` | audio stops (also on a brief underrun between chunks) |
| `tts_metrics` | `utterance_id`, `ttfa_ms`, `rtfx`, `audio_s`, `synth_s`, `segments`, `chunks` | an utterance finished synthesising |
| `audio` | `utterance_id`, `sample_rate`, `format` (`s16le`), `data` (base64) | each chunk, only to clients that sent `set_output` with `pcm: true` |
| `error` | `message` | a load or synthesis failure |

## Typical usage pattern

1. Subscribe.
2. Send `text` commands as LLM tokens arrive, then `flush` after the last one. Or send one `speak`.
3. Send `cancel` when the user starts talking (barge-in).
4. Send `unsubscribe` when done.

## The model registry

The server loads only the models the model registry lists (`cpipe --models tts`): `model` is an alias (`kokoro`) or the repository of a listed model. Anything else is refused when the server starts, unless its config sets `allow_unvetted` (`cpipe --serve tts --allow-unvetted`), in which case the model runs through mlx-audio's generic loader. A listed model is downloaded at the revision the registry pins.

A model's `status` in `list_models` is `vetted` (the vetting suite ran on the pinned revision), `experimental` (listed, not vetted; loads with a warning), `builtin` (no weights) or `deprecated`. `get_config` reports it for the loaded model, as `registry`.
