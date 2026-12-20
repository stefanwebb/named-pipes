# stt — real-time speech-to-text over a named pipe

Captures audio from a microphone, runs it through a configurable voice pipeline (echo canceller → isolator → denoiser → VAD → streaming recognizer → end-of-turn), and broadcasts transcripts and turn events to every subscriber. The default pipeline is Voxtral Mini 4B Realtime (MLX), Silero VAD and silence endpointing; `get_pipeline` reports the loaded components.

Pipe: `/tmp/tool-stt`

## Built-in commands

| Command | Request | Response event |
|---|---|---|
| `subscribe` | `{"pid": <int>, "cmd": "subscribe"}` | `{"event": "subscribed"}` |
| `unsubscribe` | `{"pid": <int>, "cmd": "unsubscribe"}` | *(none)* |
| `ping` | `{"pid": <int>, "cmd": "ping"}` | `{"event": "pong"}` |
| `get_state` | `{"pid": <int>, "cmd": "get_state"}` | `{"event": "state", "state": "<value>"}` — `loading`, `ready`, `listening`, `transcribing`, `paused` or `error` |
| `get_description` | `{"pid": <int>, "cmd": "get_description"}` | `{"event": "description", "description": "<one-line description>"}` |
| `get_help` | `{"pid": <int>, "cmd": "get_help"}` | `{"event": "help", "help": "<this text>"}` |
| `get_config` | `{"pid": <int>, "cmd": "get_config"}` | `{"event": "config", ...}` |
| `stop` | `{"pid": <int>, "cmd": "stop"}` | `{"event": "state_changed", "state": "stopping"}` broadcast to all subscribers, then server exits |

## STT commands

Every request also carries `"pid": <int>`.

| Command | Request | Response event |
|---|---|---|
| `start` | `{"cmd": "start"}` | `state_changed` → `listening` (broadcast) |
| `pause` | `{"cmd": "pause"}` | `state_changed` → `paused`; audio already captured is still transcribed |
| `list_devices` | `{"cmd": "list_devices"}` | `{"event": "devices", "devices": [{"index", "name", "channels"}]}` |
| `get_device` | `{"cmd": "get_device"}` | `{"event": "device", "device": <int or null>}` |
| `set_device` | `{"cmd": "set_device", "device": 2}` (index or name substring) | `{"event": "device", "device": ...}` |
| `get_pipeline` | `{"cmd": "get_pipeline"}` | `{"event": "pipeline", "pipeline": {...}, "config": {...}, "loaded": true}` |
| `set_pipeline` | `{"cmd": "set_pipeline", "asr": "nemotron-3.5", "turn": "smart-turn-mlx"}` (any subset) | `pipeline`; the server pauses, reloads, then resumes |
| `list_components` | `{"cmd": "list_components", "kind": "asr"}` (`kind` optional) | `{"event": "components", "components": {kind: {name: spec}}}`; a spec's `status` is its status in the model registry |
| `list_models` | `{"cmd": "list_models"}` | `{"event": "models", "models": [{"slot", "alias", "model", "source", "revision", "license", "status", ...}], "current": {"asr": "voxtral", "vad": "silero", "turn": "silence"}}` |
| `reset_speaker` | `{"cmd": "reset_speaker"}` | `{"event": "speaker_reset"}` |
| `get_stats` | `{"cmd": "get_stats"}` | `{"event": "stats", "stats": {...}}`; with an echo canceller, `stats.aec` holds its live measurements |

To stop the server hearing the TTS server's voice (so users can interrupt without headphones), run it with an echo canceller: `{"cmd": "set_pipeline", "aec": "kalman"}` or `cpipe --serve stt --aec kalman`. `stats.aec.reference.connected` says whether it found the TTS server's playback ring.

## Broadcast events

While subscribed, a client receives these for each turn:

| Event | Fields | When |
|---|---|---|
| `speech_start` | — | The VAD opened a turn |
| `token` | `text` | One transcribed fragment |
| `speech` | `text`, optional `revised`, `words`, `words_source` | The running transcript for the turn (`words`: per-word `{word, start, end}` in epoch seconds) |
| `speech_pause` | `turn_prob`, `silence_ms` | A pause was judged mid-turn; the turn continues |
| `speech_resume` | — | Speech continued after a `speech_pause` |
| `speech_end` | `reason`, `text`, `turn_prob`, `endpoint_ms`, `first_token_ms`, `flush_ms`, ... | The turn is complete and its final text has been sent |
| `error` | `message` | A load or runtime failure |

## Typical usage pattern

1. Start the server (`cpipe --serve stt`); models load in the background (state `loading`).
2. Subscribe.
3. Optionally `list_devices` and `set_device`, then send `start`.
4. Use `speech` for live captions and `speech_end` (with its final `text`) as the end-of-turn trigger.
5. Send `pause` to stop the microphone, `unsubscribe` when done, `stop` to shut the server down.

Only text is returned over the pipe, never audio.

## The model registry

Every component is an entry of the model registry (`cpipe --models stt`), which pins the revision of its weights and says whether it has been vetted: `vetted`, `experimental` (listed, not vetted; loads with a warning), `builtin` (no weights) or `deprecated`. A component loads only the model the registry lists for it: another `asr_model`, `vad_model`, ... or `aligner_model` is refused, by the config and by `set_pipeline`, unless the server was started with `allow_unvetted` (`cpipe --serve stt --allow-unvetted`). A client cannot set `allow_unvetted`. `get_config` reports what is loaded, as `registry`.
