# named_pipes.interfaces

Protocol schema system. Defines the commands and events exposed by each service as structured `Interface` objects with typed argument/field specifications. These definitions drive introspection (`list_interfaces`, `get_interface`) and are surfaced in the TUI and CLI.

`named_pipes.registry.INTERFACES` maps each interface name to its object; `get_interface` looks names up there, and a server advertises the names it implements by overriding `ToolServer._list_interfaces()`.

## Classes

All four are Pydantic models.

### `Interface`

A named collection of command and event specs. A server typically implements several (e.g. `base` + `chat`).

```python
class Interface(BaseModel):
    name: str
    description: str
    commands: list[CommandSpec] = []
    events: list[EventSpec] = []
```

### `CommandSpec`

Describes a single command that a server accepts.

```python
class CommandSpec(BaseModel):
    name: str
    description: str
    args: list[ArgSpec] = []
    reply: str | None = None
    ends_with: list[str] = []
```

`reply` names the event that answers the command, sent to the caller alone, so a client can tell the answer from broadcasts such as `state_changed`. Use `"state_changed"` for a command answered only by a change of state, `NO_REPLY` (`""`) for one that is not answered, and leave it `None` when undeclared. Every command in the bundled interfaces declares it; `cpipe` waits for that event.

`ends_with` lists the events that end the job a command starts, and is empty for a command that starts none. The `reply` then carries the job's `job_id`, and the job's last event to the caller is one of these, with that `job_id`. `amt`'s `transcribe` declares `["transcribed", "error", "cancelled"]`; `cpipe` waits for one of them.

### `EventSpec`

Describes a single event that a server emits.

```python
class EventSpec(BaseModel):
    name: str
    description: str
    fields: list[ArgSpec] = []
```

### `ArgSpec`

Metadata for one command argument or event field.

```python
class ArgSpec(BaseModel):
    name: str
    description: str
    type: str = "str"  # e.g. "str", "int", "float", "bool", "list", "dict"
    required: bool = True
    default: str | None = None
```

## Predefined Interfaces

### `BASE`

Built-in commands present on every `ToolServer`. Clients can always rely on these without knowing the service type.

| Command | Description |
|---|---|
| `ping` | Liveness check; server replies with `pong` |
| `get_description` | Returns the server's one-line description |
| `get_help` | Returns help text (usually from `HELP.md`) |
| `get_config` | Returns the current configuration |
| `get_state` | Returns the current state value |
| `list_interfaces` | Returns the names of the interfaces the server implements |
| `get_interface` | Returns a named interface definition (arg: `name`) |
| `stop` | Graceful shutdown |

---

### `CHAT`

LLM chat inference interface (`named_pipes.chat`).

**Commands**

| Command | Args | Description |
|---|---|---|
| `chat` | `messages: list` | Streaming inference; emits `token` events, the last with `done: true` |
| `chat_blocking` | `messages: list` | Synchronous inference; emits a single `reply` event |

**Events**

| Event | Fields | Description |
|---|---|---|
| `token` | `text: str`, `done: bool` | One streamed chunk; `done: true` (with empty `text`) ends the stream |
| `reply` | `text: str` | Full response (blocking mode) |

---

### `TTS`

Text-to-speech interface (`named_pipes.tts`). See [`tts/HELP.md`](../tts/HELP.md) for request/response examples.

**Commands**

| Command | Args | Description |
|---|---|---|
| `text` | `data: str` | Append a text token; speech starts at the first clause |
| `flush` | — | Speak what remains and close the utterance |
| `speak` | `data`, `id?`, `voice?`, `lang?`, `speed?` | One-shot utterance |
| `cancel` | — | Stop speaking now (barge-in) |
| `set_voice` | `voice?`, `lang?`, `speed?` | Change the defaults |
| `list_voices` | — | Built-in and cloned voices |
| `clone_voice` | `name`, `wav`, `text?` | Clone a voice from a reference recording |
| `set_output` | `pcm: bool` | Receive PCM `audio` events |
| `is_speaking` | — | Query whether audio is playing |
| `get_metrics` | — | Latency metrics for the last utterance |
| `list_models` | — | The TTS model catalogue |

**Events**

| Event | Fields | Description |
|---|---|---|
| `speech_start` | `utterance_id` | Broadcast: audio started |
| `speech_end` | `utterance_id`, `interrupted` | Broadcast: audio stopped |
| `tts_metrics` | `utterance_id`, `ttfa_ms`, `rtfx`, ... | Broadcast: an utterance finished synthesising |
| `audio` | `utterance_id`, `sample_rate`, `format`, `data` | Base64 PCM, only to clients that enabled `set_output` |
| `speaking` / `cancelled` | `utterance_id` | Responses to `speak` / `cancel` |
| `is_speaking` | `speaking: bool` | Response to `is_speaking` |
| `voice` / `voices` / `voice_cloned` / `output` / `metrics` / `models` | — | Responses to the corresponding commands |

---

### `STT`

Speech-to-text interface (`named_pipes.stt`). Streams transcripts from the microphone over a named pipe. See [`stt/README.md`](../stt/README.md) for full details.

**Commands**

| Command | Args | Description |
|---|---|---|
| `start` | — | Start or resume listening on the microphone |
| `pause` | — | Stop listening; finish transcribing audio already received |
| `list_devices` | — | List available audio input devices |
| `get_device` | — | Get the audio input device used by the current stream |
| `set_device` | `device` | Set the audio input device (index or name substring) |
| `get_pipeline` | — | Current pipeline components and parameters |
| `set_pipeline` | any pipeline field | Swap components or parameters on a live server |
| `list_components` | `kind?` | Component catalogue |
| `reset_speaker` | — | Make the isolator forget the enrolled speaker |
| `get_stats` | — | Cumulative per-stage compute and RTF |

**Events**

| Event | Fields | Description |
|---|---|---|
| `speech_start` | — | The VAD opened a turn |
| `token` | `text` | Transcribed text fragment |
| `speech` | `text`, `revised?`, `words?` | Running transcript for the turn |
| `speech_pause` | `turn_prob`, `silence_ms` | Pause judged mid-turn by the end-of-turn model |
| `speech_resume` | — | Speech continued after a pause |
| `speech_end` | `reason`, `turn_prob`, `endpoint_ms`, ... | Turn complete |
| `devices` / `device` | `devices: list` / `device` | Responses to the device commands |
| `pipeline` / `components` / `speaker_reset` / `stats` | — | Responses to the pipeline commands |

---

### `PLAYBACK`

Shared-memory playback tap, implemented by `TTSServer`. The server writes what it plays through the loudspeaker to a ring any process can read (`named_pipes.pipes.ring.SharedAudioRing`); this interface says where the ring is.

| Command | Reply event | Description |
|---|---|---|
| `get_playback_ring` | `playback_ring` | `path`, `sample_rate`, `channels`, `capacity`, `format` (`f32le`); `path` is null when not publishing |

---

### `ARDY`

Autoregressive motion diffusion (`named_pipes.ardy`). The server is a stateless evaluator; the client owns session state and drives the denoising loop. Tensors travel as `{"b64": ..., "shape": [...], "dtype": "float32"}`. Every command accepts an optional `req_id` that the server echoes on its reply. See [`ardy/README.md`](../ardy/README.md).

| Command | Reply event | Description |
|---|---|---|
| `model_info` | `model_info` | Model dimensions |
| `tokenize` | `tokenized` | Motion frames → hybrid tokens |
| `detokenize` | `detokenized` | Hybrid tokens → motion frames |
| `requantize` | `requantized` | Re-quantize latent body channels |
| `denoise` | `denoised` | One sampler step |

Errors come back as an `error` event carrying the same `req_id`.

---

### `MOTION`

One motion interface for every motion model (`named_pipes.motion`). A pose is a root position `[3]` plus one unit XYZW quaternion per joint `[J,4]`, relative to the parent, in a right-handed +Y-up world in metres. Tensors travel as `{"b64": ..., "shape": [...], "dtype": "float32"}` (`named_pipes.tensors`). `req_id` is the envelope field `base` describes. See [`motion/README.md`](../motion/README.md).

| Command | Reply event | Description |
|---|---|---|
| `motion_info` | `motion_info` | Skeleton, fps and what the model accepts (text, context poses, constraint kinds, free timing, frame range) |
| `synthesize` | `synthesized` | Next frames from optional context poses, prompt and `pose` constraints |

A request the model cannot honour is answered with `error` (`cmd`, `message`) and generates nothing.
