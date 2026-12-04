# named_pipes.stt

Real-time speech-to-text over a named pipe. The server captures the microphone,
runs it through a configurable **voice pipeline**, and broadcasts transcripts and
turn events to every subscriber.

Pipe: `/tmp/tool-stt`

```
mic ─► echo canceller ─► isolator ─┬─► recognizer (ASR) ─────────────► token / speech events
                                   └─► denoiser ─► VAD ─► end-of-turn ─► speech_start / pause / end
```

- The **echo canceller** removes what the TTS server is playing from the
  microphone, so the agent does not hear itself.
- The **isolator** (target-speaker extraction) feeds both paths.
- The **denoiser** feeds only the VAD and end-of-turn path by default, because
  denoising usually hurts modern recognizers. Set `denoise_asr=True` to feed the
  recognizer too.
- At a mid-turn pause the **end-of-turn** model decides whether the speaker has
  finished. If not, the server sends `speech_pause` and the transcript keeps
  growing in the same turn.
- Every turn reports endpointing and latency figures on `speech_end`.

Defaults: `asr="voxtral"` (vendored Voxtral Mini 4B Realtime, 6-bit MLX),
`vad="silero"`, `turn="silence"`, no denoiser, isolator or echo canceller. That matches the
behaviour before the pipeline existed.

## Components

Every component is optional except the recognizer and VAD. Choose them by name.
`cpipe --stt-components` (or the `list_components` command) prints the live
catalogue with licences, runtimes and cautions.

### Recognizers (`asr`)

| Name | Model | Runtime | Licence |
|---|---|---|---|
| `voxtral` (default) | Voxtral Mini 4B Realtime, vendored decoder | MLX | Apache-2.0 |
| `voxtral-mlx-audio` | Voxtral Mini 4B Realtime via mlx-audio | MLX | Apache-2.0 |
| `nemotron-en` | Nemotron Speech Streaming EN 0.6B (80–1120 ms) | MLX | NVIDIA Open Model |
| `nemotron-3.5` | Nemotron 3.5 ASR Streaming 0.6B, multilingual | MLX | OpenMDW-1.1 |
| `nemotron-unified` | Nemotron/Parakeet Unified 0.6B (160–2080 ms) | MLX | NVIDIA Open Model |
| `parakeet-eou` | Parakeet Realtime EOU 120M, emits `<EOU>` | MLX | NVIDIA Open Model |
| `parakeet-tdt` | Parakeet TDT 0.6B v2/v3, chunked (revises text) | MLX (parakeet-mlx) | CC-BY-4.0 |
| `parakeet-unified` | Parakeet Unified EN 0.6B (240/560/1120 ms) | sherpa-onnx (CPU) | NVIDIA Open Model |
| `nemotron-streaming-sherpa` | Nemotron Speech Streaming 0.6B | sherpa-onnx (CPU) | NVIDIA Open Model |
| `nemotron-3.5-streaming` | Nemotron 3.5 ASR Streaming 0.6B | sherpa-onnx (CPU) | OpenMDW-1.1 |
| `zipformer-en` | icefall streaming Zipformer (upper-case, no punctuation) | sherpa-onnx (CPU) | Apache-2.0 |
| `kroko-en` | Banafo Kroko streaming Zipformer | sherpa-onnx (CPU) | custom (see model card) |
| `moonshine-v2` | Moonshine v2 tiny / small / medium | Moonshine Voice (CPU) | MIT |
| `kyutai` | Kyutai STT 1B en/fr (2.6B en untested) | MLX (moshi-mlx) | CC-BY-4.0 |

### Voice activity detectors (`vad`)

`silero` (default, ONNX), `silero-mlx`, `ten`, `firered`, `sava`, `marblenet`,
`webrtc`, `energy` (dependency-free baseline).

### End-of-turn detectors (`turn`)

| Name | What it does |
|---|---|
| `silence` (default) | The turn ends after `max_silence_ms` of silence |
| `smart-turn` | Smart Turn v3.2 (ONNX, CPU), run at each pause, about 14 ms |
| `smart-turn-mlx` | The same model on MLX, about 5 ms |
| `turn-1-mini` | Streaming 5.4M-parameter model, updated every 160 ms (English) |
| `namo` | Text classifier over the running transcript |
| `sava` | Reads SAVA's turn-ended probability (requires `vad="sava"`) |
| `asr-eou` | Ends the turn when the recognizer emits end-of-utterance (`parakeet-eou`, `kyutai`, sherpa `endpoint=True`) |

### Denoisers (`denoiser`) and isolator (`isolator`)

Denoisers: `dpdfnet`, `dpdfnet-lite`, `gtcrn`, `ulunas`, `rnnoise`, `hush`,
`spectral` (baseline).

Isolator: `voxlock` does target-speaker extraction.
- It enrolls the talker from the call itself after about 3 s of speech, and
  passes audio through untouched until then.
- `enroll()` with a clean clip or the `reset_speaker` command overrides the
  automatic enrollment.

### Echo canceller (`aec`)

`kalman` (`named_pipes.stt.aec`) removes the TTS server's voice from the
microphone, so the VAD does not open a turn on the agent's own speech and users
can interrupt without headphones.

- It reads what the loudspeaker plays from the TTS server's shared-memory
  playback ring (`/tmp/tool-tts.playback.ring`, see `named_pipes.pipes.ring`),
  resamples it to 16 kHz and lines it up with the microphone: by timestamps
  first, then by measuring the echo's delay in the audio (GCC-PHAT).
- A partitioned-block frequency-domain Kalman filter subtracts the predicted
  echo; a residual suppressor removes what a linear model cannot, and refills
  it with noise at the room's level.
- NumPy only. 16 ms delay, about 3% of a core while the agent speaks, close to
  nothing otherwise.
- `aec_options`: `reference` (TTS server name or ring path, default `"tts"`),
  `tail_ms` (192), `suppress` (true), `over` (3.0), `floor_db` (-30),
  `comfort_noise` (true).
- `get_stats` reports `aec`: `erle_db`, `attenuation_db`, `bulk_delay_ms`,
  `realignments`, `rescues`, `restarts` and the reference's state.
- It re-opens the filter when it hears an echo that is not being cancelled
  (sound moved from headphones to the loudspeaker) and starts it over if it
  ever makes the microphone louder.
- Tested on simulated rooms only (`tests/test_stt_aec_*.py`).

### Measured on a 16 GB M5

These numbers come from macOS `say` clips, which are out of domain for most of
these models. Use them to compare components roughly, not as accuracy results.

| Recognizer | RTF | First text | Peak memory | Notes |
|---|---|---|---|---|
| `zipformer-en` / `kroko-en` | 0.01–0.03 | 0.6–1.3 s | 0.3 GB | Fastest |
| `moonshine-v2` medium | 0.28 | 0.48 s | 1.0 GB | `tiny` is 0.07 RTF, 0.27 GB |
| `nemotron-3.5` (560 ms) | 0.07 | 0.64 s | 0.9 GB | Cased and punctuated |
| `nemotron-en` (160 ms) | 0.24 | 0.48 s | 2.5 GB | fp32 checkpoint |
| `parakeet-eou` | 0.10 | 0.56 s | 0.4 GB | Lowercase; `<EOU>` ends the turn 0.5–0.9 s after the last word |
| `parakeet-unified` (560 ms) | 0.51 | 1.0 s | 1.6 GB | |
| `kyutai` 1B | 0.33 | 0.88 s | 2.2 GB | End-of-speech fires 0.2–0.6 s after the last word |

| Denoiser | SI-SDR gain, white / babble at 5 dB | Delay | RTF |
|---|---|---|---|
| `dpdfnet` | +11.8 / +5.6 dB | 60 ms | 0.09 |
| `ulunas` | +10.5 / +4.2 dB | 32 ms | 0.04 |
| `gtcrn` | +9.8 / +2.8 dB | 32 ms | 0.04 |
| `rnnoise` | +7.3 / +1.9 dB | 32 ms | 0.06 |

VoxLock, with a competing talker at 0 dB:
- After enrollment, SI-SDR goes from 2.3 to 17.2 dB and the competitor is cut
  by 31 dB.
- It costs about half a CPU core.

## Classes

### `STTServer`

`ToolServer` subclass. Implements the `stt` interface (`named_pipes.interfaces.stt.STT`).
With `preload=True` (the default) the pipeline loads in a background thread at
construction. During that time the state is `loading`, and the device commands
work immediately.

**Commands**

| Command | Args | Description |
|---|---|---|
| `start` | — | Start or resume listening on the microphone |
| `pause` | — | Stop listening; finish transcribing audio already received |
| `list_devices` | — | List available audio input devices |
| `get_device` | — | Get the audio input device used by the current stream |
| `set_device` | `device: str` | Set the audio input device (index or name substring) |
| `get_pipeline` | — | Current components and parameters |
| `set_pipeline` | any `PipelineConfig` field | Swap components or parameters on a live server. Fields not given are kept. It pauses, reloads, then resumes |
| `list_components` | `kind?` | Registry catalogue, optionally for one kind |
| `reset_speaker` | — | Make the isolator forget the enrolled speaker |
| `get_stats` | — | Cumulative per-stage compute and RTF; `aec` measurements when an echo canceller runs |

**Broadcast events**

| Event | When |
|---|---|
| `speech_start` | The VAD opens a turn |
| `token` | One transcribed fragment (`text`) |
| `speech` | Running transcript for the turn (`text`). `revised: true` when the recognizer rewrote earlier text. `words` with per-word timings, tagged `words_source`: `asr` (live, from the recognizer) or `aligner` (refined) |
| `speech_pause` | A pause happened but the turn was judged incomplete (`turn_prob`, `silence_ms`) |
| `speech_resume` | Speech continued after a `speech_pause` |
| `speech_end` | The turn is complete and its final text has been sent (fields below) |

`speech_end` fields:
- `reason`: one of `silence`, `turn_model`, `asr_eou`, `max_length`, `stream_end`
- `turn_prob`, `text`, `abs_start`, `abs_end`, `speech_ms`
- `endpoint_ms`: silence between the last voiced frame and the decision
- `first_token_ms`, `flush_ms`, `asr_compute_ms`, `turn_compute_ms`, `pauses`
- `asr_words`: the recognizer's final word timings (absolute epoch seconds), when it emits timings

**Response events**

| Event | Sent in reply to | Fields |
|---|---|---|
| `devices` | `list_devices` | `devices: list` of `{index, name, channels}` |
| `device` | `get_device` / `set_device` | `device: int \| None` |
| `pipeline` | `get_pipeline` / `set_pipeline` | `pipeline`, `config`, `loaded` |
| `components` | `list_components` | `components: {kind: {name: spec}}` |
| `speaker_reset` | `reset_speaker` | — |
| `stats` | `get_stats` | `stats` |

---

### `STTConfig`

Extends `PipelineConfig` (`named_pipes.stt.pipeline`) with server-level settings.

| Field | Default | Description |
|---|---|---|
| `asr` / `vad` / `turn` | `"voxtral"` / `"silero"` / `"silence"` | Component names |
| `denoiser` / `isolator` / `aec` | `None` | Optional component names |
| `<kind>_model` | `None` | Override the component's default model |
| `<kind>_options` | `{}` | Extra constructor kwargs for the component |
| `denoise_asr` | `False` | Also feed denoised audio to the recognizer |
| `vad_threshold` | `0.5` | Speech probability threshold |
| `vad_onset_ms` | `64` | Continuous speech needed to open a turn |
| `pause_ms` | `200` | Silence after which the end-of-turn model is consulted |
| `max_silence_ms` | `None` | Silence that always closes the turn (`None` means 1000 ms for `turn="silence"`, otherwise 2500 ms) |
| `turn_threshold` | `0.5` | Turn-complete probability needed to close the turn at a pause |
| `pre_roll_ms` | `320` | Audio kept from before the onset |
| `max_turn_s` | `120.0` | Safety cap on one turn's length |
| `device` | `None` | Initial input device (`None` = host default) |
| `align` | `False` | Attach per-word forced-alignment timestamps to `speech` events |
| `aligner` | `"qwen3"` | Forced aligner for `align=True`: `qwen3`, `qwen3-8bit`, `ctc-en`, `mms` |
| `aligner_model` / `aligner_options` | `None` / `{}` | Override the aligner's model; constructor options (e.g. `{"language": "fr"}`) |
| `preload` | `True` | Load the pipeline in the background at construction |
| `verbose` | `True` | Print loading, status and per-turn latency |

Legacy keys are still accepted:
- `model_path` maps to `asr_model`.
- `temperature` goes into `asr_options`.
- `vad_onset` and `vad_offset`, counted in 32 ms frames, map to `vad_onset_ms` and `max_silence_ms`.
- `align_model` maps to `aligner_model`; `align_language` goes into `aligner_options["language"]`.

---

### `STTState`

```python
class STTState(Enum):
    READY = "ready"  # constructed, mic not yet started
    LOADING = "loading"  # pipeline loading
    LISTENING = "listening"
    TRANSCRIBING = "transcribing"
    PAUSED = "paused"
    ERROR = "error"
```

## Launching

### From the CLI

```bash
cpipe --serve stt                                            # defaults
cpipe --serve stt --asr nemotron-3.5 --turn smart-turn-mlx   # lower-latency English
cpipe --serve stt --asr parakeet-eou --turn asr-eou --denoiser dpdfnet
cpipe --stt-components                                       # list everything
```

### From Python

```python
from named_pipes.stt import STTServer, STTConfig

config = STTConfig(asr="nemotron-3.5", turn="smart-turn-mlx", isolator="voxlock")
with STTServer(config) as server:
    server.listen().wait()
```

### Offline, without a server

`VoicePipeline` runs the same pipeline over a file, which is useful for tests and
comparisons:

```python
from named_pipes.stt.pipeline import PipelineConfig, VoicePipeline

pipe = VoicePipeline(
    PipelineConfig(asr="moonshine-v2", vad="silero", turn="smart-turn")
)
result = pipe.run_file("clip.wav", trailing_silence_ms=1500)
```

### Comparing pipelines

```bash
python -m named_pipes.stt.bench clip.wav --ref "expected words" \
    --asr voxtral,nemotron-3.5 --vad silero,ten --turn silence,smart-turn
python -m named_pipes.stt.bench data/*.wav --noise cafe.wav --snr 5 \
    --denoiser none,dpdfnet --json results.json
```

The bench reports WER, RTF and per-turn latency for every combination. It loads
one combination at a time.

### Via `launch.py`

`named_pipes.stt.launch` is the subprocess entry point used by the TUI. It reads
a JSON-serialised `STTConfig` from `argv[1]`. The TUI launcher has a selector for
each component.

## Setup notes

- Each component needs its own package; the `requires` column of
  `cpipe --stt-components` lists them. Weights download on first use, into the
  Hugging Face cache or `~/.cache/named_pipes/`.
- **Kyutai:** moshi-mlx pins an old `huggingface-hub`. Choose one setup:
  - Install in-process with `uv pip install --no-deps moshi-mlx==0.3.0 sentencepiece`.
  - Or run a pinned venv as a worker process:
    ```bash
    uv venv -p 3.12 ~/.venvs/kyutai
    uv pip install -p ~/.venvs/kyutai/bin/python moshi-mlx==0.3.0
    export NAMED_PIPES_KYUTAI_PYTHON=~/.venvs/kyutai/bin/python
    ```
- **turn-1-mini:** the barge-in output needs the PyTorch backend, from the
  `p99turn` wheel published in the model repo. The default ONNX backend doesn't.
- **Memory:** pick one large MLX recognizer per process.
  - Voxtral's peak footprint is about 8 GB, Metal buffers included (3.5 GB RSS).
  - `nemotron-en` uses about 2.5 GB.
  - `voxtral-mlx-audio` (3.1 GB of weights) needs an uncontended GPU and is
    untested on 16 GB machines.
- **Voxtral flush latency:** about 570 ms per turn. It comes from 17 tokens of
  right padding that drain the delayed text stream. Fewer tokens truncate the
  end of the turn (for example "555-1234" became "555-12" at 12 tokens), so
  keep the default.

## Licence cautions

- **`ten` VAD:** Apache-2.0 plus a clause that forbids deployments competing
  with Agora.
- **`marblenet` and the NVIDIA models:** NVIDIA Open Model License, which is not
  OSI-approved.
- **`nemotron-3.5`:** OpenMDW-1.1.
- **`kroko-en`:** a custom licence.
- **CC-BY-4.0 models (Parakeet TDT, Kyutai):** require attribution.
- **`hush`:** downloads a prebuilt native library. It is pinned by SHA-256 and
  built for macOS arm64 only.
- **`mms` aligner:** MMS-FA weights are CC-BY-NC-4.0 (non-commercial). Use
  `ctc-en` or `qwen3` commercially.
- **`ctc-forced-aligner`** (optional Viterbi speed-up): the Deskpai licence asks
  for attribution and the licence file when redistributed. `num2words`
  (number normalisation, optional) is LGPL.

## Wire example

```
→ {"pid": 123, "cmd": "set_pipeline", "asr": "nemotron-3.5", "turn": "smart-turn-mlx"}
← {"event": "state_changed", "state": "loading"}
← {"event": "state_changed", "state": "ready"}
← {"event": "pipeline", "pipeline": {...}, "config": {...}, "loaded": true}
→ {"pid": 123, "cmd": "start"}
← {"event": "state_changed", "state": "listening"}
← {"event": "speech_start"}
← {"event": "token", "text": "I'd like to book"}
← {"event": "speech", "text": "I'd like to book"}
← {"event": "speech_pause", "turn_prob": 0.12, "silence_ms": 200}
← {"event": "speech_resume"}
← {"event": "token", "text": " a table for two."}
← {"event": "speech", "text": "I'd like to book a table for two."}
← {"event": "speech_end", "reason": "turn_model", "turn_prob": 0.97, "endpoint_ms": 220, ...}
→ {"pid": 123, "cmd": "pause"}
```

For continuous transcription in client code, subscribe directly using `ToolClient`
rather than `cpipe` (which is designed for one-shot use):

```python
import threading

from named_pipes.tools import ToolClient

with ToolClient("stt") as client:

    @client.on("speech")
    def _(m):
        print(f"\r{m['text']}", end="", flush=True)

    @client.on("speech_end")
    def _(m):
        print()

    client.send_command("start")
    try:
        threading.Event().wait()  # run until Ctrl+C
    except KeyboardInterrupt:
        client.send_command("pause")
```

## Word timings

Word timestamps come from two places, following the "two-tier refine" pattern:

1. **The recognizer, live.** Recognizers with `emits_timings` attach per-token
   times to their output. The server groups them into words and sends `speech`
   events with `words` and `words_source: "asr"` as the transcript grows; the
   final list is also in `speech_end` as `asr_words`.
2. **A forced aligner, after the fact** (`align=True`, below). It replaces the
   live timings with `words_source: "aligner"`.

Recognizer timings are good for word **starts**. Most models emit a token
after hearing the word, so their word **ends** are early (about 250–300 ms);
use an aligner when ends matter. Each recognizer has a signed
`timing_offset_ms` option, calibrated at its registry defaults.

Measured on clips of single macOS `say` words joined with known gaps (exact
labels; out of domain, so treat as a rough ranking):

| Recognizer | Word-start error (mean) | Starts within 100 ms |
|---|---|---|
| `kroko-en` | 44 ms | 90% |
| `zipformer-en` | 45 ms | 93% |
| `kyutai` 1B | 50 ms | 91% |
| `nemotron-unified` | 58 ms | 91% |
| `parakeet-tdt` | 64 ms | 86% (the only one with accurate ends: 105 ms) |
| `parakeet-unified`, `nemotron-3.5-streaming` | 83–93 ms | 67–74% |
| `voxtral` | 91 ms | 57% |
| `nemotron-3.5`, `nemotron-en`, `nemotron-streaming-sherpa`, `parakeet-eou` | 113–148 ms | 32–56% |

No timings: `voxtral-mlx-audio`, and `moonshine-v2` unless
`word_timestamps=True` (needs an extra model download; uncalibrated).

## Per-word timestamps (forced alignment)

Set `align=True` (or `cpipe --serve stt --aligner NAME`) to attach per-word
absolute timestamps to `speech` events. The server re-aligns the
utterance-so-far on each word boundary (coalesced, in a background thread)
plus once at `speech_end`. The aligner runs in a spawned child process
(`named_pipes.stt.aligner_process`), because two threads driving Metal in one
process hang.

| `aligner` | Model | Licence | Notes |
|---|---|---|---|
| `qwen3` (default) | Qwen3-ForcedAligner-0.6B 4-bit, MLX | Apache-2.0 | 11 languages, 80 ms grid, ≤300 s; weakest in noise |
| `qwen3-8bit` | same, 8-bit | Apache-2.0 | no measured accuracy gain over 4-bit |
| `ctc-en` | wav2vec2-base-960h, CPU | Apache-2.0 | English; noise-robust |
| `mms` | MMS-FA 300M, CPU | CC-BY-NC-4.0 | 1,130 languages via uroman; most accurate here; non-commercial |

`ctc-en` and `mms` need `pip install "named-pipes[align]"`
(`ctc-forced-aligner` optionally speeds up their Viterbi step). Download weights
once, e.g. `hf download mlx-community/Qwen3-ForcedAligner-0.6B-4bit`.

Every aligner returns one timing per whitespace word of the transcript,
spelled as given (numbers and punctuation are normalised internally and mapped
back), then applies `named_pipes.stt.align.postprocess`: outlier repair
(`repair=False` to disable) and a calibrated per-model offset (`offset_ms`,
`end_offset_ms`). Batch alignment of files: `python -m named_pipes.stt.align`.

Accuracy on the same labelled clips (word-start / word-end error in ms, after
postprocessing):

| `aligner` | Clean | White noise 10 dB | White noise 0 dB | Speed (ms per s of audio) |
|---|---|---|---|---|
| `qwen3` | 28 / 32 | 49 / 117 | 152 / 284 | 10 (MLX) |
| `ctc-en` | 34 / 36 | 34 / 44 | 35 / 72 | 13 (CPU) |
| `mms` | 25 / 44 | 26 / 43 | 39 / 68 | 37 (CPU) |

Qwen3 is fastest and best on clean audio but degrades sharply in noise (a few
words more than 1 s off at 0 dB); the CTC aligners barely move.

`speech` events then include a `words` array:

    {"event": "speech", "text": "hello world", "words_source": "aligner",
     "words": [{"word": "hello", "start": 1750540000.080, "end": 1750540000.480},
               {"word": "world", "start": 1750540000.560, "end": 1750540000.800}]}

`start`/`end` are absolute Unix epoch seconds (millisecond precision). If
alignment is disabled or the model is unavailable, `speech` events carry only
the recognizer's own timings (`words_source: "asr"`, where supported) and
transcription is unaffected.

## Batch alignment

`python -m named_pipes.stt.align` aligns whole files with any aligner:

```bash
python -m named_pipes.stt.align talk.wav --text-file talk.txt --format srt
python -m named_pipes.stt.align clips/*.wav --aligner ctc-en --format ctm   # sibling .txt transcripts
python -m named_pipes.stt.align meeting.wav --asr parakeet-tdt -o meeting.json  # no transcript
```

- **Transcript:** `--text`, `--text-file`, a sibling `<audio>.txt`, or else the
  recognizer given by `--asr`.
- **Long audio** (over the aligner's limit, or `--max-chunk-s`) is cut at the
  longest silences found by `--vad` (default `silero`). With a known
  transcript, a recognizer pass (`--asr`) decides which words fall in which
  chunk; the known words are what get aligned.
- **Output:** `--format json|srt|vtt|ctm|tsv`, to stdout for one file or
  `<audio>.<format>` beside each file.

From Python: `named_pipes.stt.align.batch.align_audio(audio, aligner, text, asr=..., vad=...)`.

## Legacy Moonshine server

`named_pipes/stt/server_moonshine.py` is the older standalone Moonshine-backed
server. It is superseded by `asr="moonshine-v2"` in the pipeline, and is not
wired into `__init__.py` or `launch.py`.
