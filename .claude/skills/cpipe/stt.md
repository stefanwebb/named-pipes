# stt: transcribe the microphone live

The `stt` server captures the microphone, transcribes it as it is spoken and detects the end of each turn. For a recorded file, use `stt-batch` instead ([stt-batch.md](stt-batch.md)).

Full reference, every field and event: `cpipe stt get_help`.

## Start the server

```bash
cpipe --serve stt > /tmp/stt.log 2>&1 &
cpipe stt get_state              # loading, then ready
cpipe --stt-components           # every recognizer, VAD, turn detector, denoiser, isolator, echo canceller and aligner
```

Packages: `pip install "named-pipes[stt]"`. Options that choose the pipeline:

```bash
cpipe --serve stt --asr nemotron-en --turn smart-turn --denoiser gtcrn
cpipe --serve stt --aec kalman           # remove the TTS server's voice from the microphone
cpipe --serve stt --align                # per-word timestamps (--aligner NAME picks the aligner)
cpipe --serve stt --stt-json '{"pause_ms": 150, "max_silence_ms": 800}'   # any other STTConfig field
```

## Control it

```bash
cpipe stt list_devices                       # input devices
cpipe stt set_device -j '{"device": 2}'      # an index or part of a name
cpipe stt start                              # open the microphone: state listening
cpipe stt pause                              # close it: state paused
cpipe stt get_pipeline                       # the loaded components
cpipe stt set_pipeline -j '{"vad": "ten"}'   # swap a component; the server pauses, reloads, resumes
cpipe stt list_components -j '{"kind": "asr"}'
cpipe stt get_stats                          # live measurements, including the echo canceller's
cpipe stt reset_speaker
```

States: `loading`, `ready`, `listening`, `transcribing`, `paused`, `error`.

## Reading the transcript

Transcripts are broadcasts, and `cpipe` exits after one answer, so it cannot show them. Use a short script that stays subscribed:

```python
import threading
from named_pipes.tools.client import ToolClient

done = threading.Event()
with ToolClient("stt") as client:

    @client.on("speech_end")          # one per finished turn
    def _(msg):
        print(msg["text"], flush=True)
        done.set()

    client.send_command("start")
    done.wait(60)
    client.send_command("pause")
```

| Event | Fields | Meaning |
|---|---|---|
| `speech_start` | | A turn began |
| `speech` | `text`, optional `words` | The running transcript of the turn; use it for live captions |
| `speech_pause`, `speech_resume` | | A pause inside a turn, and its end |
| `speech_end` | `text`, `reason` | The turn is complete; `text` is final |

Only text comes over the pipe, never audio. `src/examples/stt_client.py` in the repository is a complete client.
