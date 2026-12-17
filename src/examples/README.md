# Examples

Runnable examples showing how to use the named-pipe servers.

For most purposes the servers are started with `cpipe --serve <type>`. The `minimal_server.py` script is included for cases where you need a standalone Python process (e.g. no `cpipe` on PATH, or debugging).

## Files

| File | Servers required | What it does |
|---|---|---|
| `chat_client.py` | `cpipe --serve chat` | Sends one streaming and one blocking inference request to the LLM server and prints the replies |
| `tts_client.py` | `cpipe --serve chat` + `cpipe --serve tts` | Streams a chat query to the LLM server and forwards each token to the TTS server for real-time speech synthesis |
| `stt_client.py` | `cpipe --serve stt` | Subscribes to the STT server and prints transcribed tokens and VAD events until Ctrl+C |
| `minimal_server.py` | *(none)* | Minimal standalone STT server — equivalent to `cpipe --serve stt` |
| `tts_barge_in.py` | `cpipe --serve tts` + `cpipe --serve stt` | Cancels TTS speech when the STT server hears the user start talking (barge-in) |
| `voice_cockpit.py` | `cpipe --serve stt` + `chat` + `tts`, or none with `--simulate` | Full-screen voice agent that shows the pipeline at work: word timings, end-of-turn decisions, a latency waterfall, barge-in and the pipe traffic |
| `voice_sim.py` | *(none)* | Scripted stand-ins for the STT, chat and TTS servers (no microphone or models), used by `voice_cockpit.py --simulate` |
| `demo_server.py` | *(none)* | Minimal custom `ToolServer` with a `greet` command, for trying `cpipe` or a client against |
| `ardy_stub_server.py` | *(none)* | Stub `ardy` server using trivial arithmetic — exercises `ArdyClient` over real FIFOs without a model; takes an optional tool name (default `ardy`) |

## Running

Start servers first (each in its own terminal), then run the client.

### LLM chat

```bash
cpipe --serve chat          # Terminal 1
python src/examples/chat_client.py  # Terminal 2
```

### LLM → TTS pipeline (spoken output)

```bash
cpipe --serve chat          # Terminal 1
cpipe --serve tts           # Terminal 2
python src/examples/tts_client.py   # Terminal 3
```

### Speech-to-text

```bash
cpipe --serve stt           # Terminal 1
python src/examples/stt_client.py   # Terminal 2
```

### Barge-in

```bash
cpipe --serve tts                    # Terminal 1
cpipe --serve stt                    # Terminal 2
python src/examples/tts_barge_in.py  # Terminal 3
cpipe tts speak -d "A long answer you can interrupt by speaking." --no-wait
```

### Voice cockpit

A voice agent that draws what the pipeline is doing while you talk to it.

![Voice cockpit](../../docs/images/voice-cockpit.svg)

Try it first with scripted servers. It needs no microphone, speakers or models:

```bash
python src/examples/voice_cockpit.py --simulate
```

A scripted user holds a short conversation that shows each feature once: word timings, a mid-sentence pause that the turn model holds open, and a barge-in. Press `t` to swap the turn detector to `silence` on the running server. On the next pass the same pause splits the sentence in two, the agent answers too early, and the latency waterfall grows.

Then run it against the real servers:

```bash
cpipe --serve stt --turn smart-turn     # Terminal 1
cpipe --serve tts                       # Terminal 2
# Terminal 3: the LLM, with reasoning off and short replies
cpipe --serve chat --chat-json '{"template_kwargs": {"enable_thinking": false}, "backend_kwargs": {"max_tokens": 256}}'
python src/examples/voice_cockpit.py    # Terminal 4
```

The chat flags matter for speech. The default model reasons before it answers, and with `mlx-lm` that reasoning arrives as ordinary tokens, so the agent would read it aloud. `enable_thinking: false` turns it off, and `max_tokens` keeps a rambling reply from tying up the server.

| Key | Action |
|---|---|
| `m` | Open or close the microphone (`start` / `pause`) |
| `b` | Barge-in on or off |
| `t` | Swap the turn detector between `silence` and `--turn-model` (`set_pipeline`) |
| `i` | Interrupt the agent (`cancel`) |
| `r` | Replay the last turn's word timings in time |
| `c` | Clear the conversation |
| `q` | Quit |

The cockpit pings each server every 2 seconds. A server that has sent nothing for 6 seconds, or says it is stopping, is shown as down: the banner turns red, any turn that was waiting on it is released, and commands are no longer written to its dead pipe. When the server is started again the cockpit reconnects by itself and, for the STT server, reopens the microphone. A server that reports `loading` is given two minutes, because the STT server cannot answer while it swaps pipelines.

After a barge-in the model is told what the user heard of the reply, not all of what it wrote: the TTS server reports the text that had been played (`spoken_text`), the conversation shows the rest struck out, and the user's next message to the model starts with a note that they interrupted. Barge-in is off by default with real servers. Without echo cancellation the microphone hears the speakers, so the agent would interrupt itself. Wear headphones and pass `--barge-in` (or press `b`). While it is off, anything the STT server hears during a reply is ignored.

Add `--align` to the STT server (`cpipe --serve stt --align`) to see the forced aligner refine the recognizer's word times after each turn.

`python src/examples/voice_sim.py` runs the scripted servers on their own (`/tmp/tool-sim-stt`, `-sim-chat`, `-sim-tts`) for trying other clients or `cpipe` against them.

### Custom tool server

```bash
python src/examples/demo_server.py           # Terminal 1 (/tmp/tool-demo)
cpipe demo greet -j '{"name": "Ada"}'        # Terminal 2 → Hello, Ada!
```
