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
| `demo_server.py` | *(none)* | Minimal custom `ToolServer` with a `greet` command, for trying `cpipe` or a client against |
| `ardy_stub_server.py` | *(none)* | Stub `ardy` server using trivial arithmetic — exercises `ArdyClient` over real FIFOs without a model |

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

### Custom tool server

```bash
python src/examples/demo_server.py           # Terminal 1 (/tmp/tool-demo)
cpipe demo greet -j '{"name": "Ada"}'        # Terminal 2 → Hello, Ada!
```
