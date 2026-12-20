# tts: speak text aloud

The `tts` server speaks text through the machine's speakers in real time.

Full reference, every field and event: `cpipe tts get_help`.

## Start the server

```bash
cpipe --serve tts > /tmp/tts.log 2>&1 &                    # Kokoro, the default
cpipe --serve tts --tts-model phonon --tts-voice <voice> > /tmp/tts.log 2>&1 &
cpipe --serve tts --no-speakers > /tmp/tts.log 2>&1 &      # no local playback
cpipe tts get_state                                        # loading, then idle
cpipe --tts-models                                         # the model catalogue, with licences
cpipe --models tts                                         # the same models: vetted or not, pinned revision
```

Packages: `pip install "named-pipes[tts]"`. Check the `COMMERCIAL` column of `cpipe --tts-models` before using a model for commercial work: some weights are non-commercial.

## Speak

```bash
cpipe tts speak "Build finished."                                   # one whole utterance
cpipe tts speak "Build finished." -j '{"voice": "af_bella", "speed": 1.1}'   # optional: voice, lang, speed
cpipe tts cancel                                                    # stop speaking now
cpipe tts is_speaking                                               # true or false
```

`speak` returns as soon as the utterance is accepted and prints its id; the audio plays afterwards. Poll `is_speaking` to wait for the end.

To feed text as it is produced (LLM tokens), send chunks and then flush. Neither is answered, so `cpipe` returns at once:

```bash
cpipe tts text "Hello, "
cpipe tts text "world."
cpipe tts flush
```

## Voices and models

```bash
cpipe tts list_voices                                               # voices of the loaded model, and the current one
cpipe tts set_voice -j '{"voice": "af_bella", "lang": "en-gb", "speed": 1.1}'   # any subset
cpipe tts list_models                                               # the catalogue, and the loaded model
cpipe tts clone_voice -j '{"name": "me", "wav": "/abs/ref.wav", "text": "<what the recording says>"}'
```

- The model is fixed when the server starts. To change it, stop the server and start it with another `--tts-model`.
- `clone_voice` works only with models that support cloning. Some need the reference transcript (`text`). Cloned voices are saved under `~/.cache/named-pipes/voices/` and selected with `set_voice`.

## Other commands

```bash
cpipe tts get_metrics            # latency and speed of recent utterances
cpipe tts set_output -j '{"pcm": true}'   # also send audio over the pipe (needs a client that stays subscribed)
cpipe tts get_playback_ring      # where the shared playback audio is published
```

`cpipe` is one-shot, so it cannot receive the `audio`, `speech_start` and `speech_end` broadcasts. A client that needs them is a small `named_pipes.ToolClient` script that stays subscribed.
