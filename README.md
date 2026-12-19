<h1><img src="https://raw.githubusercontent.com/stefanwebb/named-pipes/main/docs/favicon.svg" alt="" width="40" height="40" align="top">&nbsp;named-pipes</h1>

<p>
  <a href="https://named-pipes.mintlify.site/"><img src="https://img.shields.io/badge/Docs-0D9488?style=for-the-badge" alt="Docs" height="36"></a>
  &nbsp;
  <a href="https://named-pipes.mintlify.site/quickstart"><img src="https://img.shields.io/badge/Quickstart-0F766E?style=for-the-badge" alt="Quickstart" height="36"></a>
</p>

Run each local AI model in its own persistent process, and connect them with low-latency named pipes.

An LLM, a speech recognizer and a voice synthesizer each load once and stay resident. Your code talks to them through a pair of FIFOs on the same machine: no network stack, and a crash in one model leaves the others running.

## Demo

A voice agent built from three model servers: speech-to-text, an LLM and text-to-speech. The cockpit shows word timings as you speak, the end-of-turn decision, the latency from your last word to the first audio, and a barge-in.

<a href="https://named-pipes.mintlify.site/#see-it-run"><img src="https://raw.githubusercontent.com/stefanwebb/named-pipes/main/docs/images/voice-cockpit.gif" alt="The voice cockpit: a conversation on the left, with end-of-turn, latency and word-timing panels on the right and the pipe traffic below" width="100%"></a>

**[▶ Watch it with sound](https://named-pipes.mintlify.site/#see-it-run)**

This is the scripted run, which needs no microphone or models. Its servers are silent, so the voices in the recording were added afterwards. Try it yourself:

```bash
git clone https://github.com/stefanwebb/named-pipes && cd named-pipes
pip install -e .
python src/examples/voice_cockpit.py --simulate
```

## Use it

```bash
pip install "named-pipes[llm]"

# Terminal 1: load an LLM once and keep it resident
cpipe --serve chat

# Terminal 2: talk to it
cpipe chat chat -j '{"messages": [{"role": "user", "content": "Hello!"}]}'
```

The [documentation](https://named-pipes.mintlify.site/) has the rest: the [quickstart](https://named-pipes.mintlify.site/quickstart), [why one process per model](https://named-pipes.mintlify.site/concepts/why-named-pipes), the [chat, speech and motion servers](https://named-pipes.mintlify.site/servers/overview), [batch transcription of audio and video files](https://named-pipes.mintlify.site/servers/stt-batch) with Premiere and caption output, [building a voice agent](https://named-pipes.mintlify.site/guides/voice-agent), the [Python](https://named-pipes.mintlify.site/guides/python-client) and [C#](https://named-pipes.mintlify.site/guides/csharp-client) clients, the [protocol](https://named-pipes.mintlify.site/concepts/protocol) and the [Claude Code skill](https://named-pipes.mintlify.site/guides/claude-code).
