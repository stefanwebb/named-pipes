"""
© 2025–2026, Stefan Webb. Some Rights Reserved.

Except where otherwise noted, this work is licensed under a
Creative Commons Attribution-ShareAlike 4.0 International License
https://creativecommons.org/licenses/by-sa/4.0/deed.en

LLM→TTS client: streams a chat query to the LLM server and forwards each
token chunk to the TTS server in real time for speech synthesis.

Requires both servers to be running before starting this client:
    cpipe --serve chat   (listens on /tmp/tool-chat)
    cpipe --serve tts    (listens on /tmp/tool-tts)
"""

import threading

from named_pipes.tools.client import ToolClient

QUERY = [
    {
        "role": "user",
        # "content": "Tell me a short story about a robot learning to paint.",
        "content": "What is your name?",
    }
]


class _LLMClient(ToolClient):
    """Streaming client for the ChatServer protocol."""

    def __init__(self, on_chunk, on_done):
        super().__init__("chat")
        self._on_chunk = on_chunk
        self._on_done = on_done

        @self.on("state_changed")
        def _(msg):
            print(f"[chat] state_changed: {msg.get('state', '')}")

        @self.on("token")
        def _(msg):
            if msg.get("done") is True:
                self._on_done()
            else:
                self._on_chunk(msg.get("text", ""))


class _TTSClient(ToolClient):
    """Client for the TTSServer protocol."""

    def __init__(self):
        super().__init__("tts")
        self.speech_ended = threading.Event()
        self._synth_done = threading.Event()

        @self.on("state_changed")
        def _(msg):
            print(f"[tts] state_changed: {msg.get('state', '')}")

        @self.on("speech_start")
        def _(_msg):
            print("[tts] speaking started")

        @self.on("speech_end")
        def _(_msg):
            print("[tts] speaking ended")
            # speech_end can also fire on a brief underrun between chunks;
            # only finish once the whole utterance has been synthesised.
            if self._synth_done.is_set():
                self.speech_ended.set()

        @self.on("tts_metrics")
        def _(msg):
            print(
                f"[tts] first audio after {msg.get('ttfa_ms')} ms, "
                f"{msg.get('rtfx')}x real time"
            )
            self._synth_done.set()

    def send_text(self, token: str):
        """Send a text chunk to the TTS server."""
        self.send_command("text", data=token)

    def flush(self):
        """Tell the TTS server to synthesise any remaining buffered text."""
        self.send_command("flush")


def main():
    stream_done = threading.Event()

    with _TTSClient() as tts:

        def on_chunk(text: str):
            # print(text, end="", flush=True)
            tts.send_text(text)

        def on_done():
            tts.flush()
            stream_done.set()

        with _LLMClient(on_chunk, on_done) as llm:
            # print("Subscribed to both servers.")
            # print(f"Query: {QUERY[0]['content']!r}\nResponse: ", end="")
            llm.send_command("chat", messages=QUERY)

            stream_done.wait()
            tts.speech_ended.wait()


if __name__ == "__main__":
    main()
