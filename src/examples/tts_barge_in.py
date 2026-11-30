"""
© 2025–2026, Stefan Webb. Some Rights Reserved.

Except where otherwise noted, this work is licensed under a
Creative Commons Attribution-ShareAlike 4.0 International License
https://creativecommons.org/licenses/by-sa/4.0/deed.en

Barge-in: stop the TTS server as soon as the user starts talking.

Subscribes to the STT server's ``speech_start`` event and sends ``cancel``
to the TTS server. While the TTS is speaking, STT output is ignored so the
assistant does not transcribe its own voice (a half-duplex stand-in until
echo cancellation exists).

    cpipe --serve tts                    # Terminal 1
    cpipe --serve stt                    # Terminal 2
    python src/examples/tts_barge_in.py  # Terminal 3
    cpipe tts speak -d "A long answer you can interrupt by speaking." --no-wait
"""

import threading

from named_pipes.tools.client import ToolClient


def main():
    tts = ToolClient("tts")
    stt = ToolClient("stt")
    speaking = threading.Event()

    @tts.on("speech_start")
    def _(msg):
        speaking.set()
        print(f"[tts] speaking {msg.get('utterance_id')}")

    @tts.on("speech_end")
    def _(msg):
        speaking.clear()
        how = "interrupted" if msg.get("interrupted") else "finished"
        print(f"[tts] {how} {msg.get('utterance_id')}")

    @stt.on("speech_start")
    def _(_msg):
        if speaking.is_set():
            print("[stt] user started talking -> cancel TTS")
            tts.send_command("cancel")

    @stt.on("speech")
    def _(msg):
        if not speaking.is_set():
            print(f"[stt] {msg.get('text', '')}")

    with tts, stt:
        stt.send_command("start")
        print("Listening. Ctrl+C to quit.")
        try:
            threading.Event().wait()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
