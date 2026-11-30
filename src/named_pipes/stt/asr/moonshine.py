"""© 2025–2026, Stefan Webb. Some Rights Reserved.

Except where otherwise noted, this work is licensed under a
Creative Commons Attribution-ShareAlike 4.0 International License
https://creativecommons.org/licenses/by-sa/4.0/deed.en

Moonshine v2 streaming recognizers (Tiny 34M / Small 123M / Medium 245M,
English, MIT licence) through the ``moonshine-voice`` package's lower-level
``Transcriber`` / ``Stream`` API, so the pipeline — not Moonshine's
``MicTranscriber`` — owns the audio. Runs on the CPU (ONNX Runtime inside
``libmoonshine``); nothing touches Metal.

Model selection: ``model="tiny" | "small" | "medium"`` (default ``medium``),
which loads ``ModelArch.TINY_STREAMING`` / ``SMALL_STREAMING`` /
``MEDIUM_STREAMING`` — the v2 streaming encoders (80 ms lookahead) from
``https://download.moonshine.ai/model/{size}-streaming-en/...``, cached under
``~/Library/Caches/moonshine_voice``. ``model`` may also be a local model
directory, with ``arch=`` naming its architecture (e.g. ``"medium-streaming"``).

How it streams: audio is appended to the stream on every :meth:`accept`
(cheap: the streaming encoder runs incrementally), and every
``update_interval`` seconds of audio a transcription pass re-decodes the
current line. The decoder revises earlier words ("lady" → "lazy dog"), so each
update carries the full hypothesis in ``ASRUpdate.text``. If Moonshine's own
VAD splits one pipeline utterance into several lines, they are joined with
spaces.

Measured on an M5 (16 GB), 7.1 s ``say`` clip, 80 ms chunks, default
``update_interval`` 0.3 s (peak RSS of the whole benchmark process):

======  =====  =========  ========  ==========================
size    RTF    flush      peak RSS  first text (from onset)
======  =====  =========  ========  ==========================
tiny    0.07   4 ms       0.27 GB   ~0.3 s
small   0.17   5 ms       0.62 GB   ~0.3 s
medium  0.28   4 ms       1.0 GB    ~0.3 s
======  =====  =========  ========  ==========================

An earlier run at ``update_interval`` 0.5 s roughly halved RTF. All three
sizes transcribed the test sentence correctly (tiny occasionally renders
numbers as digits, "for 2-7 o'clock"); Medium lower-cases some proper nouns
mid-stream and settles them on the final pass.

Caveats: Moonshine's internal ``transcription_interval`` gate is set to the
same value as ``update_interval``; ``update_interval`` below ~0.1 s mostly
burns CPU. Non-English Moonshine models use the non-commercial Moonshine
Community Licence and are not exposed here.
"""

from __future__ import annotations

import os

import numpy as np

from named_pipes.stt.pipeline.base import SAMPLE_RATE, ASRUpdate, StreamingASR

_SIZES = {
    "tiny": "TINY_STREAMING",
    "small": "SMALL_STREAMING",
    "medium": "MEDIUM_STREAMING",
}


class MoonshineV2ASR(StreamingASR):
    """Options:

    update_interval: seconds of audio between transcription passes (0.3).
    language: catalogue language for downloads (only ``"en"`` has v2 streaming
        models under the MIT licence).
    arch: model architecture string when ``model`` is a local directory.
    options: extra libmoonshine transcriber options (dict of str -> str), e.g.
        ``{"vad_threshold": "0.3"}``.
    lead_pad_ms: silence fed before each utterance's first audio (200). When
        speech starts at the very first sample of a stream, Moonshine's
        line segmentation switches to a punctuated full-line decode that
        tends to hallucinate a trailing "Thank you." on silence; a short lead
        pad avoids it (measured on synthetic speech).
    """

    def __init__(
        self,
        model: str | None = None,
        update_interval: float = 0.3,
        language: str = "en",
        arch: str | None = None,
        options: dict | None = None,
        lead_pad_ms: int = 200,
        **_options,
    ):
        self.model = model or "medium"
        self.update_interval = float(update_interval)
        self.language = language
        self.arch = arch
        self.extra_options = dict(options or {})
        self.lead_pad = int(SAMPLE_RATE * int(lead_pad_ms) / 1000)
        self.latency_ms = int(round(self.update_interval * 1000))
        self._tr = None
        self._stream = None
        self._since = 0.0
        self._text = ""
        self._fed = False

    def load(self) -> None:
        from moonshine_voice import (
            ModelArch,
            get_model_for_language,
            string_to_model_arch,
        )
        from moonshine_voice.transcriber import Transcriber

        key = self.model.lower()
        if key in _SIZES:
            path, arch = get_model_for_language(
                wanted_language=self.language,
                wanted_model_arch=getattr(ModelArch, _SIZES[key]),
            )
        elif os.path.isdir(os.path.expanduser(self.model)):
            if not self.arch:
                raise ValueError("arch= is required when model is a directory")
            path, arch = os.path.expanduser(self.model), string_to_model_arch(self.arch)
        else:
            raise ValueError(
                f"model must be tiny|small|medium or a directory, got {self.model!r}"
            )
        opts = {"transcription_interval": self.update_interval, **self.extra_options}
        self._tr = Transcriber(model_path=path, model_arch=arch, options=opts)
        self.model_path = path
        self.model_arch = arch.name
        self.reset()
        # Warm-up pass: first inference allocates ORT buffers.
        self.accept(np.zeros(SAMPLE_RATE // 2, dtype=np.float32))
        self.flush()
        self.reset()

    def _close_stream(self) -> None:
        if self._stream is not None:
            try:
                self._stream.close()
            except Exception:
                pass
            self._stream = None

    def reset(self) -> None:
        self._text = ""
        self._since = 0.0
        if self._tr is None:
            return
        if self._stream is not None and not self._fed:
            return  # already fresh
        self._close_stream()
        # A huge update_interval disables the Stream's implicit passes in
        # add_audio(); we decide when to transcribe.
        self._stream = self._tr.create_stream(update_interval=1e9)
        self._stream.start()
        self._fed = False

    def close(self) -> None:
        self._close_stream()
        if self._tr is not None:
            self._tr.close()
            self._tr = None

    def _update(self, transcript) -> list[ASRUpdate]:
        if transcript is None:
            return []
        parts = [
            ln.text.strip() for ln in transcript.lines if ln.text and ln.text.strip()
        ]
        new = " ".join(parts)
        if new == self._text:
            return []
        self._text = new
        return [ASRUpdate(text=new)]

    def accept(self, audio: np.ndarray) -> list[ASRUpdate]:
        if self._stream is None:
            raise RuntimeError("call load() first")
        a = np.asarray(audio, dtype=np.float32).reshape(-1)
        if a.size == 0:
            return []
        if not self._fed and self.lead_pad:
            a = np.concatenate([np.zeros(self.lead_pad, dtype=np.float32), a])
        self._stream.add_audio(a.tolist(), SAMPLE_RATE)
        self._fed = True
        self._since += a.size / SAMPLE_RATE
        if self._since < self.update_interval:
            return []
        self._since = 0.0
        return self._update(self._stream.update_transcription(0))

    def flush(self) -> list[ASRUpdate]:
        if self._stream is None or not self._fed:
            return []
        # stop() finalises the stream and runs the last transcription pass.
        out = self._update(self._stream.stop())
        self._close_stream()
        return out

    def describe(self) -> dict:
        d = super().describe()
        d.update(
            arch=getattr(self, "model_arch", None), update_interval=self.update_interval
        )
        return d
