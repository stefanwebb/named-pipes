"""© 2025–2026, Stefan Webb. Some Rights Reserved.

Except where otherwise noted, this work is licensed under a
Creative Commons Attribution-ShareAlike 4.0 International License
https://creativecommons.org/licenses/by-sa/4.0/deed.en
"""

"""Qwen3-ForcedAligner-0.6B on MLX (via mlx-audio).

A non-autoregressive aligner: the Qwen3-Omni audio encoder plus a small LLM
fill timestamp slots between the transcript's words in one forward pass, on an
80 ms grid. Up to 300 s per call, 11 languages, Apache-2.0.

mlx-audio drops punctuation and splits CJK characters into separate units, and
repairs non-monotonic timestamps by nearest-neighbour fill (which leaves
zero-length words behind). :class:`Qwen3Aligner` maps units back to the input
words and, with ``repair=True`` (default), replaces that fill with
:func:`~named_pipes.stt.align.postprocess.repair_timings`, which re-places
outliers between good neighbours at the local speaking rate.

MLX uses Metal: never call ``align`` from a thread other than the one other
MLX models in the process use (the STT server runs it in a child process, see
:mod:`named_pipes.stt.aligner_process`).
"""


import numpy as np

from named_pipes import models
from named_pipes.stt.align import postprocess as pp
from named_pipes.stt.pipeline.base import Aligner, WordTiming

DEFAULT_MODEL = "mlx-community/Qwen3-ForcedAligner-0.6B-4bit"

#: Signed offsets ``(start_ms, end_ms)`` added to the raw timings, per model.
#: Measured on synthetic clips with sample-exact word labels (macOS ``say``
#: words joined by known gaps): median error clean -17 ms start / -16 ms end.
#: Ends run earlier still in noise (-100 ms at 10 dB SNR) while the start bias
#: turns positive (+3 ms at 10 dB, +20-35 ms at 0 dB), and starts sit on the
#: 80 ms grid, so starts are left alone and only ends are shifted.
DEFAULT_OFFSETS: dict[str, tuple[float, float]] = {
    "mlx-community/Qwen3-ForcedAligner-0.6B-4bit": (0.0, 20.0),
    "mlx-community/Qwen3-ForcedAligner-0.6B-8bit": (0.0, 20.0),
}


class Qwen3Aligner(Aligner):
    """Qwen3-ForcedAligner through mlx-audio.

    Options:
        language: name or ISO code (``"English"``, ``"fr"``); default English.
        normalize: spell out numbers and symbols before aligning (default
            False — the model reads digits itself).
        repair: outlier repair (default True). False keeps mlx-audio's own
            monotonicity fix and nothing else.
        offset_ms / end_offset_ms: signed calibration added to starts / ends
            (default: the per-model value in :data:`DEFAULT_OFFSETS`).
    """

    max_audio_s = 300.0
    languages = "zh, en, yue, fr, de, it, ja, ko, pt, ru, es"

    def __init__(
        self,
        model: str | None = None,
        *,
        language: str = "English",
        normalize: bool = False,
        repair: bool = True,
        offset_ms: float | None = None,
        end_offset_ms: float | None = None,
        **_options,
    ):
        self.model = model or DEFAULT_MODEL
        self.language = language
        self.normalize = normalize
        self.repair = repair
        default = DEFAULT_OFFSETS.get(self.model, (0.0, 0.0))
        self.offset_ms = default[0] if offset_ms is None else float(offset_ms)
        if end_offset_ms is not None:
            self.end_offset_ms = float(end_offset_ms)
        else:
            self.end_offset_ms = default[1] if offset_ms is None else self.offset_ms
        #: Indices of the words the last ``align`` call repaired.
        self.last_repaired: list[int] = []
        self._model = None
        self._failed = False
        self._raw_ms: np.ndarray | None = None

    @property
    def available(self) -> bool:
        return self._model is not None and not self._failed

    def load(self) -> None:
        if self._model is not None or self._failed:
            return
        try:
            from mlx_audio.stt.utils import load_model

            # A model the registry lists is always the revision it pins.
            self._model = load_model(self.model, **models.pin(self.model))
        except Exception:
            self._failed = True
            raise
        proc = getattr(self._model, "aligner_processor", None)
        stock = getattr(proc, "fix_timestamp", None)
        if callable(stock):
            # Capture the raw slot predictions; hand back raw values when we
            # repair ourselves, mlx-audio's fix otherwise.
            def fix_timestamp(data):
                raw = np.asarray(data, dtype=np.float64)
                self._raw_ms = raw
                if self.repair:
                    return [int(v) for v in np.nan_to_num(raw)]
                return stock(data)

            proc.fix_timestamp = fix_timestamp

    def close(self) -> None:
        self._model = None

    def align(self, audio: np.ndarray, text: str) -> list[WordTiming]:
        words = text.split()
        self.last_repaired = []
        if not words:
            return []
        if self._model is None:
            self.load()
        audio = np.asarray(audio, dtype=np.float32).reshape(-1)
        duration = len(audio) / self.sample_rate
        if self.normalize:
            pieces = pp.normalize_text(
                text, language=self.language, numbers=True, lowercase=False
            )
            surface = [" ".join(p) for p in pieces]
        else:
            surface = list(words)
        model_text = " ".join(x for x in surface if x)
        if not model_text.strip():
            self.last_repaired = list(range(len(words)))
            return [WordTiming(w, 0.0, 0.0) for w in words]
        result = self._model.generate(audio, text=model_text, language=self.language)
        items = list(result)
        units = [str(it.text) for it in items]
        spans = [(float(it.start_time), float(it.end_time)) for it in items]
        owners = pp.assign_units([x.replace(" ", "") for x in surface], units)
        merged, missing = pp.merge_units(words, owners, spans)
        merged = [
            WordTiming(w.word, min(w.start, duration), min(w.end, duration))
            for w in merged
        ]
        out, flagged = pp.finish(
            merged,
            duration=duration,
            suspects=missing,
            audio=audio,
            repair=self.repair,
            offset_ms=self.offset_ms,
            end_offset_ms=self.end_offset_ms,
        )
        self.last_repaired = flagged
        return out

    def describe(self) -> dict:
        d = super().describe()
        d.update(
            language=self.language,
            repair=self.repair,
            offset_ms=self.offset_ms,
            end_offset_ms=self.end_offset_ms,
        )
        return d


class ForcedAligner(Qwen3Aligner):
    """Backwards-compatible name: ``ForcedAligner(model_id, language)``."""

    def __init__(
        self, model_id: str = DEFAULT_MODEL, language: str = "English", **options
    ):
        options.pop("model", None)
        super().__init__(model_id, language=language, **options)
