"""© 2025–2026, Stefan Webb. Some Rights Reserved.

Except where otherwise noted, this work is licensed under a
Creative Commons Attribution-ShareAlike 4.0 International License
https://creativecommons.org/licenses/by-sa/4.0/deed.en

VideoSDK NAMO Turn Detector v1 — a text-only end-of-turn classifier.

Model
    A DistilBERT (``distilbert-base-multilingual-cased``, 6 layers, 768 d)
    sequence classifier fine-tuned on complete vs incomplete utterances,
    exported to ONNX with int8 dynamic quantisation (``model_quant.onnx``,
    136 MB). One model per language (``videosdk-live/Namo-Turn-Detector-v1-
    English``, ``-German``, … 23 in all) plus ``-Multilingual``. Licence:
    Apache-2.0 — declared in each Hugging Face card's metadata and shipped as a
    ``LICENSE`` file (the launch blog post names none).

Inputs
    The running transcript of the turn (the ``text`` argument the engine
    passes to :meth:`predict`), tokenised with the repo's WordPiece
    ``tokenizer.json`` (cased, ``[CLS] … [SEP]``). Output: softmax over
    (not end of turn, end of turn); ``predict`` returns P(end of turn).
    Empty text → ``None`` (no opinion: the engine falls back to silence).
    Transcripts longer than 512 tokens keep their *last* 510 tokens (the card's
    reference code truncates on the right, which would drop the end of the
    turn — the part that matters).

Cost
    VideoSDK: < 11 ms (English) / < 29 ms (multilingual) per call; it runs once
    per pause, after the recognizer has been drained.

Accuracy
    VideoSDK reports 91.5% accuracy (F1 0.915) on its own English test split
    of text utterances. Not scored on eot-bench. Independent scoring of a
    comparable text-only detector (TurnSense) found 52.9% false cut-offs on
    eot-bench, near the 55.6% silence baseline — treat vendor numbers with care.

Caveats
    Text-only: it inherits the recognizer's finalisation delay and transcript
    quirks (punctuation and casing matter — it was trained on written-style
    text, so a recognizer that emits punctuation helps it, and one that drops
    the last word until flush hurts it). Prosody — a rising "um", a trailing
    "and…" said with a held pitch — is invisible to it. Pairing it with an
    audio model is usually better than using it alone.
"""

from __future__ import annotations

import os
import time

import numpy as np

from named_pipes import models
from named_pipes.stt.pipeline.base import TurnDetector

REPO = "videosdk-live/Namo-Turn-Detector-v1-English"
MAX_TOKENS = 512


class NamoTurn(TurnDetector):
    """NAMO v1 text end-of-turn classifier (ONNX Runtime, CPU).

    Options:
        quantized: use ``model_quant.onnx`` (default True) or the fp32
            ``model.onnx`` (541 MB).
        language: shorthand for the repo, e.g. ``"German"`` or
            ``"Multilingual"`` (ignored when ``model`` is given).
        threads: ONNX Runtime intra-op threads (default 2).
        revision: Hugging Face revision to pin.
    """

    window_s = 0.0
    poll_during_pause = False

    def __init__(
        self,
        model: str | None = None,
        quantized: bool = True,
        language: str | None = None,
        threads: int | None = 2,
        revision: str | None = None,
        **_options,
    ):
        if model is None and language:
            model = f"videosdk-live/Namo-Turn-Detector-v1-{language}"
        self.model = model or REPO
        self.quantized = quantized
        self.threads = threads
        self.revision = revision
        self._sess = None
        self._tok = None
        self._inputs: list[str] = []
        self.last_prob: float | None = None
        self.last_latency_ms: float | None = None

    def _file(self, name: str) -> str:
        if os.path.isdir(self.model):
            return os.path.join(self.model, name)
        from huggingface_hub import hf_hub_download

        # The revision option, else the one the model registry pins.
        return hf_hub_download(
            self.model, name, revision=self.revision or models.revision_of(self.model)
        )

    def load(self) -> None:
        if self._sess is not None:
            return
        import onnxruntime as ort
        from tokenizers import Tokenizer

        tok = Tokenizer.from_file(self._file("tokenizer.json"))
        tok.no_padding()
        tok.no_truncation()
        self._tok = tok
        so = ort.SessionOptions()
        so.inter_op_num_threads = 1
        if self.threads:
            so.intra_op_num_threads = int(self.threads)
        path = self._file("model_quant.onnx" if self.quantized else "model.onnx")
        self._sess = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
        self._inputs = [i.name for i in self._sess.get_inputs()]
        self.predict_text("warm up.")

    def encode(self, text: str) -> tuple[np.ndarray, np.ndarray]:
        ids = self._tok.encode(text).ids  # includes [CLS] ... [SEP]
        if len(ids) > MAX_TOKENS:
            ids = ids[:1] + ids[-(MAX_TOKENS - 1) :]
        ids_np = np.asarray([ids], dtype=np.int64)
        return ids_np, np.ones_like(ids_np)

    def predict_text(self, text: str) -> float:
        """P(end of turn) for a transcript."""
        if self._sess is None:
            raise RuntimeError("NamoTurn.load() has not been called")
        t = time.perf_counter()
        ids, mask = self.encode(text)
        feed = {"input_ids": ids, "attention_mask": mask}
        logits = self._sess.run(
            None, {k: v for k, v in feed.items() if k in self._inputs}
        )[0][0]
        e = np.exp(logits - logits.max())
        p = float(e[1] / e.sum())
        self.last_latency_ms = 1000.0 * (time.perf_counter() - t)
        self.last_prob = p
        return p

    def predict(self, turn_audio: np.ndarray, text: str) -> float | None:
        text = (text or "").strip()
        if not text:
            return None
        return self.predict_text(text)

    def reset(self) -> None:
        self.last_prob = None

    def close(self) -> None:
        self._sess = None
        self._tok = None

    def describe(self) -> dict:
        d = super().describe()
        d.update(
            runtime="onnxruntime",
            quantized=self.quantized,
            input="text",
            last_latency_ms=self.last_latency_ms,
        )
        return d
