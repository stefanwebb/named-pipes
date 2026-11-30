"""VideoSDK NAMO v1 text end-of-turn detector.

Needs onnxruntime, tokenizers and the English model in the Hugging Face cache;
skips otherwise. Pre-fetch::

    huggingface-cli download videosdk-live/Namo-Turn-Detector-v1-English model_quant.onnx tokenizer.json
"""

from __future__ import annotations

import numpy as np
import pytest

from named_pipes.stt.turn import namo


@pytest.fixture(scope="module")
def det():
    pytest.importorskip("onnxruntime")
    pytest.importorskip("tokenizers")
    hub = pytest.importorskip("huggingface_hub")
    for f in ("model_quant.onnx", "tokenizer.json"):
        try:
            hub.hf_hub_download(namo.REPO, f, local_files_only=True)
        except Exception:  # noqa: BLE001 - any cache miss means skip
            pytest.skip(f"{namo.REPO}/{f} not in the Hugging Face cache")
    d = namo.NamoTurn()
    d.load()
    return d


@pytest.mark.parametrize(
    "text",
    [
        "Can you book me a table for two at seven tonight?",
        "Thanks, that's all I needed.",
        "My name is Sarah Johnson.",
    ],
)
def test_complete(det, text):
    assert det.predict(np.zeros(0, np.float32), text) > 0.5


@pytest.mark.parametrize(
    "text",
    [
        "I'd like to book a table for",
        "My number is five five five, um",
        "So what I was thinking was that we could",
    ],
)
def test_incomplete(det, text):
    assert det.predict(np.zeros(0, np.float32), text) < 0.5


def test_empty_text_has_no_opinion(det):
    assert det.predict(np.zeros(0, np.float32), "   ") is None


def test_tokenizer_matches_transformers(det):
    transformers = pytest.importorskip("transformers")
    try:
        ref = transformers.AutoTokenizer.from_pretrained(
            namo.REPO, local_files_only=True
        )
    except Exception:  # noqa: BLE001 - any cache miss means skip
        pytest.skip("tokenizer config not cached")
    for text in ("I'd like to book a table for", "Wait — what's 5,000 × 3?"):
        assert det.encode(text)[0][0].tolist() == ref(text)["input_ids"]


def test_long_transcript_keeps_the_end(det):
    ids, mask = det.encode("word " * 2000 + "and then")
    assert ids.shape[1] == namo.MAX_TOKENS and mask.shape == ids.shape
    assert ids[0, 0] == 101 and ids[0, -1] == 102  # [CLS] ... [SEP]
