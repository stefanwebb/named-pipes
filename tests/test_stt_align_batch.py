"""Batch forced alignment: chunking, transcript distribution, formats, CLI.

Scripted components only — no models, CI-runnable.
"""

import json

import numpy as np
import pytest

from named_pipes.stt.align import batch
from named_pipes.stt.align.batch import (
    AlignResult,
    Chunk,
    align_audio,
    cues,
    distribute_words,
    format_result,
    plan_chunks,
    transcribe,
)
from named_pipes.stt.pipeline import VAD, Aligner, ASRUpdate, StreamingASR, WordTiming

SR = 16000


def signal(*segments):
    """segments: (seconds, is_speech) → labelled constant signal."""
    return np.concatenate(
        [np.full(int(s * SR), 0.5 if sp else 0.0, np.float32) for s, sp in segments]
    )


class ScriptVAD(VAD):
    frame_samples = 320

    def reset(self):
        pass

    def __call__(self, frame):
        return 1.0 if float(np.mean(frame)) > 0.25 else 0.0


class EvenAligner(Aligner):
    """Spreads the words evenly over the segment; records each call."""

    def __init__(self, model=None, max_audio_s=None):
        self.model = model
        self.max_audio_s = max_audio_s
        self.calls = []

    def align(self, audio, text):
        self.calls.append((len(audio), text))
        words = text.split()
        dur = len(audio) / SR / max(len(words), 1)
        return [WordTiming(w, i * dur, (i + 1) * dur) for i, w in enumerate(words)]


class ScriptASR(StreamingASR):
    """Returns successive scripted transcripts, one per segment."""

    def __init__(self, texts):
        self.texts = list(texts)
        self.seen = []

    def reset(self):
        self.n = 0

    def accept(self, audio):
        self.n += len(audio)
        return []

    def flush(self):
        self.seen.append(self.n)
        return [ASRUpdate(text=self.texts.pop(0))]


# ---------------------------------------------------------------------------
# plan_chunks
# ---------------------------------------------------------------------------


def test_short_audio_is_one_chunk_even_without_a_vad():
    audio = signal((2.0, 1))
    assert plan_chunks(audio, max_s=5.0) == [(0, len(audio))]


def test_long_audio_without_vad_raises():
    with pytest.raises(ValueError, match="VAD"):
        plan_chunks(signal((6.0, 1)), max_s=5.0)


def test_cuts_land_in_the_longest_late_silence_and_respect_the_limit():
    # 3 s speech, 0.3 s gap, 1 s speech, 0.8 s gap, 3 s speech  (8.1 s total)
    audio = signal((3.0, 1), (0.3, 0), (1.0, 1), (0.8, 0), (3.0, 1))
    spans = plan_chunks(audio, max_s=6.0, vad=ScriptVAD())
    assert len(spans) == 2
    (s0, cut), (s1, e1) = spans
    assert s0 == 0 and cut == s1 and e1 == len(audio)
    # The cut falls inside the 0.8 s silence (4.3 s to 5.1 s), not the 0.3 s one.
    assert 4.3 * SR <= cut <= 5.1 * SR
    assert all(e - s <= 6.0 * SR for s, e in spans)


def test_hard_cut_when_there_is_no_silence():
    audio = signal((12.0, 1))
    spans = plan_chunks(audio, max_s=5.0, vad=ScriptVAD())
    assert [e - s for s, e in spans][:2] == [5 * SR, 5 * SR]
    assert spans[-1][1] == len(audio)


# ---------------------------------------------------------------------------
# transcripts
# ---------------------------------------------------------------------------


def test_transcribe_handles_deltas_and_revisions():
    class Mixed(StreamingASR):
        def reset(self):
            pass

        def accept(self, audio):
            return [ASRUpdate(delta=" hello")]

        def flush(self):
            return [ASRUpdate(text="Hello there"), ASRUpdate(delta=" friend")]

    assert transcribe(Mixed(), np.zeros(SR // 10, np.float32)) == "Hello there friend"


def test_distribute_words_follows_recognizer_chunks():
    ref = "The quick brown fox jumps over the lazy dog."
    hyps = ["the quick brown fox", "jumps over the lazy dog"]
    assert distribute_words(ref, hyps) == [
        "The quick brown fox",
        "jumps over the lazy dog.",
    ]


def test_distribute_words_keeps_missed_words_with_the_preceding_match():
    ref = "Call me at once tomorrow please"
    hyps = ["call me at", "tomorrow please"]
    # "once" was not recognised at all: it stays with the preceding match.
    assert distribute_words(ref, hyps) == ["Call me at once", "tomorrow please"]


def test_distribute_words_misheard_words_follow_what_replaced_them():
    ref = "Call me at 555 1234 tomorrow please"
    hyps = ["call me at five five five", "one two three four tomorrow please"]
    # The digits are a "replace" run spread over both chunks.
    assert distribute_words(ref, hyps) == ["Call me at 555", "1234 tomorrow please"]
    ref = "by the sea shore Could you turn"
    hyps = ["by the sea shore", "put you turn"]
    assert distribute_words(ref, hyps) == ["by the sea shore", "Could you turn"]


def test_distribute_words_single_chunk_is_identity():
    assert distribute_words("a  b c", ["x"]) == ["a b c"]


# ---------------------------------------------------------------------------
# align_audio
# ---------------------------------------------------------------------------


def test_known_transcript_short_audio_is_aligned_in_one_call():
    aligner = EvenAligner()
    res = align_audio(signal((2.0, 1)), aligner, "one  two three")
    assert aligner.calls == [(2 * SR, "one two three")]
    assert [w.word for w in res.words] == ["one", "two", "three"]
    assert res.words[-1].end == pytest.approx(2.0)


def test_long_audio_with_transcript_uses_asr_to_split_and_offsets_times():
    audio = signal((3.0, 1), (0.8, 0), (3.0, 1))
    aligner = EvenAligner(max_audio_s=5.0)
    asr = ScriptASR(["the quick brown", "fox jumps"])
    res = align_audio(
        audio, aligner, "The quick brown fox jumps.", asr=asr, vad=ScriptVAD()
    )
    assert [c.text for c in res.chunks] == ["The quick brown", "fox jumps."]
    second = res.chunks[1]
    assert second.words[0].start == pytest.approx(second.start)
    assert res.words[-1].end == pytest.approx(len(audio) / SR)


def test_no_transcript_uses_recognizer_text():
    res = align_audio(signal((1.0, 1)), EvenAligner(), asr=ScriptASR(["hi there"]))
    assert res.text == "hi there"


@pytest.mark.parametrize(
    ("text", "audio", "why"),
    [(None, (1.0, 1), "no transcript"), ("a b", (8.0, 1), "needs 2 chunks")],
)
def test_missing_recognizer_explains_why_it_is_needed(text, audio, why):
    with pytest.raises(ValueError, match=why):
        align_audio(signal(audio), EvenAligner(max_audio_s=5.0), text, vad=ScriptVAD())


def test_failing_chunk_is_reported_not_raised():
    class Boom(EvenAligner):
        def align(self, audio, text):
            raise RuntimeError("model exploded")

    res = align_audio(signal((1.0, 1)), Boom(), "x")
    assert res.chunks[0].error == "RuntimeError: model exploded"
    assert res.words == []


def test_postprocess_runs_per_chunk_before_offsetting():
    seen = []

    def post(words, seg, text):
        seen.append((len(seg), text))
        return words[:1]

    res = align_audio(signal((1.0, 1)), EvenAligner(), "a b c", postprocess=post)
    assert seen == [(SR, "a b c")]
    assert [w.word for w in res.words] == ["a"]


# ---------------------------------------------------------------------------
# formats
# ---------------------------------------------------------------------------


def _result():
    words = [
        WordTiming("Hello", 0.5, 0.9),
        WordTiming("world.", 1.0, 1.4),
        WordTiming("Next", 3.0, 3.3),
        WordTiming("line", 3.4, 3.8),
    ]
    return AlignResult([Chunk(0.0, 4.0, "Hello world. Next line", words)])


def test_cues_break_at_sentence_ends_and_gaps():
    assert cues(_result().words) == [
        (0.5, 1.4, "Hello world."),
        (3.0, 3.8, "Next line"),
    ]


def test_formats_render():
    r = _result()
    j = json.loads(format_result(r, "json"))
    assert j["words"][0] == {"word": "Hello", "start": 0.5, "end": 0.9}
    assert format_result(r, "tsv").splitlines()[0] == "0.500\t0.900\tHello"
    assert (
        format_result(r, "ctm", "talk").splitlines()[1] == "talk 1 1.000 0.400 world."
    )
    srt = format_result(r, "srt")
    assert srt.startswith("1\n00:00:00,500 --> 00:00:01,400\nHello world.\n")
    assert format_result(r, "vtt").startswith("WEBVTT\n\n00:00:00.500 --> ")
    with pytest.raises(ValueError):
        format_result(r, "docx")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def test_cli_aligns_a_file_with_a_sibling_transcript(tmp_path, monkeypatch, capsys):
    sf = pytest.importorskip("soundfile")
    wav = tmp_path / "clip.wav"
    sf.write(str(wav), signal((1.0, 1)), SR)
    wav.with_suffix(".txt").write_text("hello world\n")

    from named_pipes.stt.align import __main__ as cli
    from named_pipes.stt.pipeline import registry

    built = {}

    def fake_build(kind, name, model=None, **opts):
        built[kind] = (name, model, opts)
        return {"aligner": EvenAligner, "vad": ScriptVAD}[kind]()

    monkeypatch.setattr(registry, "build", fake_build)
    rc = cli.main(
        [str(wav), "--aligner", "ctc-en", "--format", "tsv", "-q", "--vad", "energy"]
    )
    assert rc == 0
    assert built["aligner"] == ("ctc-en", None, {})
    lines = capsys.readouterr().out.splitlines()
    assert [ln.split("\t")[2] for ln in lines] == ["hello", "world"]


def test_cli_without_transcript_or_asr_fails_cleanly(tmp_path, monkeypatch):
    sf = pytest.importorskip("soundfile")
    wav = tmp_path / "clip.wav"
    sf.write(str(wav), signal((1.0, 1)), SR)
    from named_pipes.stt.align import __main__ as cli
    from named_pipes.stt.pipeline import registry

    monkeypatch.setattr(
        registry,
        "build",
        lambda kind, name, model=None, **o: (
            EvenAligner() if kind == "aligner" else None
        ),
    )
    assert cli.main([str(wav), "-q", "--vad", "none"]) == 1


def test_module_exposes_postprocess_type():
    assert callable(batch.align_audio) and batch.PostProcess is not None
