"""Recognizer word timings: contract helpers, engine plumbing, server events.

Scripted components only — no models, CI-runnable.
"""

import numpy as np
import pytest

from named_pipes import paths
from named_pipes.stt.pipeline import (
    VAD,
    ASRUpdate,
    PipelineConfig,
    PipelineListener,
    StreamingASR,
    TokenTiming,
    VoicePipeline,
    WordTiming,
    registry,
    tokens_to_words,
)

SR = 16000


@pytest.fixture(autouse=True)
def _private_pipe_dir(tmp_path, monkeypatch):
    """Pipes and locks go to this test's own folder, not /tmp."""
    monkeypatch.setenv(paths.PIPE_DIR_ENV, str(tmp_path))
    return tmp_path


# ---------------------------------------------------------------------------
# tokens_to_words
# ---------------------------------------------------------------------------


def test_tokens_group_into_words_with_subwords_and_punctuation():
    toks = [
        TokenTiming(" The", 0.10, 0.20),
        TokenTiming(" qu", 0.30, 0.40),
        TokenTiming("ick", 0.40, 0.50),
        TokenTiming(",", 0.50, 0.52),
        TokenTiming(" 7", 0.60, 0.70),
        TokenTiming(".", 0.70, 0.72),
    ]
    assert tokens_to_words(toks) == [
        WordTiming("The", 0.10, 0.20),
        WordTiming("quick,", 0.30, 0.52),
        WordTiming("7.", 0.60, 0.72),
    ]


def test_first_token_without_leading_space_starts_a_word():
    toks = [TokenTiming("Hello", 0.0, 0.3), TokenTiming(" world", 0.4, 0.8)]
    assert [w.word for w in tokens_to_words(toks)] == ["Hello", "world"]


def test_whitespace_only_token_marks_a_word_boundary():
    toks = [
        TokenTiming(" At", 0.0, 0.1),
        TokenTiming(" ", 0.1, 0.2),
        TokenTiming("7", 0.2, 0.3),
    ]
    assert [w.word for w in tokens_to_words(toks)] == ["At", "7"]


def test_blank_tokens_are_ignored_and_empty_input_gives_no_words():
    assert tokens_to_words([]) == []
    toks = [TokenTiming(" ", 0.0, 0.1), TokenTiming(" hi", 0.2, 0.3)]
    assert tokens_to_words(toks) == [WordTiming("hi", 0.2, 0.3)]


# ---------------------------------------------------------------------------
# Engine
# ---------------------------------------------------------------------------


class ScriptVAD(VAD):
    frame_samples = 320

    def reset(self):
        pass

    def __call__(self, frame):
        return 1.0 if float(np.mean(frame)) > 0.25 else 0.0


class TimedASR(StreamingASR):
    """One word per 0.25 s of audio, with timings on the recognizer clock."""

    emits_timings = True

    def __init__(self, revise=False):
        self.revise = revise
        self.reset()

    def reset(self):
        self.pos = 0
        self.pending = 0
        self.tokens = []

    def accept(self, audio):
        self.pos += len(audio)
        self.pending += len(audio)
        out = []
        while self.pending >= SR // 4:
            self.pending -= SR // 4
            end = (self.pos - self.pending) / SR
            tok = TokenTiming(f" w{len(self.tokens)}", end - 0.2, end)
            self.tokens.append(tok)
            if self.revise:
                text = "".join(t.text for t in self.tokens)
                out.append(ASRUpdate(text=text, timings=list(self.tokens)))
            else:
                out.append(ASRUpdate(delta=tok.text, timings=[tok]))
        return out

    def flush(self):
        return []


class Recorder(PipelineListener):
    def __init__(self):
        self.words = []
        self.ends = []

    def on_words(self, words, abs_start):
        self.words.append((list(words), abs_start))

    def on_speech_end(self, info):
        self.ends.append(info)


def signal(*segments):
    return np.concatenate(
        [np.full(int(s * SR), 0.5 if sp else 0.0, np.float32) for s, sp in segments]
    )


def run(asr):
    rec = Recorder()
    pipe = VoicePipeline(
        PipelineConfig(max_silence_ms=400, pre_roll_ms=100),
        rec,
        components={
            "vad": ScriptVAD(),
            "asr": asr,
            "turn": registry.build("turn", "silence"),
        },
    )
    pipe.run_file(signal((0.5, 0), (1.0, 1), (1.0, 0)))
    return rec


def test_engine_emits_words_from_delta_timings_and_reports_them_at_turn_end():
    rec = run(TimedASR())
    assert rec.words, "on_words never fired"
    words, abs_start = rec.words[-1]
    assert [w.word for w in words][:3] == ["w0", "w1", "w2"]
    # Times are relative to the turn start, which includes the pre-roll.
    assert words[0].start >= 0 and words[0].end <= words[1].end
    (end,) = rec.ends
    assert [w["word"] for w in end["asr_words"]] == [w.word for w in words]
    assert end["asr_words"][0]["start"] == round(abs_start + words[0].start, 3)
    assert abs_start == end["abs_start"]


def test_engine_replaces_timings_on_text_revisions():
    rec = run(TimedASR(revise=True))
    words, _ = rec.words[-1]
    assert [w.word for w in words] == [f"w{i}" for i in range(len(words))]
    # Each revision carried the whole hypothesis; no duplicated words.
    assert len({w.word for w in words}) == len(words)


def test_recognizers_without_timings_produce_no_words():
    class Plain(TimedASR):
        emits_timings = False

        def accept(self, audio):
            return [ASRUpdate(delta=u.delta) for u in super().accept(audio)]

    rec = run(Plain())
    assert rec.words == []
    assert "asr_words" not in rec.ends[0]


# ---------------------------------------------------------------------------
# Server
# ---------------------------------------------------------------------------


def test_server_sends_asr_words_tagged_with_their_source():
    from named_pipes.stt.server import STTConfig, STTServer

    server = STTServer(STTConfig(name="stt-timings-test", preload=False))
    sent = []
    server.send_event = lambda event, *a, **kw: sent.append((event, kw))
    try:
        server._current_text = "hello world"
        server._on_asr_words(
            [WordTiming("hello", 0.1, 0.4), WordTiming("world", 0.5, 0.9)], 100.0
        )
        server._emit_words([WordTiming("hello", 0.12, 0.41)], "hello", 100.0)
    finally:
        server.close()
    (ev1, kw1), (ev2, kw2) = sent
    assert ev1 == ev2 == "speech"
    assert kw1["words_source"] == "asr" and kw2["words_source"] == "aligner"
    assert kw1["text"] == "hello world"
    assert kw1["words"][0] == {"word": "hello", "start": 100.1, "end": 100.4}
