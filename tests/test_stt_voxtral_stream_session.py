"""
© 2025–2026, Stefan Webb. Some Rights Reserved.

Except where otherwise noted, this work is licensed under a
Creative Commons Attribution-ShareAlike 4.0 International License
https://creativecommons.org/licenses/by-sa/4.0/deed.en

Behaviour of the console transcriber (``voxtral/stream.py``) on scripted
audio, with stand-ins for MLX, the model and the microphone (see
``_voxtral_stream_harness``). Runs anywhere; nothing here needs a Mac.
"""

from _voxtral_stream_harness import EOS, SPT, run, script


def _of(trace, kind):
    return [entry for entry in trace if entry[0] == kind]


def _text(trace) -> str:
    return "".join(entry[1] for entry in _of(trace, "token"))


def test_an_utterance_is_started_transcribed_and_finished_by_silence():
    trace = run(script([(".", 6), ("s", 30), (".", 40)]), tokens=[5, 6, 7])

    assert [entry[0] for entry in trace[:3]] == ["ready", "stream", "stream.start"]
    assert len(_of(trace, "started")) == 1
    assert len(_of(trace, "finished")) == 1
    order = [e[0] for e in trace if e[0] in ("started", "token", "finished")]
    assert order[0] == "started" and order[-1] == "finished"
    assert _text(trace).startswith("<5><6><7><5>")
    # The microphone is closed on the way out, whatever happened.
    assert [e[0] for e in trace if e[0].startswith("stream.")][-2:] == [
        "stream.stop",
        "stream.close",
    ]


def test_the_utterance_begins_with_the_audio_from_before_the_vad_noticed():
    trace = run(script([(".", 6), ("s", 30), (".", 40)]), tokens=[5])
    first = _of(trace, "audio")[0]
    # Up to four blocks of pre-roll, then the block in which speech was detected.
    assert SPT < first[1] <= 5 * SPT
    # The start time is that of the first pre-roll sample, on the wall clock
    # (1000.0 in the harness, less the 0.5 s input latency it reports).
    started = _of(trace, "started")[0][1]
    assert 999.5 <= started < 999.5 + 6 * SPT / 16000


def test_only_whole_tokens_of_audio_are_encoded_and_the_first_is_left_padded():
    trace = run(script([(".", 6), ("s", 30), (".", 40)]), tokens=[5])
    mels = _of(trace, "mel")
    assert mels[0][1] % SPT == 0 and mels[0][1] > 32 * SPT  # 32 tokens of left pad
    assert mels[0][2] is None  # a fresh utterance: no carried-over tail
    assert all(m[1] % SPT == 0 for m in mels[:-1])
    # Decoding starts with the prompt ("causal"), one step at a time after it.
    decodes = _of(trace, "decode")
    assert decodes[0][3] == "causal" and all(d[3] is None for d in decodes[1:])


def test_two_utterances_are_reported_separately_with_state_reset_between():
    trace = run(
        script([(".", 3), ("s", 20), (".", 30), ("s", 25), (".", 30)], seed=1),
        tokens=[5, 6, 7, 8],
    )
    kinds = [e[0] for e in trace if e[0] in ("started", "finished")]
    assert kinds == ["started", "finished", "started", "finished"]
    assert len(_of(trace, "vad.reset")) >= 2
    # Each utterance's first encode starts from scratch.
    fresh = [m for m in _of(trace, "mel") if m[2] is None]
    assert len(fresh) == 2


def test_stopping_mid_utterance_flushes_it_and_reports_the_end():
    trace = run(script([(".", 5), ("s", 40)], seed=2), tokens=[9, 5], tail_idle=3)
    assert len(_of(trace, "started")) == 1
    assert trace[-2] == ("finished",)  # then only the captured stdout
    assert _text(trace)


def test_a_blip_shorter_than_the_onset_does_not_start_an_utterance():
    trace = run(
        script([(".", 4), ("s", 1), (".", 10), ("s", 30), (".", 40)], seed=7),
        tokens=[5, 6],
        vad_onset=6,
    )
    assert len(_of(trace, "started")) == 1


def test_silence_alone_starts_nothing():
    trace = run(script([(".", 30)], seed=10), tokens=[5])
    assert not _of(trace, "started") and not _of(trace, "decode")


def test_an_end_of_sequence_token_ends_the_decode_and_can_be_reported():
    blocks = script([(".", 2), ("s", 60), (".", 40)], seed=3)
    tokens = [5, 6, 7, 5, 6, EOS, 8, 9]
    quiet = run(blocks, tokens=tokens)
    told = run(blocks, tokens=tokens, notify_on_eos=True)
    assert f"<{EOS}>" not in _text(quiet)
    assert not _of(quiet, "finished")
    assert len(_of(told, "finished")) == len(_of(told, "started")) > 1
    assert _text(quiet) == _text(told)


def test_without_on_token_the_transcript_is_printed():
    trace = run(
        script([(".", 4), ("s", 24), (".", 40)], seed=4),
        tokens=[5, 6, 7],
        use_on_token=False,
    )
    assert not _of(trace, "token")
    printed = trace[-1][1]
    assert printed.startswith("Listening...")
    assert "<5><6><7>" in printed


def test_a_run_repeats_exactly():
    blocks = script([(".", 9), ("s", 45), (".", 60)], per_tick=3, seed=5)
    assert run(blocks, tokens=[5, 6, 7]) == run(blocks, tokens=[5, 6, 7])
