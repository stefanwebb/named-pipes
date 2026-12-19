"""KalmanEchoCanceller, its ring reference, and the pipeline's AEC stage.

Synthetic rooms, simulated clocks and a simulated playback process: no audio
device, no model, no second process needed.
"""

import os
from functools import cache

import numpy as np
import pytest
from _stt_aec_helpers import (
    SR,
    RingSession,
    db,
    echo_of,
    room,
    run_live,
    si_sdr,
    span,
    stream,
    voice,
    white,
)
from _stt_enhance_helpers import xcorr_lag

from named_pipes.pipes.ring import ring_path
from named_pipes.stt.aec import ArrayReference, KalmanEchoCanceller, RingReference
from named_pipes.stt.pipeline import (
    VAD,
    ASRUpdate,
    PipelineConfig,
    PipelineListener,
    StreamingASR,
    VoicePipeline,
    registry,
)
from named_pipes.stt.pipeline.base import EchoCanceller


@cache
def scene(seconds: float = 12.0, echo: bool = True):
    """The agent speaks from 1 s; the user talks over it at 4-6 s and alone at
    6.6-7.4 s (the agent pauses 6.5-7.5 s). Echo is ~5 dB louder than the user."""
    far = voice(seconds, seed=1)
    far[:SR] = 0.0
    far[int(6.5 * SR) : int(7.5 * SR)] = 0.0
    h = room(seed=2)
    e = echo_of(far, h) if echo else np.zeros_like(far)
    near = np.zeros_like(far)
    near[4 * SR : 6 * SR] = voice(2.0, seed=3, level=0.03)
    near[int(6.6 * SR) : int(7.4 * SR)] = voice(0.8, seed=4, level=0.03)
    noise = white(len(far), 5, 0.001)
    return far, e, near, noise, e + near + noise


def attenuation(echo, out, start, end):
    return db(span(echo, start, end)) - db(span(out, start, end))


# ---------------------------------------------------------------------------
# The Enhancer contract
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("chunk", [1, 80, 128, 1280, 4097])
def test_same_length_for_any_chunking(chunk):
    far, _, _, _, mic = scene()
    aec = KalmanEchoCanceller(reference=ArrayReference(far))
    n = SR if chunk > 1 else 2000
    y = stream(aec, mic[SR : SR + n], sizes=chunk)
    assert len(y) == n and np.all(np.isfinite(y))


def test_empty_chunk_returns_empty():
    aec = KalmanEchoCanceller(reference=ArrayReference(np.zeros(10)))
    assert len(aec.process(np.zeros(0, np.float32))) == 0


def test_chunking_does_not_change_the_output():
    far, _, _, _, mic = scene()
    a = stream(KalmanEchoCanceller(reference=ArrayReference(far)), mic, sizes=1280)
    b = stream(KalmanEchoCanceller(reference=ArrayReference(far)), mic, sizes=None)
    np.testing.assert_allclose(a, b, atol=1e-5)


def test_silent_far_end_passes_the_microphone_through_unchanged():
    x = voice(3.0, seed=7)
    aec = KalmanEchoCanceller(reference=ArrayReference(np.zeros(10)))
    out = np.concatenate([aec.process(x[i : i + 400]) for i in range(0, len(x), 400)])
    d = round(aec.delay_ms * SR / 1000)
    assert aec.delay_ms == 16.0
    np.testing.assert_allclose(out[d + 128 :], x[128 : len(x) - d], atol=1e-6)
    assert not out[:d].any()  # leading silence for the reported delay
    assert aec.stats()["far_active"] is False


def test_delay_matches_reported_delay_ms():
    far, _, near, noise, _ = scene(echo=False)
    for suppress in (True, False):
        aec = KalmanEchoCanceller(reference=ArrayReference(far), suppress=suppress)
        mic = near + noise
        out = np.concatenate(
            [aec.process(mic[i : i + 1280]) for i in range(0, len(mic), 1280)]
        )
        assert xcorr_lag(out, mic) == round(aec.delay_ms * SR / 1000)
    assert aec.delay_ms == 8.0  # the linear filter alone needs half


def test_reset_restarts_the_stream_identically():
    far, _, _, _, mic = scene()
    aec = KalmanEchoCanceller(reference=ArrayReference(far))
    a = stream(aec, mic[: 4 * SR])
    aec.reset()
    b = stream(aec, mic[: 4 * SR])
    np.testing.assert_allclose(a, b, atol=1e-6)


# ---------------------------------------------------------------------------
# What it is for
# ---------------------------------------------------------------------------


def test_removes_the_agents_voice_and_keeps_the_users():
    far, echo, near, noise, mic = scene()
    aec = KalmanEchoCanceller(reference=ArrayReference(far))
    out = stream(aec, mic)
    # The agent alone: its echo drops to the room's noise floor.
    assert attenuation(echo, out, 2.0, 3.9) > 25
    assert attenuation(echo, out, 8.0, 12.0) > 30
    assert abs(db(span(out, 8.0, 12.0)) - db(noise)) < 3
    # The user talking over the agent (barge-in): from buried to clearly on top.
    assert si_sdr(span(mic, 4, 6), span(near, 4, 6)) < -3
    assert si_sdr(span(out, 4, 6), span(near, 4, 6)) > 10
    assert abs(db(span(out, 4.1, 5.9)) - db(span(near, 4.1, 5.9))) < 1.5
    # The user alone, the agent silent: essentially untouched.
    assert si_sdr(span(out, 6.7, 7.3), span(near + noise, 6.7, 7.3)) > 25
    stats = aec.stats()
    assert stats["erle_db"] > 20 and stats["attenuation_db"] > stats["erle_db"]
    assert stats["bulk_delay_ms"] == pytest.approx(2.5, abs=0.2)  # room(delay=40)


def test_linear_filter_alone_is_gentler():
    far, echo, near, _, mic = scene()
    out = stream(
        KalmanEchoCanceller(reference=ArrayReference(far), suppress=False), mic
    )
    assert 15 < attenuation(echo, out, 8.0, 12.0) < 35
    assert si_sdr(span(out, 4, 6), span(near, 4, 6)) > 10


def test_headphones_no_echo_leaves_the_user_alone():
    """The agent is audible only to the user: nothing to cancel, nothing to harm."""
    far, _, near, noise, mic = scene(echo=False)
    aec = KalmanEchoCanceller(reference=ArrayReference(far))
    out = stream(aec, mic)
    assert si_sdr(span(out, 4, 6), span(near + noise, 4, 6)) > 20
    assert aec.stats()["realignments"] == 0


@pytest.mark.parametrize(
    "early_by",
    [
        4000,  # reference 250 ms early: e.g. a Bluetooth speaker's hidden latency
        -800,  # reference 50 ms late: the driver over-reports its latency
    ],
)
def test_finds_the_echo_when_the_reference_is_badly_aligned(early_by):
    far, echo, near, _, mic = scene()
    aec = KalmanEchoCanceller(reference=ArrayReference(far, offset=-early_by))
    out = stream(aec, mic)
    assert aec.stats()["realignments"] == 1
    assert aec.stats()["bulk_delay_ms"] == pytest.approx(4.0, abs=0.5)  # headroom_ms
    assert attenuation(echo, out, 8.0, 12.0) > 30
    assert si_sdr(span(out, 4, 6), span(near, 4, 6)) > 8


def test_without_alignment_a_late_reference_cannot_be_cancelled():
    """What the delay tracker is for: the same case with ``align=False``."""
    far, echo, _, _, mic = scene()
    aec = KalmanEchoCanceller(
        reference=ArrayReference(far, offset=800), align=False, suppress=False
    )
    out = stream(aec, mic)
    assert attenuation(echo, out, 8.0, 12.0) < 6


def test_recovers_when_the_room_changes():
    far, echo, _, noise, _ = scene()
    other = echo_of(far, room(seed=9, delay=75, gain=0.8))
    half = 6 * SR
    moved = np.concatenate([echo[:half], other[half:]])
    out = stream(KalmanEchoCanceller(reference=ArrayReference(far)), moved + noise)
    assert attenuation(moved, out, 9.0, 12.0) > 25


def test_engages_when_the_loudspeaker_comes_on():
    """Headphones first: the filter settles on "no echo". Then the sound moves
    to the loudspeaker. The delay tracker finds the echo and re-opens it."""
    far = voice(14.0, seed=1)
    far[:SR] = 0.0
    echo = echo_of(far, room(seed=2))
    echo[: 6 * SR] = 0.0
    near = np.zeros_like(far)
    near[3 * SR : 5 * SR] = voice(2.0, seed=3, level=0.03)
    near[10 * SR : 12 * SR] = voice(2.0, seed=6, level=0.03)
    aec = KalmanEchoCanceller(reference=ArrayReference(far))
    out = stream(aec, echo + near + white(len(far), 5, 0.001))
    assert si_sdr(span(out, 3, 5), span(near, 3, 5)) > 20  # untouched under headphones
    assert attenuation(echo, out, 7.0, 9.9) > 30  # cancelling a second after the switch
    assert si_sdr(span(out, 10, 12), span(near, 10, 12)) > 10
    assert aec.stats()["rescues"] == 1


def test_registry_builds_kalman():
    aec = registry.build("aec", "kalman", reference="/nonexistent/x.ring", tail_ms=64)
    assert isinstance(aec, KalmanEchoCanceller) and isinstance(aec, EchoCanceller)
    assert aec.name == "kalman" and aec.tail_ms == 64.0
    d = aec.describe()
    assert d["delay_ms"] == 16.0 and d["reference"]["connected"] is False
    assert "kalman" in registry.catalogue()["aec"]
    with pytest.raises(ValueError, match="unknown aec"):
        registry.build("aec", "nope")


# ---------------------------------------------------------------------------
# RingReference: the far end from another process's playback ring
# ---------------------------------------------------------------------------


def read_reference(ref, session, n, chunk=1280):
    got = []
    for i in range(0, n, chunk):
        session.advance(session.t0 + (i + chunk) / SR + 0.005)
        ref.hint(i, session.t0 + i / SR)
        got.append(ref.fetch(i, chunk))
    return np.concatenate(got)[:n]


@pytest.mark.parametrize(
    "rate,latency", [(24000, 0.032), (16000, 0.032), (44100, 0.04)]
)
def test_ring_reference_returns_what_the_loudspeaker_played(tmp_path, rate, latency):
    path = str(tmp_path / "p.ring")
    far = voice(4.0, seed=1, sr=rate)
    session = RingSession(path, far, rate=rate, latency=latency)
    ref = RingReference(path)
    n = 3 * SR
    got = read_reference(ref, session, n)
    heard = session.heard(n)
    assert db(span(got - heard, 1, 3)) - db(span(heard, 1, 3)) < -40
    d = ref.describe()
    assert d["connected"] and d["synced"] and d["sample_rate"] == rate
    assert d["late_samples"] == 0
    ref.close()
    session.close()


def test_ring_reference_takes_a_tool_name(tmp_path, monkeypatch):
    d = str(tmp_path)
    monkeypatch.setenv("NAMED_PIPES_DIR", d)
    assert (
        RingReference("tts").path
        == ring_path("tts")
        == os.path.join(d, "tool-tts.playback.ring")
    )
    assert RingReference("/x/y.ring").path == "/x/y.ring"


def test_ring_reference_is_silent_until_the_ring_appears(tmp_path):
    """The STT server may start before the TTS server."""
    path = str(tmp_path / "late.ring")
    ref = RingReference(path)
    ref.hint(0, 1000.0)
    assert not ref.fetch(0, 1280).any() and not ref.connected
    far = voice(4.0, seed=1, sr=24000)
    session = RingSession(path, far, t0=1000.0)
    n = 3 * SR
    got = read_reference(ref, session, n)
    heard = session.heard(n)
    # Attached at the first poll after the ring existed (within half a second).
    assert ref.connected
    assert db(span(got - heard, 1, 3)) - db(span(heard, 1, 3)) < -40
    ref.close()
    session.close()


def test_frames_not_played_yet_are_silent_not_guessed(tmp_path):
    path = str(tmp_path / "p.ring")
    session = RingSession(path, voice(2.0, seed=1, sr=24000), latency=0.032)
    ref = RingReference(path)
    session.advance(session.t0 + 0.5)
    ref.hint(0, session.t0)
    ref.fetch(0, 1280)  # sync
    # Ask for audio that plays a second from now.
    ahead = ref.fetch(SR + 8000, 1280)
    assert not ahead.any() and ref.describe()["late_samples"] == 1280
    ref.close()
    session.close()


def live_scene(session, seconds=11.0):
    n = int(seconds * SR)
    heard = session.heard(n)
    echo = echo_of(heard, room(seed=2))
    near = np.zeros(n, np.float32)
    near[4 * SR : 6 * SR] = voice(2.0, seed=3, level=0.03)
    noise = white(n, 5, 0.001)
    return echo, near, noise, echo + near + noise


def far_24k(seconds=12.0):
    far = voice(seconds, seed=1, sr=24000)
    far[:24000] = 0.0
    return far


@pytest.mark.parametrize(
    "latency,reported",
    [
        (0.032, 0.032),  # honest driver
        (0.032, 0.060),  # claims more latency than it has: reference arrives late
        (0.282, 0.032),  # 250 ms it does not know about (Bluetooth)
    ],
)
def test_cancels_across_processes_through_the_ring(tmp_path, latency, reported):
    path = str(tmp_path / "tts.playback.ring")
    session = RingSession(path, far_24k(), latency=latency, reported=reported)
    echo, near, _, mic = live_scene(session)
    aec = KalmanEchoCanceller(reference=path)
    out = run_live(aec, mic, session)
    assert attenuation(echo, out, 8.0, 11.0) > 30
    assert si_sdr(span(out, 4, 6), span(near, 4, 6)) > 8
    stats = aec.stats()
    assert stats["reference"]["connected"] and stats["reference"]["late_samples"] == 0
    assert stats["realignments"] == (0 if latency == reported else 1)
    aec.close()
    session.close()


def test_cancels_from_the_first_second_whenever_the_microphone_starts(tmp_path):
    """The microphone opens 300 ms into playback, off the ring's block grid."""
    path = str(tmp_path / "tts.playback.ring")
    session = RingSession(path, far_24k(), latency=0.035)
    n = 6 * SR
    mic_t0 = session.t0 + 0.3
    echo = echo_of(session.heard(n, mic_t0=mic_t0), room(seed=2))
    aec = KalmanEchoCanceller(reference=path)
    out = run_live(aec, echo + white(n, 5, 0.001), session, mic_t0=mic_t0)
    # The agent starts speaking at 0.73 s on the microphone's clock.
    assert attenuation(echo, out, 0.8, 1.8) > 25
    assert attenuation(echo, out, 2.0, 6.0) > 30
    aec.close()
    session.close()


def test_ignores_a_ring_left_behind_by_a_crashed_server(tmp_path):
    import subprocess
    import sys

    path = str(tmp_path / "dead.ring")
    code = (
        "import os, sys, numpy as np\n"
        "from named_pipes.pipes.ring import SharedAudioRing\n"
        "r = SharedAudioRing.create(sys.argv[1], 16000, capacity=16000)\n"
        "r.write(np.ones(8000, np.float32), play_time=1000.0)\n"
        "os._exit(0)\n"  # no clean-up: the file stays, the process is gone
    )
    subprocess.run([sys.executable, "-c", code, path], check=True, timeout=60)
    ref = RingReference(path)
    ref.hint(0, 1000.0)
    assert not ref.fetch(0, 1280).any()
    assert ref.describe()["connected"] is False
    ref.close()


def test_survives_the_tts_server_restarting(tmp_path):
    """The ring is deleted and re-created (at another rate): re-attach, re-learn."""
    path = str(tmp_path / "tts.playback.ring")
    first = RingSession(path, far_24k(6.0))
    n = 12 * SR
    restart_at = 5.5  # seconds into the capture
    t_restart = first.t0 + restart_at
    second_far = voice(8.0, seed=11, sr=16000)
    heard = first.heard(n)
    sessions = {}

    def on_chunk(i, now, session):
        if "second" not in sessions and now >= t_restart:
            session.close()
            sessions["second"] = RingSession(path, second_far, rate=16000, t0=t_restart)
            return sessions["second"]

    # What the microphone hears: the first server, a gap, then the second.
    probe = RingSession(
        str(tmp_path / "probe.ring"), second_far, rate=16000, t0=t_restart
    )
    heard[int(restart_at * SR) :] = 0.0
    heard += probe.heard(n, mic_t0=first.t0)
    probe.close()
    echo = echo_of(heard, room(seed=2))
    mic = echo + white(n, 5, 0.001)
    aec = KalmanEchoCanceller(reference=path)
    out = run_live(aec, mic, first, on_chunk=on_chunk)
    assert attenuation(echo, out, 3.0, 5.0) > 30
    assert attenuation(echo, out, 9.0, 12.0) > 30
    assert aec.stats()["reference"]["sample_rate"] == 16000
    aec.close()
    sessions["second"].close()


def test_resynchronises_after_the_playback_stream_stalls(tmp_path):
    """The TTS process freezes for 300 ms: its frames now play later than the
    reference assumed. The timestamps reveal the slip."""
    path = str(tmp_path / "tts.playback.ring")
    rate, block = 24000, 1024
    far = far_24k()
    session = RingSession(path, far, rate=rate, block=block)
    stall_block = int(5.0 * rate) // block
    stall = 0.3

    def advance(now):  # as RingSession.advance, with a pause before one block
        while True:
            k = session.written
            when = session.t0 + k * block / rate + (stall if k >= stall_block else 0.0)
            if when > now:
                return
            chunk = np.zeros(block, np.float32)
            src = far[k * block : (k + 1) * block]
            chunk[: len(src)] = src
            session.ring.write(chunk, play_time=when + session.latency)
            session.written += 1

    session.advance = advance
    n = 11 * SR
    heard = session.heard(n)
    cut = int(round((stall_block * block / rate + session.latency) * SR))
    late = np.zeros(n, np.float32)
    late[cut + int(stall * SR) :] = heard[cut : n - int(stall * SR)]
    late[:cut] = heard[:cut]
    echo = echo_of(late, room(seed=2))
    mic = echo + white(n, 5, 0.001)
    aec = KalmanEchoCanceller(reference=path)
    out = run_live(aec, mic, session)
    assert attenuation(echo, out, 3.0, 4.8) > 30
    assert attenuation(echo, out, 8.0, 11.0) > 30
    assert aec.stats()["reference"]["resyncs"] >= 2
    aec.close()
    session.close()


# ---------------------------------------------------------------------------
# In the pipeline
# ---------------------------------------------------------------------------


class LevelVAD(VAD):
    """Speech wherever a 20 ms frame is louder than -40 dBFS."""

    frame_samples = 320

    def __call__(self, frame):
        return 1.0 if float(np.sqrt(np.mean(frame**2))) > 0.01 else 0.0


class CountingASR(StreamingASR):
    def __init__(self):
        self.heard = []

    def reset(self):
        pass

    def accept(self, audio):
        self.heard.append(audio.copy())
        return []

    def flush(self):
        return [ASRUpdate(delta="x")]


class Turns(PipelineListener):
    def __init__(self):
        self.starts, self.ends = [], []

    def on_speech_start(self, abs_start):
        self.starts.append(abs_start)

    def on_speech_end(self, info):
        self.ends.append(info)


def pipeline(aec=None, **cfg):
    turns = Turns()
    asr = CountingASR()
    components = {
        "vad": LevelVAD(),
        "asr": asr,
        "turn": registry.build("turn", "silence"),
    }
    if aec is not None:
        components["aec"] = aec
    pipe = VoicePipeline(
        PipelineConfig(vad_onset_ms=100, max_silence_ms=700, **cfg),
        turns,
        components=components,
    )
    return pipe, turns, asr


def test_pipeline_without_aec_hears_the_agent_as_a_user_turn():
    _, _, _, _, mic = scene()
    pipe, turns, _ = pipeline()
    pipe.run_file(mic[: int(3.9 * SR)])  # only the agent has spoken so far
    assert len(turns.starts) >= 1  # the agent interrupted itself


def test_pipeline_with_aec_opens_a_turn_only_for_the_user():
    far, _, _, _, mic = scene()
    aec = KalmanEchoCanceller(reference=ArrayReference(far))
    pipe, turns, asr = pipeline(aec)
    pipe.run_file(mic[: int(3.9 * SR)])
    assert turns.starts == []  # the agent speaking does not open a turn
    pipe, turns, asr = pipeline(KalmanEchoCanceller(reference=ArrayReference(far)))
    stats = pipe.run_file(mic, chunk_ms=80)
    # Turns open only while the user is speaking (4-6 s over the agent, which
    # is the barge-in, and 6.6-7.4 s alone), never for the agent's 9 s of speech.
    # ``abs_start`` includes the pre-roll, so it is a little before the onset.
    assert turns.starts and 3.5 < turns.starts[0] < 4.1
    assert all(3.5 < t < 7.4 for t in turns.starts)
    assert len(turns.ends) == len(turns.starts)
    # The recognizer was fed the cleaned audio, not the raw microphone.
    fed = np.concatenate(asr.heard)
    assert db(fed) < db(span(mic, 4, 6)) - 3
    assert stats["per_stage_s"]["aec"] > 0
    assert pipe.describe()["aec"]["class"] == "KalmanEchoCanceller"


def test_pipeline_passes_capture_time_and_widens_pre_roll():
    seen = []

    class Probe(EchoCanceller):
        delay_ms = 16.0

        def process(self, audio, capture_time=None):
            seen.append((len(audio), capture_time))
            return audio

        def reset(self):
            seen.append("reset")

    plain, _, _ = pipeline()
    plain.load()
    pipe, _, _ = pipeline(Probe())
    pipe.load()
    assert pipe._pre_roll_max - plain._pre_roll_max == 256  # 16 ms more pre-roll
    pipe.feed(np.zeros(800, np.float32), wall0=5.0, capture_time=123.5)
    pipe.feed(np.zeros(160, np.float32))
    assert seen == [(800, 123.5), (160, None)]
    pipe.reset()
    assert seen[-1] == "reset"


def test_pipeline_config_validates_and_builds_the_aec(tmp_path):
    cfg = PipelineConfig(
        aec="kalman", aec_options={"reference": str(tmp_path / "none.ring")}
    )
    pipe = VoicePipeline(
        cfg,
        components={
            "vad": LevelVAD(),
            "asr": CountingASR(),
            "turn": registry.build("turn", "silence"),
        },
    )
    pipe.load()
    assert isinstance(pipe.aec, KalmanEchoCanceller)
    x = voice(1.0, seed=3)
    pipe.feed(x)  # no ring anywhere: the microphone still gets through
    pipe.close()
    assert PipelineConfig().aec is None  # off unless asked for


def test_stt_server_reports_and_swaps_the_aec(tmp_path, monkeypatch):
    from named_pipes.stt.server import STTConfig, STTServer

    monkeypatch.setenv("NAMED_PIPES_DIR", str(tmp_path))  # a private pipe directory
    far = voice(2.0, seed=1)
    aec = KalmanEchoCanceller(reference=ArrayReference(far))
    components = {
        "vad": LevelVAD(),
        "asr": CountingASR(),
        "turn": registry.build("turn", "silence"),
        "aec": aec,
    }
    server = STTServer(
        STTConfig(name="stt-aec-test", preload=False, verbose=False),
        components=components,
    )
    sent = []
    server.send_event = lambda event, pid=None, **kw: sent.append((event, kw))
    try:
        server._pipeline.load()
        server._pipeline.feed(echo_of(far, room(seed=2)))
        server._handle_get_stats({}, 1)
        event, payload = sent[-1]
        assert event == "stats"
        assert payload["stats"]["aec"]["reference"]["connected"] is True
        assert payload["stats"]["per_stage_s"]["aec"] > 0
        server._handle_get_pipeline({}, 1)
        assert (
            sent[-1][1]["pipeline"]["aec"]["name"] == ""
        )  # injected, not from the registry
        assert "aec" in sent[-1][1]["config"]
        server._handle_set_pipeline({"aec": "nope"}, 1)
        assert sent[-1][0] == "error" and "unknown aec" in sent[-1][1]["message"]
    finally:
        server.close()
