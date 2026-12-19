"""SharedAudioRing: a single-writer, multi-reader audio ring in shared memory."""

import os
import struct
import subprocess
import sys
import time

import numpy as np
import pytest

from named_pipes.pipes.ring import (
    HEADER_SIZE,
    MAGIC,
    RingError,
    SharedAudioRing,
    StreamClock,
    ring_path,
)


@pytest.fixture
def path(tmp_path):
    return str(tmp_path / "test.ring")


def ramp(start: int, n: int) -> np.ndarray:
    """Frame ``i`` holds the value ``i``: any misplaced frame is visible."""
    return np.arange(start, start + n, dtype=np.float32)


def test_reader_sees_what_the_writer_wrote(path):
    with SharedAudioRing.create(path, 24000, capacity=1000) as w:
        assert w.write(ramp(0, 300)) == 0
        assert w.write(ramp(300, 200)) == 300
        with SharedAudioRing.open(path) as r:
            assert (r.sample_rate, r.channels, r.capacity) == (24000, 1, 1000)
            assert r.writer_pid == os.getpid() and r.epoch == w.epoch
            assert r.write_pos == 500
            data, lo, hi = r.read(100, 300)
            assert (lo, hi) == (100, 400)
            np.testing.assert_array_equal(data[:, 0], ramp(100, 300))


def test_header_layout_is_the_documented_one(path):
    """Other languages read this file from the spec in ring.py's docstring."""
    with SharedAudioRing.create(path, 22050, capacity=64, channels=2) as w:
        w.write(np.ones((10, 2), np.float32), play_time=12.5)
        with open(path, "rb") as f:
            raw = f.read()
    assert len(raw) == HEADER_SIZE + 64 * 2 * 4
    magic, version, header, rate, channels, fmt = struct.unpack_from("<8sIIIII", raw, 0)
    assert (magic, version, header) == (MAGIC, 1, 128)
    assert (rate, channels, fmt) == (22050, 2, 1)
    capacity, epoch, pid = struct.unpack_from("<QQQ", raw, 32)
    assert capacity == 64 and epoch != 0 and pid == os.getpid()
    seq, flags, write_pos, anchor_frame, anchor_ns = struct.unpack_from(
        "<IIQqq", raw, 64
    )
    assert seq % 2 == 0 and flags == 0  # even: consistent; bit 0 set on close
    assert (write_pos, anchor_frame, anchor_ns) == (10, 0, 12_500_000_000)
    assert struct.unpack_from("<4f", raw, 128) == (1.0, 1.0, 1.0, 1.0)


def test_wraps_and_reports_overwritten_frames_as_missing(path):
    with SharedAudioRing.create(path, 16000, capacity=100) as w:
        for i in range(0, 350, 50):
            w.write(ramp(i, 50))
        with SharedAudioRing.open(path) as r:
            # Frames 250..349 survive; older ones were overwritten.
            data, lo, hi = r.read(200, 150)
            assert (lo, hi) == (250, 350)
            np.testing.assert_array_equal(data[:50, 0], 0.0)
            np.testing.assert_array_equal(data[50:, 0], ramp(250, 100))
            np.testing.assert_array_equal(r.read_latest(30)[:, 0], ramp(320, 30))


def test_frames_not_written_yet_are_zero(path):
    with SharedAudioRing.create(path, 16000, capacity=100) as w:
        w.write(ramp(1, 40))
        with SharedAudioRing.open(path) as r:
            data, lo, hi = r.read(30, 30)
            assert (lo, hi) == (30, 40)
            np.testing.assert_array_equal(data[:10, 0], ramp(31, 10))
            np.testing.assert_array_equal(data[10:, 0], 0.0)
            _, lo, hi = r.read(500, 10)
            assert lo == hi
            # Before the stream began: silence, not an error.
            data, lo, hi = r.read(-20, 30)
            assert (lo, hi) == (0, 10) and not data[:20].any()


def test_a_block_longer_than_the_ring_keeps_its_newest_part(path):
    with SharedAudioRing.create(path, 16000, capacity=64) as w:
        w.write(ramp(0, 200))
        assert w.write_pos == 200
        with SharedAudioRing.open(path) as r:
            np.testing.assert_array_equal(r.read_latest(64)[:, 0], ramp(136, 64))


def test_readers_are_independent_and_do_not_consume(path):
    with SharedAudioRing.create(path, 16000, capacity=256) as w:
        w.write(ramp(0, 100))
        with SharedAudioRing.open(path) as a, SharedAudioRing.open(path) as b:
            for _ in range(3):  # reading twice gives the same audio
                np.testing.assert_array_equal(a.read(10, 50)[0], b.read(10, 50)[0])
            w.write(ramp(100, 100))
            assert a.write_pos == b.write_pos == 200


def test_writing_never_waits_for_readers(path):
    """The property a FIFO lacks: no reader, or a stalled one, costs nothing."""
    with SharedAudioRing.create(path, 48000, capacity=4800) as w:
        stalled = SharedAudioRing.open(path)  # attached, never reads
        for i in range(2000):  # 200x the ring's length
            w.write(ramp(i * 480, 480))
        assert w.write_pos == 960_000
        np.testing.assert_array_equal(
            stalled.read_latest(480)[:, 0], ramp(960_000 - 480, 480)
        )
        stalled.close()


def test_anchor_maps_frames_to_time(path):
    with (
        SharedAudioRing.create(path, 24000, capacity=48000) as w,
        SharedAudioRing.open(path) as r,
    ):
        assert r.snapshot().frame_at(5.0, 24000) is None  # no timestamps yet
        w.write(np.zeros(1024, np.float32), play_time=100.0)
        w.write(np.zeros(1024, np.float32), play_time=100.0 + 1024 / 24000)
        snap = r.snapshot()
        assert snap.anchor_frame == 1024
        assert snap.frame_at(100.0, 24000) == pytest.approx(0.0, abs=1e-3)
        assert snap.frame_at(100.5, 24000) == pytest.approx(12000.0, abs=1e-3)


def test_a_write_during_a_read_costs_only_the_overwritten_frames(path, monkeypatch):
    """The writer lands between the reader's look at the header and its copy."""
    capacity, block, n = 4096, 256, 2048
    with (
        SharedAudioRing.create(path, 16000, capacity=capacity) as w,
        SharedAudioRing.open(path) as r,
    ):
        pos = 0

        def write(blocks):
            nonlocal pos
            for _ in range(blocks):
                w.write(ramp(pos, block))
                pos += block

        write(2 * capacity // block)  # the ring has wrapped
        snapshot = r.snapshot

        def read_while_writing(blocks):
            # read() looks at the header once before copying and once after;
            # the writer lands in between.
            looks = 0

            def racing_snapshot():
                nonlocal looks
                looks += 1
                snap = snapshot()
                if looks == 1:
                    write(blocks)
                return snap

            # Reach back to the oldest frames, where the writer lands next.
            start = pos - capacity + 64
            monkeypatch.setattr(r, "snapshot", racing_snapshot)
            data, lo, hi = r.read(start, n)
            monkeypatch.setattr(r, "snapshot", snapshot)
            assert looks == 2
            return start, data, lo, hi

        # Blocks written mid-read: none, some of the window, all but its last
        # 64 frames, all of it, and more than the whole ring.
        for blocks in (0, 1, 3, 8, 9, 16, 40):
            start, data, lo, hi = read_while_writing(blocks)
            survivors = max(0, n - max(0, blocks * block - 64))
            assert hi - lo == survivors, blocks
            if survivors:
                assert hi == start + n
                got = data[lo - start : hi - start, 0]
                assert np.array_equal(got, ramp(lo, survivors)), blocks
            assert not data[: lo - start].any(), blocks  # lost frames are zero


#: Frames hold their index modulo this, so they stay exact in float32 however
#: long the writer runs. It is not a multiple of the ring's capacity, so a
#: frame from another lap is always visible.
_PERIOD = 8_388_593

#: A writer in a process of its own, paced roughly like an audio callback.
_WRITER = """
import sys, time
import numpy as np
from named_pipes.pipes.ring import SharedAudioRing

path, capacity, block, period = sys.argv[1], *map(int, sys.argv[2:])
with SharedAudioRing.create(path, 16000, capacity=capacity) as w:
    pos = 0
    while True:
        w.write((np.arange(pos, pos + block) % period).astype(np.float32))
        pos += block
        if pos == 2 * capacity:
            print("wrapped", flush=True)
        time.sleep(0.00005)
"""


def test_concurrent_reads_never_return_torn_or_stale_frames(path):
    """A reader racing the writer gets real frames or zeros — never a mix.

    The writer runs in another process: two threads of one interpreter take
    turns, so a writer thread never lands in the middle of a read.
    """
    capacity, block = 4096, 256
    writer = subprocess.Popen(
        [sys.executable, "-c", _WRITER, path, str(capacity), str(block), str(_PERIOD)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        # The oldest frames exist only once the ring has wrapped.
        if writer.stdout.readline().strip() != "wrapped":
            pytest.fail(f"the writer did not start: {writer.communicate()[1]}")

        with SharedAudioRing.open(path) as r:
            deadline = time.monotonic() + 30
            checked = moves = 0
            last = -1
            while moves < 2000 and time.monotonic() < deadline:
                pos = r.write_pos
                moves += pos != last
                last = pos
                # Reach back to the oldest frames, where the writer lands next.
                start = pos - capacity + 64
                data, lo, hi = r.read(start, 2048)
                if hi > lo:
                    got = data[lo - start : hi - start, 0]
                    want = (np.arange(lo, hi) % _PERIOD).astype(np.float32)
                    assert np.array_equal(got, want), (lo, hi)
                    checked += hi - lo
                assert not data[: lo - start].any(), (lo, hi)
            assert moves >= 2000, "the writer did not keep moving under the reader"
            assert checked > 0
    finally:
        writer.kill()
        writer.communicate()


def test_another_process_reads_the_ring(path):
    with SharedAudioRing.create(path, 16000, capacity=1000) as w:
        w.write(ramp(0, 500), play_time=42.0)
        code = (
            "import sys\n"
            "from named_pipes.pipes.ring import SharedAudioRing\n"
            "r = SharedAudioRing.open(sys.argv[1])\n"
            "d, lo, hi = r.read(100, 5)\n"
            "print(r.writer_pid, lo, hi, d[:, 0].tolist(), r.snapshot().anchor_time_ns)\n"
        )
        out = subprocess.run(
            [sys.executable, "-c", code, path],
            check=True,
            capture_output=True,
            text=True,
            timeout=60,
        ).stdout
    assert out.strip() == (
        f"{os.getpid()} 100 105 [100.0, 101.0, 102.0, 103.0, 104.0] 42000000000"
    )


def test_recreating_the_ring_is_visible_to_attached_readers(path):
    first = SharedAudioRing.create(path, 16000, capacity=100)
    reader = SharedAudioRing.open(path)
    assert not reader.replaced() and reader.writer_alive()
    second = SharedAudioRing.create(path, 24000, capacity=100)  # server restarted
    assert reader.replaced()
    assert second.epoch != first.epoch
    first.close()  # the old writer must not delete its successor's file
    assert os.path.exists(path)
    assert SharedAudioRing.open(path).sample_rate == 24000
    reader.close()
    second.close()
    assert not os.path.exists(path)


def test_writer_close_marks_the_ring_closed_and_removes_it(path):
    w = SharedAudioRing.create(path, 16000, capacity=100)
    r = SharedAudioRing.open(path)
    assert not r.snapshot().closed
    w.close()
    assert r.snapshot().closed and r.replaced()
    assert not os.path.exists(path)
    r.close()


def test_rejects_files_that_are_not_rings(tmp_path):
    bogus = tmp_path / "bogus.ring"
    bogus.write_bytes(b"x" * 400)
    with pytest.raises(RingError, match="not a named-pipes audio ring"):
        SharedAudioRing.open(str(bogus))
    short = tmp_path / "short.ring"
    short.write_bytes(MAGIC)
    with pytest.raises(RingError, match="truncated"):
        SharedAudioRing.open(str(short))
    with pytest.raises(FileNotFoundError):
        SharedAudioRing.open(str(tmp_path / "missing.ring"))


def test_a_reader_cannot_write(path):
    with (
        SharedAudioRing.create(path, 16000, capacity=100),
        SharedAudioRing.open(path) as r,
        pytest.raises(RingError, match="read-only"),
    ):
        r.write(np.zeros(10, np.float32))


def test_ring_path_sits_beside_the_tool_pipes_but_is_not_a_fifo(tmp_path, monkeypatch):
    d = str(tmp_path)
    monkeypatch.setenv("NAMED_PIPES_DIR", d)
    assert ring_path("tts") == os.path.join(d, "tool-tts.playback.ring")
    assert ring_path("voice", "mic") == os.path.join(d, "tool-voice.mic.ring")


def test_stream_clock_ignores_late_callbacks():
    """A callback that runs 30 ms late must not stamp its audio 30 ms late."""
    clock = StreamClock()
    # Stream clock = Unix time - 1000. Three callbacks; the second is delayed.
    assert clock.unix(5.10, 5.00, now=1005.00) == pytest.approx(1005.10)
    assert clock.unix(5.20, 5.10, now=1005.13) == pytest.approx(1005.20, abs=1e-4)
    assert clock.unix(5.30, 5.20, now=1005.20) == pytest.approx(1005.30, abs=1e-4)
    # No times from the host API: fall back to "now".
    assert StreamClock().unix(0.0, 0.0, now=77.0) == 77.0
