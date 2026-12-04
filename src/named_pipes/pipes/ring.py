"""
© 2025–2026, Stefan Webb. Some Rights Reserved.

Except where otherwise noted, this work is licensed under a
Creative Commons Attribution-ShareAlike 4.0 International License
https://creativecommons.org/licenses/by-sa/4.0/deed.en

SharedAudioRing — a single-writer, multi-reader audio ring in shared memory.

A named pipe is consume-once: every extra reader needs its own copy, and a
reader that falls behind blocks the writer. A ring is the opposite trade. One
process writes audio into a memory-mapped file; any number of processes read
any part of the recent past, at their own pace, without the writer knowing
they exist. The writer never blocks and never waits, so it is safe to call
from an audio callback. A reader that is too slow loses the oldest audio
instead of stalling anyone.

The ring carries samples only. Discovery, control and wake-ups stay on the
named pipes (see ``TTSServer``'s ``get_playback_ring`` command).

File layout (all integers little-endian; the file is ``128 + capacity *
channels * 4`` bytes)::

    offset  type  field
    0       8s    magic            b"NPRING01"
    8       u32   version          1
    12      u32   header_size      128 (offset of the first sample)
    16      u32   sample_rate      Hz
    20      u32   channels
    24      u32   sample_format    1 = float32
    32      u64   capacity         frames the ring holds
    40      u64   epoch            random, non-zero; changes when a ring is re-created
    48      u64   writer_pid
    64      u32   seq              sequence lock: odd while the writer is updating
    68      u32   flags            bit 0: the writer closed the ring
    72      u64   write_pos        frames written since creation (never wraps)
    80      i64   anchor_frame     a frame index ...
    88      i64   anchor_time_ns   ... and the Unix time (ns) it is heard; 0 = unknown
    128     f32   samples          frame f, channel c at (f % capacity) * channels + c

Reading, in any language:

1. Read ``seq``. If it is odd, the writer is mid-update: retry.
2. Read ``write_pos`` (and the anchor), then ``seq`` again. If it changed, retry.
3. Frames ``[write_pos - capacity, write_pos)`` are available. Copy what you need.
4. Repeat 1–2. Frames below the new ``write_pos - capacity`` were overwritten
   while you copied: discard them.

The anchor maps frame indices to wall-clock time, which lets a reader line the
ring up with another audio stream (for echo cancellation: the microphone).

The file is created under a temporary name and renamed into place, so a reader
never sees a half-initialised header. A writer that restarts replaces the file;
readers notice through :meth:`SharedAudioRing.replaced` and re-open the path.
"""

from __future__ import annotations

import mmap
import os
import secrets
import struct
import time
from dataclasses import dataclass

import numpy as np

MAGIC = b"NPRING01"
VERSION = 1
HEADER_SIZE = 128
FORMAT_FLOAT32 = 1
FLAG_CLOSED = 1

# Header slots, as indices into little-endian u32 / u64 / i64 views of the header.
_U32_VERSION = 2
_U32_HEADER_SIZE = 3
_U32_SAMPLE_RATE = 4
_U32_CHANNELS = 5
_U32_FORMAT = 6
_U64_CAPACITY = 4
_U64_EPOCH = 5
_U64_WRITER_PID = 6
_U32_SEQ = 16
_U32_FLAGS = 17
_U64_WRITE_POS = 9
_I64_ANCHOR_FRAME = 10
_I64_ANCHOR_TIME = 11

#: Snapshot attempts before a reader gives up on a writer stuck mid-update.
_MAX_SPINS = 2000


class RingError(OSError):
    """The file is not a ring this version can read, or the ring is unusable."""


def ring_path(tool: str, stream: str = "playback") -> str:
    """Conventional path of a tool server's ring: ``/tmp/tool-NAME.STREAM.ring``.

    The name sits beside the tool's FIFOs but is a regular file, so pipe
    discovery (``cpipe --list``) and orphaned-FIFO cleanup ignore it.
    """
    return f"/tmp/tool-{tool}.{stream}.ring"


@dataclass(frozen=True)
class RingSnapshot:
    """A consistent view of the ring's moving state."""

    write_pos: int
    anchor_frame: int
    anchor_time_ns: int
    closed: bool

    def frame_at(self, unix_time: float, sample_rate: int) -> float | None:
        """Frame index heard at ``unix_time`` (``None`` if the ring has no anchor)."""
        if self.anchor_time_ns == 0:
            return None
        dt = unix_time - self.anchor_time_ns / 1e9
        return self.anchor_frame + dt * sample_rate


class StreamClock:
    """Converts an audio stream's own clock to Unix time.

    PortAudio stamps each callback with times on the stream's clock: when the
    buffer reaches the DAC, when it left the ADC. Readers of a ring need Unix
    time, which both ends of an echo canceller can share. The offset between
    the two clocks is sampled in the callback, and a callback that runs late
    (the interpreter was busy) would stamp its audio late; so the smallest
    offset seen wins, relaxed slowly so real clock drift is followed.
    """

    #: Fastest the offset may grow, as a rate (500 ppm covers any real drift).
    SLEW = 500e-6

    def __init__(self):
        self._offset: float | None = None
        self._last = 0.0

    def unix(self, stream_time: float, current_time: float, now: float) -> float:
        """Unix time of ``stream_time``, given that the stream clock read
        ``current_time`` when the wall clock read ``now``."""
        if not current_time or not stream_time or current_time <= 0.0:
            return now  # the host API reports no times
        offset = now - current_time
        if self._offset is None or offset < self._offset:
            self._offset = offset
        else:
            self._offset += min(offset - self._offset, self.SLEW * (now - self._last))
        self._last = now
        return stream_time + self._offset


class SharedAudioRing:
    """Memory-mapped audio ring. Use :meth:`create` to write, :meth:`open` to read.

    Not thread-safe: one writer thread, and each reader object used from one
    thread. Separate reader objects (in any process) are independent.
    """

    def __init__(self, path: str, fd: int, mm: mmap.mmap, *, writer: bool):
        self.path = path
        self._fd = fd
        self._mm = mm
        self.is_writer = writer
        self._u32 = np.frombuffer(mm, dtype="<u4", count=HEADER_SIZE // 4)
        self._u64 = np.frombuffer(mm, dtype="<u8", count=HEADER_SIZE // 8)
        self._i64 = np.frombuffer(mm, dtype="<i8", count=HEADER_SIZE // 8)
        if bytes(mm[:8]) != MAGIC:
            self._release()
            raise RingError(f"{path}: not a named-pipes audio ring")
        if int(self._u32[_U32_VERSION]) != VERSION:
            version = int(self._u32[_U32_VERSION])
            self._release()
            raise RingError(f"{path}: unsupported ring version {version}")
        if int(self._u32[_U32_FORMAT]) != FORMAT_FLOAT32:
            self._release()
            raise RingError(f"{path}: unsupported sample format")
        self.sample_rate = int(self._u32[_U32_SAMPLE_RATE])
        self.channels = int(self._u32[_U32_CHANNELS])
        self.capacity = int(self._u64[_U64_CAPACITY])
        self.epoch = int(self._u64[_U64_EPOCH])
        self.writer_pid = int(self._u64[_U64_WRITER_PID])
        header = int(self._u32[_U32_HEADER_SIZE])
        need = header + self.capacity * self.channels * 4
        if self.capacity <= 0 or self.channels <= 0 or len(mm) < need:
            self._release()
            raise RingError(f"{path}: truncated or corrupt ring")
        self._data = np.frombuffer(
            mm, dtype="<f4", count=self.capacity * self.channels, offset=header
        ).reshape(self.capacity, self.channels)
        self._inode = os.fstat(fd).st_ino
        self._write_pos = int(self._u64[_U64_WRITE_POS]) if writer else 0
        self._closed = False

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------

    @classmethod
    def create(
        cls,
        path: str,
        sample_rate: int,
        *,
        seconds: float = 10.0,
        capacity: int | None = None,
        channels: int = 1,
    ) -> SharedAudioRing:
        """Create (or replace) the ring at ``path`` and return its writer."""
        if capacity is None:
            capacity = int(round(seconds * sample_rate))
        if capacity <= 0 or channels <= 0 or sample_rate <= 0:
            raise ValueError("capacity, channels and sample_rate must be positive")
        size = HEADER_SIZE + capacity * channels * 4
        tmp = f"{path}.{os.getpid()}.tmp"
        # Owner-only: the ring holds audio, and only this user's servers read it.
        fd = os.open(tmp, os.O_RDWR | os.O_CREAT | os.O_TRUNC, 0o600)
        try:
            os.ftruncate(fd, size)
            mm = mmap.mmap(fd, size, access=mmap.ACCESS_WRITE)
            # Touch every page now so the audio thread never takes a first-use
            # page fault.
            mm[:] = bytes(size)
            struct.pack_into(
                "<8sIIIII4xQQQ",
                mm,
                0,
                MAGIC,
                VERSION,
                HEADER_SIZE,
                sample_rate,
                channels,
                FORMAT_FLOAT32,
                capacity,
                secrets.randbits(63) | 1,
                os.getpid(),
            )
            os.replace(tmp, path)
        except BaseException:
            os.close(fd)
            try:
                os.remove(tmp)
            except OSError:
                pass
            raise
        return cls(path, fd, mm, writer=True)

    @classmethod
    def open(cls, path: str) -> SharedAudioRing:
        """Attach to an existing ring as a reader.

        Raises ``FileNotFoundError`` if there is none, :class:`RingError` if the
        file is not a usable ring.
        """
        fd = os.open(path, os.O_RDONLY)
        try:
            size = os.fstat(fd).st_size
            if size < HEADER_SIZE:
                raise RingError(f"{path}: truncated or corrupt ring")
            mm = mmap.mmap(fd, size, access=mmap.ACCESS_READ)
        except BaseException:
            os.close(fd)
            raise
        return cls(path, fd, mm, writer=False)

    # ------------------------------------------------------------------
    # Writer
    # ------------------------------------------------------------------

    def write(self, frames, play_time: float | None = None) -> int:
        """Append ``frames`` (``(n,)`` or ``(n, channels)`` float32); never blocks.

        ``play_time`` is the Unix time at which the first of these frames is
        heard (for a loudspeaker: when it leaves the DAC). Returns the frame
        index the first frame was given.
        """
        if not self.is_writer:
            raise RingError("ring opened read-only")
        block = np.asarray(frames, dtype=np.float32)
        block = block.reshape(-1, self.channels)
        n = len(block)
        start = self._write_pos
        if n == 0:
            return start
        if n > self.capacity:  # only the newest audio fits
            block = block[n - self.capacity :]
        seq = int(self._u32[_U32_SEQ])
        self._u32[_U32_SEQ] = (seq + 1) & 0xFFFFFFFF  # odd: update in progress
        first = (start + n - len(block)) % self.capacity
        head = min(len(block), self.capacity - first)
        self._data[first : first + head] = block[:head]
        if head < len(block):
            self._data[: len(block) - head] = block[head:]
        self._write_pos = start + n
        self._u64[_U64_WRITE_POS] = self._write_pos
        if play_time is not None:
            self._i64[_I64_ANCHOR_FRAME] = start
            self._i64[_I64_ANCHOR_TIME] = int(play_time * 1e9)
        self._u32[_U32_SEQ] = (seq + 2) & 0xFFFFFFFF  # even: consistent again
        return start

    # ------------------------------------------------------------------
    # Reader
    # ------------------------------------------------------------------

    def snapshot(self) -> RingSnapshot | None:
        """Read the moving header fields consistently.

        Returns ``None`` if the writer appears stuck mid-update (it died while
        writing); treat the ring as dead and re-open the path later.
        """
        for spin in range(_MAX_SPINS):
            s1 = int(self._u32[_U32_SEQ])
            if s1 & 1:
                if spin > 50:
                    time.sleep(0)  # let the writer run
                continue
            pos = int(self._u64[_U64_WRITE_POS])
            frame = int(self._i64[_I64_ANCHOR_FRAME])
            when = int(self._i64[_I64_ANCHOR_TIME])
            flags = int(self._u32[_U32_FLAGS])
            if int(self._u32[_U32_SEQ]) == s1:
                return RingSnapshot(pos, frame, when, bool(flags & FLAG_CLOSED))
        return None

    @property
    def write_pos(self) -> int:
        """Frames written so far (0 if the ring cannot be read consistently)."""
        if self.is_writer:
            return self._write_pos
        snap = self.snapshot()
        return snap.write_pos if snap is not None else 0

    def read(self, start: int, n: int) -> tuple[np.ndarray, int, int]:
        """Copy frames ``[start, start + n)``.

        Returns ``(frames, lo, hi)``: ``frames`` has shape ``(n, channels)``;
        ``[lo, hi)`` is the range of frame indices that hold real audio. Frames
        outside it — already overwritten, or not written yet — are zero.
        """
        out = np.zeros((max(n, 0), self.channels), dtype=np.float32)
        snap = self.snapshot()
        if snap is None or n <= 0:
            return out, start, start
        lo = max(start, snap.write_pos - self.capacity, 0)
        hi = min(start + n, snap.write_pos)
        if hi <= lo:
            return out, lo, lo
        first = lo % self.capacity
        count = hi - lo
        head = min(count, self.capacity - first)
        dst = lo - start
        out[dst : dst + head] = self._data[first : first + head]
        if head < count:
            out[dst + head : dst + count] = self._data[: count - head]
        # The writer may have lapped us while we copied.
        after = self.snapshot()
        if after is None:
            out[:] = 0.0
            return out, lo, lo
        oldest = after.write_pos - self.capacity
        if oldest > lo:
            lost = min(oldest, hi) - lo
            out[dst : dst + lost] = 0.0
            lo += lost
        return out, lo, max(lo, hi)

    def read_latest(self, n: int) -> np.ndarray:
        """The most recent ``n`` frames (zero-padded at the front if fewer exist)."""
        snap = self.snapshot()
        pos = snap.write_pos if snap is not None else 0
        return self.read(pos - n, n)[0]

    def replaced(self) -> bool:
        """True if ``path`` no longer names this ring (deleted or re-created)."""
        try:
            return os.stat(self.path).st_ino != self._inode
        except OSError:
            return True

    def writer_alive(self) -> bool:
        """Best-effort check that the writing process still exists."""
        try:
            os.kill(self.writer_pid, 0)
        except ProcessLookupError:
            return False
        except OSError:
            return True  # exists, owned by someone else
        return True

    # ------------------------------------------------------------------
    # Cleanup
    # ------------------------------------------------------------------

    def _release(self) -> None:
        # NumPy views pin the mapping; drop them before closing it.
        self._data = self._u32 = self._u64 = self._i64 = None
        try:
            self._mm.close()
        except (BufferError, ValueError):
            pass
        try:
            os.close(self._fd)
        except OSError:
            pass

    def close(self, unlink: bool | None = None) -> None:
        """Detach. A writer also marks the ring closed and removes the file
        (pass ``unlink=False`` to leave it)."""
        if self._closed:
            return
        self._closed = True
        if self.is_writer:
            self._u32[_U32_FLAGS] = int(self._u32[_U32_FLAGS]) | FLAG_CLOSED
            if unlink is None:
                unlink = True
        if unlink and not self.replaced():
            try:
                os.remove(self.path)
            except OSError:
                pass
        self._release()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def __del__(self):
        try:
            self.close(unlink=False if not getattr(self, "is_writer", False) else None)
        except Exception:
            pass
