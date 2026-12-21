"""
© 2025–2026, Stefan Webb. Some Rights Reserved.

Except where otherwise noted, this work is licensed under a
Creative Commons Attribution-ShareAlike 4.0 International License
https://creativecommons.org/licenses/by-sa/4.0/deed.en

"""

import errno
import fcntl
import importlib.metadata
import json
import os
import select
import stat
import subprocess
import time

from named_pipes.errors import NotAPipeError, ServerAlreadyRunningError
from named_pipes.paths import LOCK_SUFFIX, TOOL_PREFIX, lock_path, pipe_dir


def get_version() -> str:
    """Return the installed package version.

    For editable installs, appends git commit info when not on a tagged commit:
    e.g. "0.3.0" at the tag, or "0.3.0-3-gabcdef" three commits ahead.
    Falls back to importlib.metadata for non-editable installs or when git is unavailable.
    """
    try:
        dist = importlib.metadata.Distribution.from_name("named-pipes")
        direct_url_text = dist.read_text("direct_url.json")
        if direct_url_text:
            direct_url = json.loads(direct_url_text)
            if direct_url.get("dir_info", {}).get("editable", False):
                src_dir = direct_url.get("url", "").removeprefix("file://")
                result = subprocess.run(
                    ["git", "describe", "--tags", "--long"],
                    check=False,
                    cwd=src_dir,
                    capture_output=True,
                    text=True,
                    timeout=5,
                )
                if result.returncode == 0:
                    # Format from git: v0.3.0-3-gabcdef
                    parts = result.stdout.strip().rsplit("-", 2)
                    tag = parts[0].lstrip("v")
                    n_commits = int(parts[1])
                    commit_hash = parts[2]
                    if n_commits == 0:
                        return tag
                    return f"{tag}-{n_commits}-{commit_hash}"
    except Exception:
        pass
    return importlib.metadata.version("named-pipes")


#: Permissions of the FIFOs we create: this user only. A pipe carries prompts
#: and transcripts, and the directory (``/tmp``) is shared with other users.
FIFO_MODE = 0o600


def check_fifo(path: str) -> None:
    """Raise unless *path* is a named pipe that belongs to this user.

    ``NotAPipeError`` if something else is there (a regular file, a symlink)
    or it is another user's: in a shared directory, anyone could have put a
    file at a name we are about to open and read or write.
    """
    st = os.lstat(path)
    if not stat.S_ISFIFO(st.st_mode):
        raise NotAPipeError(errno.EEXIST, f"{path} exists and is not a named pipe")
    if st.st_uid != os.geteuid():
        raise NotAPipeError(errno.EACCES, f"{path} belongs to another user")


def ensure_pipe(path: str) -> None:
    """Create the named pipe at *path* unless it is already there."""
    try:
        os.mkfifo(path, FIFO_MODE)
    except FileExistsError:
        pass
    check_fifo(path)


def remove_pipe(path: str) -> None:
    """Remove the named pipe at *path*; nothing happens if it is not one."""
    try:
        if stat.S_ISFIFO(os.lstat(path).st_mode):
            os.remove(path)
    except FileNotFoundError:
        pass


def open_pipe(path: str, *, nonblocking: bool = False) -> int:
    """Open the named pipe at *path* for reading and writing.

    ``O_RDWR`` so the open never waits for the other end and the reader never
    sees end-of-file when a writer closes. ``O_NOFOLLOW`` so a symlink swapped
    in for the pipe is refused rather than followed.
    """
    flags = os.O_RDWR | getattr(os, "O_NOFOLLOW", 0)
    if nonblocking:
        flags |= os.O_NONBLOCK
    return os.open(path, flags)


def write_all(fd: int, data: bytes, timeout: float) -> bool:
    """Write all of *data* to the non-blocking pipe *fd*.

    Returns ``False`` if the pipe stays full for *timeout* seconds, or cannot
    be written at all: whoever should be reading it is not. A blocking write
    would wait for that reader for ever. Part of *data* may have been written.
    """
    view = memoryview(data)
    deadline = None
    while view:
        try:
            view = view[os.write(fd, view) :]
        except BlockingIOError:
            # Full. Wait for the reader to make room, but only so long in all.
            if deadline is None:
                deadline = time.monotonic() + timeout
            remaining = deadline - time.monotonic()
            if remaining <= 0 or not select.select([], [fd], [], remaining)[1]:
                return False
        except OSError:
            return False
    return True


class ServerLock:
    """The lock that makes one process the only server of a tool name.

    Held from :func:`acquire_server_lock` until :meth:`release`. The kernel
    drops it when the process dies, however it dies, so a crashed server
    never blocks its successor.
    """

    def __init__(self, path: str, fd: int):
        self.path = path
        self._fd: int | None = fd

    def fileno(self) -> int:
        if self._fd is None:
            raise ValueError("lock has been released")
        return self._fd

    def release(self) -> None:
        """Give the name up and remove the lock file. Safe to call twice."""
        fd, self._fd = self._fd, None
        if fd is None:
            return
        try:
            os.remove(self.path)  # while still locked: see acquire_server_lock
        except OSError:
            pass
        try:
            os.close(fd)
        except OSError:
            pass


def _lock_file(path: str, name: str | None = None) -> ServerLock:
    """Lock the file at *path*, creating it; see :func:`acquire_server_lock`."""
    flags = os.O_RDWR | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0)
    while True:
        fd = os.open(path, flags, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            os.close(fd)
            if exc.errno in (errno.EWOULDBLOCK, errno.EAGAIN):
                raise ServerAlreadyRunningError(name or path) from None
            raise
        # A server that was shutting down may have removed the file between
        # our open and our lock; a lock on a file nobody can find guards
        # nothing, so take it again on the file that is there now.
        try:
            current = os.stat(path).st_ino == os.fstat(fd).st_ino
        except FileNotFoundError:
            current = False
        if current:
            return ServerLock(path, fd)
        os.close(fd)


def acquire_server_lock(name: str) -> ServerLock:
    """Become the only server named *name*, or raise ``ServerAlreadyRunningError``.

    Two servers on one FIFO would each read part of the traffic, and the
    first to exit would delete the pipe the other is still serving.
    """
    lock = _lock_file(lock_path(name), name)
    try:
        os.ftruncate(lock.fileno(), 0)
        os.write(lock.fileno(), f"{os.getpid()}\n".encode())
    except OSError:
        pass  # the pid is a convenience for whoever looks; the lock is held
    return lock


def remove_stale_locks(folder: str | None = None) -> list[str]:
    """Remove the lock files in *folder* that no running server holds.

    A server that was killed leaves its lock file behind. The file is
    harmless, since the kernel released the lock, but it is litter. Returns
    the paths removed.
    """
    folder = folder or pipe_dir()
    removed: list[str] = []
    try:
        names = [n for n in os.listdir(folder) if n.startswith(TOOL_PREFIX)]
    except OSError:
        return removed
    for file_name in names:
        if not file_name.endswith(LOCK_SUFFIX):
            continue
        path = os.path.join(folder, file_name)
        try:
            if not stat.S_ISREG(os.lstat(path).st_mode):
                continue
            # Taking the lock proves nobody holds it; releasing removes the file.
            lock = _lock_file(path)
        except (ServerAlreadyRunningError, OSError):
            continue
        lock.release()
        removed.append(path)
    return removed


def server_is_running(name: str) -> bool:
    """True if a server named *name* holds its lock, i.e. is running now.

    Unlike a look at the pipe, this is not fooled by clients that still hold
    a crashed server's pipe open, nor by a server that has not yet created it.
    """
    try:
        lock = acquire_server_lock(name)
    except ServerAlreadyRunningError:
        return True
    except OSError:
        return False
    lock.release()
    return False


def _is_fifo_connected(path: str) -> bool:
    """Return True if at least one process has the read end of *path* open.

    Uses a non-blocking O_WRONLY open: this succeeds instantly when a reader
    exists and fails with ENXIO when none does.  Works on Linux and macOS
    without spawning any subprocess or enumerating processes.

    Processes that open the FIFO O_RDWR (as our servers do) count as readers,
    so the test correctly identifies live server pipes.  The temporary write-end
    fd is closed immediately; because the server already holds O_RDWR the
    reference count never drops to zero and no POLLHUP is delivered to readers.

    Only call this on our own pipes. A reader that opened a FIFO read-only
    (as other programs do) sees end-of-file when this probe closes.
    """
    try:
        fd = os.open(path, os.O_WRONLY | os.O_NONBLOCK)
    except OSError as exc:
        if exc.errno == errno.ENXIO:
            return False
        raise
    try:
        os.close(fd)
    except OSError:
        pass
    return True


def list_fifos(folder: str | None = None, prefix: str = TOOL_PREFIX) -> list[str]:
    """Named pipes directly inside *folder* whose name starts with *prefix*, sorted.

    Not recursive, and by default only ``tool-*``: every pipe this package
    creates sits at the top of one directory, and the other FIFOs under a
    shared ``/tmp`` belong to other programs and are none of our business.
    """
    folder = folder or pipe_dir()
    fifos: list[str] = []
    try:
        with os.scandir(folder) as entries:
            for entry in entries:
                if not entry.name.startswith(prefix):
                    continue
                try:
                    if stat.S_ISFIFO(entry.stat(follow_symlinks=False).st_mode):
                        fifos.append(entry.path)
                except OSError:
                    pass
    except OSError:
        return []
    return sorted(fifos)


def _pids_from_proc(real_paths: set[str]) -> dict[str, list[int]] | None:
    """Linux: who has each of *real_paths* open, from ``/proc/<pid>/fd``.

    ``None`` where there is no ``/proc`` to read (macOS).
    """
    try:
        pid_strs = [e for e in os.listdir("/proc") if e.isdigit()]
    except OSError:
        return None
    found: dict[str, list[int]] = {}
    for pid_str in pid_strs:
        fd_dir = f"/proc/{pid_str}/fd"
        try:
            fds = os.listdir(fd_dir)
        except OSError:
            continue  # exited, or not ours to look at
        for fd in fds:
            try:
                target = os.readlink(f"{fd_dir}/{fd}")
            except OSError:
                continue
            if target in real_paths:
                found.setdefault(target, []).append(int(pid_str))
    return found


def _pids_from_lsof(real_paths: set[str]) -> dict[str, list[int]]:
    """macOS and others: the same from one ``lsof`` run over every process.

    ``lsof`` cannot look a FIFO up by path, so the whole table is listed.
    Output format: ``p<pid>`` then ``f<fd>`` / ``n<path>`` pairs per process.
    """
    found: dict[str, list[int]] = {}
    try:
        result = subprocess.run(
            ["lsof", "-F", "pn"],
            check=False,
            capture_output=True,
            text=True,
            timeout=30,
        )
    except (subprocess.SubprocessError, OSError):
        return found
    current_pid: int | None = None
    for line in result.stdout.splitlines():
        if line.startswith("p"):
            try:
                current_pid = int(line[1:])
            except ValueError:
                current_pid = None
        elif (
            line.startswith("n") and current_pid is not None and line[1:] in real_paths
        ):
            found.setdefault(line[1:], []).append(current_pid)
    return found


def pids_by_path(paths: list[str]) -> dict[str, list[int]]:
    """PIDs of the processes that have each of *paths* open, sorted.

    Symlinks are resolved first: the process tables report real paths
    (``/private/tmp`` on macOS). A path nobody has open maps to ``[]``.
    """
    real = {path: os.path.realpath(path) for path in paths}
    wanted = set(real.values())
    found = _pids_from_proc(wanted)
    if found is None:
        found = _pids_from_lsof(wanted)
    return {path: sorted(set(found.get(real[path], []))) for path in paths}


def get_pids_for_pipe(pipe_path: str) -> list[int]:
    """Return the PIDs of all processes that currently have *pipe_path* open.

    Uses /proc on Linux (psutil omits FIFOs on some kernels) and lsof on macOS
    and other platforms.
    """
    return pids_by_path([pipe_path])[pipe_path]


def scan_pipes(
    folder: str | None = None, *, with_pids: bool = False, prefix: str = TOOL_PREFIX
) -> dict:
    """Scan *folder* for our named pipes and classify as connected or orphaned.

    Returns::

        {
            "connected": [{"path": str, "pids": [int, ...]}, ...],
            "orphaned":  [str, ...],
        }

    Only pipes directly inside *folder* (default: :func:`paths.pipe_dir`)
    whose name starts with *prefix* are looked at; see :func:`list_fifos`.

    When *with_pids* is False (the default), connected/orphaned status is
    determined by attempting a non-blocking O_WRONLY open on each FIFO —
    O(1) per pipe, no subprocess, works on Linux and macOS.

    When *with_pids* is True, a full process scan is performed (/proc on
    Linux, lsof on macOS) to populate the ``pids`` lists.  This is slower
    but returns the PID(s) of every process that has each pipe open.
    """
    fifos = list_fifos(folder, prefix)
    connected: list[dict] = []
    orphaned: list[str] = []

    if with_pids:
        for path, pids in pids_by_path(fifos).items():
            if pids:
                connected.append({"path": path, "pids": pids})
            else:
                orphaned.append(path)
        return {"connected": connected, "orphaned": orphaned}

    for path in fifos:
        try:
            alive = _is_fifo_connected(path)
        except OSError:
            # Removed by its owner since it was listed, or another user's
            # pipe that cannot be opened: neither ours to report nor to
            # clean up. A server starting must not fail on it.
            continue
        if alive:
            connected.append({"path": path, "pids": []})
        else:
            orphaned.append(path)
    return {"connected": connected, "orphaned": orphaned}


#: Importable modules that each extra installs, per server type. Extras are
#: checked in order, so a server's own extra wins over the optional ones.
_EXTRA_MODULES: dict[str, dict[str, tuple[str, ...]]] = {
    "chat": {
        "llm": ("mlx_lm", "vllm", "transformers"),
        "transformers": ("torch",),
    },
    "tts": {
        "tts": ("numpy", "soundfile", "sounddevice", "mlx_audio", "mlx", "vllm_omni"),
        "pocket": ("pocket_tts",),
        "kokoro": ("misaki",),
    },
    "stt": {
        "stt": (
            "numpy",
            "sounddevice",
            "soundfile",
            "huggingface_hub",
            "mistral_common",
            "moonshine_voice",
            "silero_vad",
            "onnxruntime",
            "mlx_audio",
            "mlx",
        ),
        "align": ("torch", "transformers", "uroman", "num2words"),
    },
    "amt": {"amt": ("mido", "dettato", "torch"), "muscriptor": ("muscriptor",)},
    "stt-batch": {
        "stt-batch": (
            "numpy",
            "soundfile",
            "parakeet_mlx",
            "mlx",
            "mlx_audio",
            "huggingface_hub",
            "silero_vad",
            "onnxruntime",
        )
    },
}


def install_hint(exc: BaseException, kind: str) -> str | None:
    """Say how to install the module a server failed to import.

    ``kind`` is the server type (``chat``, ``tts`` or ``stt``). Returns
    ``None`` when ``exc`` is not a missing third-party module, so callers can
    fall back to the original error.
    """
    name = getattr(exc, "name", None)
    if not isinstance(exc, ModuleNotFoundError) or not name:
        return None
    module = name.partition(".")[0]
    if module == "named_pipes":
        return None
    missing = f"The {kind} server needs the {module!r} module, which is not installed."
    for extra, modules in _EXTRA_MODULES.get(kind, {}).items():
        if module in modules:
            return (
                f'{missing} Install the server\'s packages with: pip install "named-pipes[{extra}]"'
                f' (from a source checkout: pip install -e ".[{extra}]", or run it with uv run).'
            )
    if kind == "stt":
        return f"{missing} `cpipe --stt-components` lists what each component requires."
    return missing
