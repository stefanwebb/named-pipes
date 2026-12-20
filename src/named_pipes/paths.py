"""
© 2025–2026, Stefan Webb. Some Rights Reserved.

Except where otherwise noted, this work is licensed under a
Creative Commons Attribution-ShareAlike 4.0 International License
https://creativecommons.org/licenses/by-sa/4.0/deed.en

Where the pipes live. Every path this package creates is built here.

Layout, in :func:`pipe_dir` (``/tmp`` unless ``NAMED_PIPES_DIR`` is set)::

    tool-NAME                 client -> server  FIFO, created by the server
    tool-NAME-PID             server -> client  FIFO, created by that client
    tool-NAME.lock            held by the running server (one server per name)
    tool-NAME.STREAM.ring     shared-memory audio ring (a regular file)
    tool-NAME.log             output of a server the dashboard launched
    tool-NAME.out/JOB/        folder of an AMT server's MIDI files (a directory)

Set ``NAMED_PIPES_DIR`` to a directory only you can write to (for example
``$XDG_RUNTIME_DIR/named-pipes``) on a machine you share with other users.
Servers and clients must agree on it.
"""

import os
import re

#: Environment variable that overrides the directory the pipes live in.
PIPE_DIR_ENV = "NAMED_PIPES_DIR"
DEFAULT_PIPE_DIR = "/tmp"
#: Every tool pipe's file name starts with this.
TOOL_PREFIX = "tool-"
#: A running server's lock file is its pipe's name plus this.
LOCK_SUFFIX = ".lock"

_NAME_RE = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]*\Z")
_PID_SUFFIX_RE = re.compile(r"-\d+\Z")


#: Environment variable: the folder for weights this package downloads itself.
DOWNLOADS_DIR_ENV = "NAMED_PIPES_MODELS"


def downloads_dir() -> str:
    """Where weights that do not come from Hugging Face are downloaded to.

    ``$NAMED_PIPES_MODELS``, else ``~/.cache/named_pipes/models``. Weights
    from Hugging Face go to its own cache (``named_pipes.installed.hub_cache``).
    """
    root = os.environ.get(DOWNLOADS_DIR_ENV)
    if root:
        return os.path.expanduser(root)
    return os.path.join(os.path.expanduser("~"), ".cache", "named_pipes", "models")


def pipe_dir() -> str:
    """Directory that holds the pipes, lock files and rings."""
    return os.environ.get(PIPE_DIR_ENV) or DEFAULT_PIPE_DIR


def validate_tool_name(name: str) -> str:
    """Return *name* if it can name a tool, else raise ``InvalidToolNameError``.

    A name is letters, digits, ``_``, ``.`` and ``-``. It may not end in
    ``-<digits>``: that is how a client's pipe is told from a server's
    (``tool-NAME-PID``), so such a server would be invisible to discovery.
    """
    from named_pipes.errors import InvalidToolNameError

    if not isinstance(name, str) or not _NAME_RE.match(name):
        raise InvalidToolNameError(
            f"invalid tool name {name!r}: use letters, digits, '_', '.' and '-'"
        )
    if _PID_SUFFIX_RE.search(name):
        raise InvalidToolNameError(
            f"invalid tool name {name!r}: a name may not end in '-<digits>', "
            "which marks a client's pipe"
        )
    return name


def tool_pipe_path(name: str) -> str:
    """The pipe a server named *name* listens on."""
    return os.path.join(pipe_dir(), f"{TOOL_PREFIX}{name}")


def client_pipe_path(pipe_path: str, pid: int) -> str:
    """The pipe on which client *pid* receives from the server at *pipe_path*."""
    return f"{pipe_path}-{pid}"


def lock_path(name: str) -> str:
    """The lock file a running server named *name* holds."""
    return f"{tool_pipe_path(name)}{LOCK_SUFFIX}"


def log_path(name: str) -> str:
    """Where the dashboard sends the output of a server it launches."""
    return f"{tool_pipe_path(name)}.log"


def ring_path(tool: str, stream: str = "playback") -> str:
    """Conventional path of a tool server's ring: ``tool-NAME.STREAM.ring``.

    The name sits beside the tool's FIFOs but is a regular file, so pipe
    discovery (``cpipe --list``) and orphaned-FIFO cleanup ignore it.
    """
    return f"{tool_pipe_path(tool)}.{stream}.ring"


def job_output_dir(tool: str, job_id: str) -> str:
    """Default output folder of job *job_id* on any job server: ``tool-NAME.out/JOB``.

    A folder, not a FIFO, so pipe discovery (``cpipe --list``) and
    orphaned-FIFO cleanup ignore it.
    """
    return os.path.join(pipe_dir(), f"{TOOL_PREFIX}{tool}.out", job_id)


def tool_name_from_path(path: str) -> str | None:
    """The tool a server pipe belongs to; ``None`` for anything else.

    A client's pipe (``tool-NAME-PID``) is not a server pipe.
    """
    basename = os.path.basename(path)
    if not basename.startswith(TOOL_PREFIX):
        return None
    name = basename[len(TOOL_PREFIX) :]
    if not name or _PID_SUFFIX_RE.search(name):
        return None
    return name
