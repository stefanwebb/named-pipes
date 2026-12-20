"""
© 2025–2026, Stefan Webb. Some Rights Reserved.

Except where otherwise noted, this work is licensed under a
Creative Commons Attribution-ShareAlike 4.0 International License
https://creativecommons.org/licenses/by-sa/4.0/deed.en

Exceptions raised by the transport and the tool protocol.

Library code raises these; only the command-line entry points turn them into
an exit status.
"""


class NamedPipesError(Exception):
    """Base class of every error this package raises on purpose."""


class ServerNotFoundError(NamedPipesError, ConnectionError):
    """The server's pipe does not exist: the server is not running."""

    def __init__(self, pipe_path: str):
        super().__init__(f"server pipe '{pipe_path}' not found. Is the server running?")
        self.pipe_path = pipe_path


class ServerAlreadyRunningError(NamedPipesError, RuntimeError):
    """Another server process already serves this tool name."""

    def __init__(self, name: str):
        super().__init__(f"a server named '{name}' is already running")
        self.name = name


class ServerNotRespondingError(NamedPipesError, TimeoutError):
    """The server's pipe stayed full: the server is not reading it."""


class InvalidToolNameError(NamedPipesError, ValueError):
    """A tool name that cannot be used in a pipe path."""


class NotAPipeError(NamedPipesError, OSError):
    """A path that should be one of our named pipes is something else."""


class FrameTooLargeError(NamedPipesError, ValueError):
    """A binary frame's length prefix is larger than the transport accepts."""


class UnlistedModelError(NamedPipesError, ValueError):
    """A model or component that the model registry does not list."""


class RegistryError(NamedPipesError, ValueError):
    """The model registry file is malformed."""


class ChecksumError(NamedPipesError, RuntimeError):
    """A downloaded file is not the one the model registry pins."""
