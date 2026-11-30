"""© 2025–2026, Stefan Webb. Some Rights Reserved.

Except where otherwise noted, this work is licensed under a
Creative Commons Attribution-ShareAlike 4.0 International License
https://creativecommons.org/licenses/by-sa/4.0/deed.en
"""

"""Real-time text-to-speech over a named pipe.

Exports are lazy so that lightweight submodules (``catalog``, ``chunker``,
``normalize``) import without pulling in the server or any model stack.
"""

__all__ = ["TTSConfig", "TTSServer"]


def __getattr__(name):
    if name in ("TTSConfig", "TTSServer"):
        from named_pipes.tts.server import TTSConfig, TTSServer

        return {"TTSConfig": TTSConfig, "TTSServer": TTSServer}[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
