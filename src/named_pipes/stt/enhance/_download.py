"""© 2025–2026, Stefan Webb. Some Rights Reserved.

Except where otherwise noted, this work is licensed under a
Creative Commons Attribution-ShareAlike 4.0 International License
https://creativecommons.org/licenses/by-sa/4.0/deed.en

Tiny download/cache helpers shared by the enhancement backends.

Weights are fetched only from the official release pages named by each
backend and cached under ``$NAMED_PIPES_MODELS`` (default
``~/.cache/named_pipes/models``). Downloads are written to a temporary file and
renamed, so an interrupted download never leaves a truncated model behind.
"""

from __future__ import annotations

import os
import tarfile
import tempfile
import urllib.request
from pathlib import Path


def cache_root() -> Path:
    root = os.environ.get("NAMED_PIPES_MODELS")
    return (
        Path(root).expanduser()
        if root
        else Path.home() / ".cache" / "named_pipes" / "models"
    )


def download(url: str, dest: Path) -> Path:
    """Download ``url`` to ``dest`` unless it already exists."""
    dest = Path(dest)
    if dest.is_file() and dest.stat().st_size > 0:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=dest.parent, prefix=dest.name, suffix=".part")
    os.close(fd)
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "named-pipes"})
        with urllib.request.urlopen(req, timeout=60) as r, open(tmp, "wb") as f:
            while True:
                buf = r.read(1 << 20)
                if not buf:
                    break
                f.write(buf)
        os.replace(tmp, dest)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)
    return dest


def extract_tar(archive: Path, dest_dir: Path) -> None:
    """Extract a tarball with the ``data`` filter (no absolute paths/links out)."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive) as tf:
        try:
            tf.extractall(dest_dir, filter="data")
        except TypeError:  # Python < 3.12 without extraction filters
            for m in tf.getmembers():
                p = (dest_dir / m.name).resolve()
                if (
                    not str(p).startswith(str(dest_dir.resolve()))
                    or m.issym()
                    or m.islnk()
                ):
                    raise ValueError(f"unsafe path in archive: {m.name}") from None
            tf.extractall(dest_dir)
