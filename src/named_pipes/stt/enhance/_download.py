"""© 2025–2026, Stefan Webb. Some Rights Reserved.

Except where otherwise noted, this work is licensed under a
Creative Commons Attribution-ShareAlike 4.0 International License
https://creativecommons.org/licenses/by-sa/4.0/deed.en

Tiny download/cache helpers shared by the enhancement backends.

Weights are cached under ``$NAMED_PIPES_MODELS`` (default
``~/.cache/named_pipes/models``). Downloads are written to a temporary file and
renamed, so an interrupted download never leaves a truncated model behind.

A file the model registry lists (``models.toml``, an entry's ``downloads``)
comes from the address written there and is checked against its SHA-256:
:func:`fetch`. :func:`download` fetches anything else, unchecked.
"""

from __future__ import annotations

import hashlib
import os
import tarfile
import tempfile
import urllib.request
from pathlib import Path

from named_pipes import models
from named_pipes.errors import ChecksumError
from named_pipes.paths import downloads_dir


def cache_root() -> Path:
    return Path(downloads_dir())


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


def sha256(path: Path) -> str:
    """The SHA-256 of the file at *path*, in hex."""
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fetch(item: models.Download, dest: Path | None = None) -> Path:
    """The file the registry's *item* names, downloaded if missing and checked.

    Saved at the item's own path in the download folder, or at *dest*. The
    file is checked against the item's SHA-256 every time, so what is loaded
    is the file the registry pins: a copy on disk that is something else is
    downloaded again, and a download that is something else is deleted and
    reported with ``ChecksumError``.
    """
    dest = Path(dest) if dest is not None else cache_root() / item.path
    if dest.is_file() and sha256(dest) == item.sha256:
        return dest
    dest.unlink(missing_ok=True)  # a stale or damaged copy: fetch it afresh
    download(item.url, dest)
    found = sha256(dest)
    if found != item.sha256:
        dest.unlink()
        raise ChecksumError(
            f"{item.url} is not the file the model registry pins: its SHA-256 "
            f"is {found}, not {item.sha256}. The file at that address has "
            "changed; it was not kept."
        )
    return dest


def extract_tar(archive: Path, dest_dir: Path) -> None:
    """Extract a tarball with the ``data`` filter (no absolute paths/links out)."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive) as tf:
        tf.extractall(dest_dir, filter="data")
