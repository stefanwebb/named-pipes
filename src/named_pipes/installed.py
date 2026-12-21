"""
© 2025–2026, Stefan Webb. Some Rights Reserved.

Except where otherwise noted, this work is licensed under a
Creative Commons Attribution-ShareAlike 4.0 International License
https://creativecommons.org/licenses/by-sa/4.0/deed.en

Which models of the model registry are on this machine.

A model's weights are in one of three places, by the entry's ``source``:

``hub``
    The Hugging Face cache, shared by every program and Python environment
    of the user: ``$HF_HUB_CACHE``, else ``$HF_HOME/hub``, else
    ``~/.cache/huggingface/hub``. A repository is kept there once per
    commit, so the question is whether the commit the registry pins is.
``url``
    This package's own download folder, ``$NAMED_PIPES_MODELS``, else
    ``~/.cache/named_pipes/models``, at the paths the entry's ``downloads``
    name. A component whose library downloads for itself (Moonshine) cannot
    be looked up: its state is ``unknown``.
``package``
    Inside a pip package, so in the Python environment that is running:
    another environment may not have it.

Nothing here downloads, imports a model library or loads anything: it only
looks at folders and at the installed packages' metadata.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from importlib import metadata
from pathlib import Path
from typing import Literal

from named_pipes import models
from named_pipes.paths import downloads_dir

#: ``yes``: on disk, and for a hub model at the pinned revision.
#: ``other revision``: the repository is cached, but not the commit the
#: registry pins, so the server would download before it could load.
#: ``no``: not on disk. ``unknown``: kept somewhere this module cannot look.
#: ``none``: nothing to install (no weights, or another process serves it).
State = Literal["yes", "other revision", "no", "unknown", "none"]


@dataclass(frozen=True)
class Installed:
    """Whether an entry's weights are on this machine, and where."""

    state: State
    #: ``hub``, ``downloads`` or ``package``; empty when there is nothing to find.
    where: str = ""
    #: The folders and files found, for a model that is on disk.
    paths: tuple[str, ...] = ()
    #: Bytes on disk; ``None`` where that is not known (a package).
    size: int | None = None
    #: What was found instead, or the packages and their versions.
    detail: str = ""

    @property
    def on_disk(self) -> bool:
        """Something of it is here: the pinned weights, or another revision."""
        return self.state in ("yes", "other revision")


def hub_cache() -> Path:
    """The Hugging Face cache folder, as ``huggingface_hub`` finds it.

    Worked out from the environment, not asked of ``huggingface_hub``, which
    is not always installed and reads the variables only once, when imported.
    """
    for name in ("HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE"):
        if os.environ.get(name):
            return Path(os.environ[name]).expanduser()
    home = os.environ.get("HF_HOME")
    if home:
        return Path(home).expanduser() / "hub"
    cache = os.environ.get("XDG_CACHE_HOME") or "~/.cache"
    return Path(cache).expanduser() / "huggingface" / "hub"


def _files(root: Path) -> dict[str, int]:
    """Every file under *root* (or *root* itself), by real path, with its size.

    By real path because a Hugging Face snapshot is links into a store of
    blobs: two snapshots that share a file hold it once.
    """
    found: dict[str, int] = {}
    walk = [root] if root.is_file() else (p for p in root.rglob("*") if p.is_file())
    for path in walk:
        try:
            real = os.path.realpath(path)
            found[real] = os.path.getsize(real)
        except OSError:
            continue  # a link to a blob that was pruned
    return found


def _from_hub(entry: models.Entry) -> Installed:
    cache = hub_cache()
    present: list[Path] = []
    others: list[str] = []
    for repo, sha in entry.pinned.items():
        snapshots = cache / ("models--" + repo.replace("/", "--")) / "snapshots"
        pinned = snapshots / sha
        if entry.subfolder and repo == entry.model:
            pinned = pinned / entry.subfolder  # one build of several
        if pinned.is_dir() and any(pinned.iterdir()):
            present.append(pinned)
        elif snapshots.is_dir():
            # Other commits of it; the pinned one may be here without this build.
            others += [
                f"{repo} at {p.name[:10]}" for p in snapshots.iterdir() if p.name != sha
            ]
    # The model's own repository decides; an entry that only lists
    # repositories it may use (one per variant) needs any one of them.
    if entry.revision and entry.model:
        own = cache / ("models--" + entry.model.replace("/", "--")) / "snapshots"
        own = own / entry.revision
        have = (own / entry.subfolder if entry.subfolder else own) in present
    else:
        have = bool(present)
    if have:
        files: dict[str, int] = {}
        for snapshot in present:
            files.update(_files(snapshot))
        return Installed(
            "yes", "hub", tuple(str(p) for p in present), sum(files.values())
        )
    if others:
        return Installed("other revision", "hub", detail="cached: " + ", ".join(others))
    return Installed("no", "hub")


def _from_downloads(entry: models.Entry) -> Installed:
    # What this machine needs of it: the unpacked folder of an archive, else
    # the file. Whether a file is the pinned one is checked when it is loaded.
    wanted = [d.kept for d in entry.downloads if d.applies()]
    if not wanted:
        return Installed(
            "unknown", detail="the component's library downloads its weights itself"
        )
    root = Path(downloads_dir())
    paths = [root / name for name in wanted]
    if not all(p.exists() for p in paths):
        return Installed("no", "downloads")
    files: dict[str, int] = {}
    for path in paths:
        files.update(_files(path))
    return Installed(
        "yes", "downloads", tuple(str(p) for p in paths), sum(files.values())
    )


def _from_packages(entry: models.Entry) -> Installed:
    if not entry.requires:
        return Installed("unknown", detail="the entry names no package")
    versions, missing = [], []
    for name in entry.requires:
        try:
            versions.append(f"{name} {metadata.version(name)}")
        except metadata.PackageNotFoundError:
            missing.append(name)
    if missing:
        return Installed("no", "package", detail="not installed: " + ", ".join(missing))
    return Installed("yes", "package", detail=", ".join(versions))


def installed(entry: models.Entry) -> Installed:
    """Whether *entry*'s weights are on this machine."""
    if entry.source == "hub":
        return _from_hub(entry)
    if entry.source == "url":
        return _from_downloads(entry)
    if entry.source == "package":
        return _from_packages(entry)
    return Installed("none")


def total_size(found: list[Installed]) -> int:
    """Bytes on disk for all of *found* together, a shared file counted once."""
    files: dict[str, int] = {}
    for item in found:
        for path in item.paths:
            files.update(_files(Path(path)))
    return sum(files.values())


def human_size(size: int | None) -> str:
    """*size* bytes as ``330 MB`` or ``1.2 GB``; ``-`` for unknown."""
    if size is None:
        return "-"
    value = float(size)
    for unit in ("B", "KB", "MB"):
        if value < 1024:
            return f"{value:.0f} {unit}"
        value /= 1024
    return f"{value:.1f} GB"
