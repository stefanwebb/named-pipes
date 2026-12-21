"""
© 2025–2026, Stefan Webb. Some Rights Reserved.

Except where otherwise noted, this work is licensed under a
Creative Commons Attribution-ShareAlike 4.0 International License
https://creativecommons.org/licenses/by-sa/4.0/deed.en

The model registry: every model and component a bundled server may load.

``models.toml``, beside this module, is the one list. An entry is
``[server.slot.alias]``: the server that loads it (``tts``, ``stt-batch``),
the slot it fills (``model``, or a pipeline stage such as ``asr``) and the
name it is chosen by. It says what the weights are, which revision of them is
pinned, under what licence, and whether they have been vetted.

A server refuses a model the registry does not list, unless its config sets
``allow_unvetted`` (``cpipe --serve ... --allow-unvetted``, or
``NAMED_PIPES_ALLOW_UNVETTED=1``). The chat server only warns.

An entry's status is worked out, never written by hand:

``builtin``
    No weights (a stub, a test tone, plain signal processing).
``vetted``
    It carries a ``vetted`` block whose revision is the pinned one: the
    vetting suite ran on exactly these weights (``vetting/`` in the
    repository). Changing the pin makes the entry experimental again.
``experimental``
    Listed, loads with a warning, not vetted.
``deprecated``
    Loads with a warning that names what to use instead.

``NAMED_PIPES_REGISTRY`` names another registry file to use in place of the
bundled one, to restrict a deployment further or to list a model of your own.

This module needs only the standard library and Pydantic.
"""

from __future__ import annotations

import json
import logging
import os
import platform
import tomllib
from collections.abc import Iterable
from functools import lru_cache
from importlib import resources
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from named_pipes.errors import RegistryError, UnlistedModelError

log = logging.getLogger(__name__)

#: Where an entry's weights come from.
#:
#: ``hub``: Hugging Face repositories, each pinned to a commit. ``package``:
#: inside a pip package (pinned by its version). ``url``: a file the component
#: downloads from a fixed address. ``external``: another process serves the
#: model. ``none``: there are no weights.
Source = Literal["hub", "package", "url", "external", "none"]
Status = Literal["builtin", "vetted", "experimental", "deprecated"]

#: Environment variable: another registry file to use in place of the bundled one.
REGISTRY_ENV = "NAMED_PIPES_REGISTRY"
#: Environment variable: any true value lets every server load unlisted models.
ALLOW_UNVETTED_ENV = "NAMED_PIPES_ALLOW_UNVETTED"

#: The version of the file's layout this module reads.
SCHEMA = 1


class Vetted(BaseModel):
    """Evidence of one vetting run: what was tested, when and on what.

    Measurements (``rtf``, ``wer``, ``peak_gb``, ...) are kept as extra fields.
    """

    model_config = ConfigDict(frozen=True, extra="allow")

    #: The revision and repositories that were tested; an entry is vetted
    #: only while they are still the ones it pins.
    revision: str | None = None
    repos: dict[str, str] = Field(default_factory=dict)
    date: str
    #: The named-pipes version that ran the suite.
    version: str
    machine: str


class Download(BaseModel):
    """One file a ``url`` entry downloads: where from, where to, and its checksum."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    url: str
    #: The file's SHA-256: what is downloaded is checked against it, so the
    #: entry is these exact bytes whatever the address serves later.
    sha256: str
    #: Where it is saved, as a path inside the download folder
    #: (``named_pipes.paths.downloads_dir``).
    path: str
    #: An archive: the folder it is unpacked to, inside the download folder.
    #: The archive is deleted once unpacked, so this is what stays on disk.
    unpacked: str | None = None
    #: Only for this system and machine, as ``Darwin-arm64``; ``None`` for any.
    platform: str | None = None

    def applies(self) -> bool:
        """Whether this machine is one the file is for."""
        here = f"{platform.system()}-{platform.machine()}"
        return self.platform is None or self.platform == here

    @property
    def kept(self) -> str:
        """What stays on disk: the unpacked folder of an archive, else the file."""
        return self.unpacked or self.path


class Entry(BaseModel):
    """One model or component a server may load."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    server: str
    slot: str
    alias: str

    #: What the backend or component is given: a Hugging Face id, or a name
    #: of its own (``medium``, ``gtcrn_simple.onnx``). ``None`` for no weights.
    model: str | None = None
    #: The backends that can load it; empty where the server has only one.
    backends: tuple[str, ...] = ()
    source: Source
    #: The pinned commit of ``model``, when ``model`` is a Hugging Face id.
    revision: str | None = None
    #: Other Hugging Face repositories it downloads, each with its pinned commit.
    repos: dict[str, str] = Field(default_factory=dict)
    #: The folder of ``model``'s repository that holds this entry's weights,
    #: for a repository that holds several builds (``4bit``). Only that
    #: folder is downloaded; another build would be an entry of its own.
    subfolder: str | None = None

    license: str = ""
    #: Commercial use of the weights: ``yes``, ``no``, ``restricted`` or ``depends``.
    commercial: str = ""
    #: The repository asks you to accept its terms before it can be downloaded.
    gated: bool = False
    #: ``platform.system()`` values it runs on; empty for any.
    platforms: tuple[str, ...] = ()
    #: Extra pip packages it needs beyond the server's own extra.
    requires: tuple[str, ...] = ()
    languages: str = ""
    runtime: str = ""
    description: str = ""
    #: Licence or deployment restrictions worth showing to the user.
    caution: str = ""
    #: The one chosen when a config names none: ``True``, or the backends
    #: that holds for where it is the default of some only.
    default: bool | tuple[str, ...] = False
    #: Why not to use it, and what to use instead. Makes the entry deprecated.
    deprecated: str | None = None
    vetted: Vetted | None = None

    #: A ``url`` source: the files it downloads, each with its address and
    #: SHA-256. Empty for a component whose library downloads for itself.
    downloads: tuple[Download, ...] = ()

    #: STT components: the class that implements it, ``module.path:ClassName``.
    target: str | None = None
    #: STT components: fixed constructor options, applied before the user's.
    preset: dict = Field(default_factory=dict)

    @property
    def key(self) -> str:
        """``server.slot.alias``, as in the file."""
        return f"{self.server}.{self.slot}.{self.alias}"

    @property
    def pinned(self) -> dict[str, str]:
        """Every Hugging Face repository this entry pins, with its commit."""
        pins = dict(self.repos)
        if self.revision and self.model:
            pins[self.model] = self.revision
        return pins

    @property
    def status(self) -> Status:
        if self.deprecated:
            return "deprecated"
        if self.source == "none":
            return "builtin"
        tested = self.vetted
        if (
            tested is not None
            and tested.revision == self.revision
            and tested.repos == self.repos
        ):
            return "vetted"
        return "experimental"

    def is_default(self, backend: str | None = None) -> bool:
        """Whether a config that names no model gets this one, with *backend*."""
        if isinstance(self.default, bool):
            return self.default and self.loads_with(backend)
        return backend is None or backend in self.default

    def loads_with(self, backend: str | None) -> bool:
        """Whether *backend* can load it (any backend if it lists none)."""
        return backend is None or not self.backends or backend in self.backends

    def names(self, name: str, backend: str | None = None) -> bool:
        """Whether *name* refers to this entry: its alias, or the model it loads."""
        if not self.loads_with(backend):
            return False
        if name == self.alias:
            return True
        return self.model is not None and name.lower() == self.model.lower()

    def notice(self) -> str | None:
        """What to tell the user before loading it, if anything."""
        if self.status == "deprecated":
            return f"{self.key} is deprecated: {self.deprecated}"
        if self.status == "experimental":
            return (
                f"{self.key} is experimental: it is in the model registry but "
                "has not been vetted"
            )
        return None

    def to_dict(self) -> dict:
        """The entry for ``list_models`` and ``cpipe --models``: no empty fields."""
        data = self.model_dump(exclude_defaults=True, exclude={"target", "preset"})
        data["status"] = self.status
        data["source"] = self.source
        return data


# ---------------------------------------------------------------------------
# Reading the file
# ---------------------------------------------------------------------------


def registry_path() -> str:
    """The registry file in use: ``$NAMED_PIPES_REGISTRY``, else the bundled one."""
    override = os.environ.get(REGISTRY_ENV)
    if override:
        return os.path.expanduser(override)
    return str(resources.files("named_pipes").joinpath("models.toml"))


def parse(text: str, where: str = "models.toml") -> dict[str, Entry]:
    """The entries of a registry file's *text*, by ``server.slot.alias``."""
    try:
        data = tomllib.loads(text)
    except tomllib.TOMLDecodeError as exc:
        raise RegistryError(f"{where}: {exc}") from None
    schema = data.pop("schema", None)
    if schema != SCHEMA:
        raise RegistryError(f"{where}: schema must be {SCHEMA}, not {schema!r}")

    found: dict[str, Entry] = {}
    for server, slots in data.items():
        if not isinstance(slots, dict):
            raise RegistryError(f"{where}: [{server}] must be a table of slots")
        for slot, aliases in slots.items():
            if not isinstance(aliases, dict):
                raise RegistryError(f"{where}: [{server}.{slot}] must be a table")
            for alias, fields in aliases.items():
                key = f"{server}.{slot}.{alias}"
                if not isinstance(fields, dict):
                    raise RegistryError(f"{where}: [{key}] must be a table")
                found[key] = _entry(server, slot, alias, fields, where)
    _check(found.values(), where)
    return found


def _entry(server: str, slot: str, alias: str, fields: dict, where: str) -> Entry:
    fields = dict(fields)
    if "backend" in fields:  # the short form of a one-backend list
        if "backends" in fields:
            raise RegistryError(
                f"{where}: [{server}.{slot}.{alias}] has both backend and backends"
            )
        fields["backends"] = [fields.pop("backend")]
    for name in ("status", "server", "slot", "alias"):
        if name in fields:
            raise RegistryError(
                f"{where}: [{server}.{slot}.{alias}] sets {name!r}, which is "
                "worked out, not written"
            )
    try:
        return Entry(server=server, slot=slot, alias=alias, **fields)
    except ValidationError as exc:
        problems = "; ".join(
            f"{'.'.join(str(p) for p in e['loc'])}: {e['msg']}" for e in exc.errors()
        )
        raise RegistryError(f"{where}: [{server}.{slot}.{alias}] {problems}") from None


def _check(entries: Iterable[Entry], where: str) -> None:
    """What must hold across entries, and for an entry's fields together."""
    pins: dict[str, tuple[str, str]] = {}
    defaults: dict[tuple, str] = {}
    saved: dict[str, tuple[Download, str]] = {}
    for e in entries:
        if e.source == "hub":
            if not e.pinned:
                raise RegistryError(
                    f"{where}: [{e.key}] comes from the hub and pins no revision"
                )
        elif e.revision or e.repos:
            raise RegistryError(
                f"{where}: [{e.key}] pins a revision but its source is {e.source!r}"
            )
        if e.subfolder is not None and (
            e.source != "hub"
            or not e.revision
            or os.path.isabs(e.subfolder)
            or ".." in e.subfolder.split("/")
        ):
            raise RegistryError(
                f"{where}: [{e.key}] names the subfolder {e.subfolder!r}, which "
                "must be a folder inside its pinned hub repository"
            )
        if e.downloads and e.source != "url":
            raise RegistryError(
                f"{where}: [{e.key}] lists downloads, which only a url source has"
            )
        for d in e.downloads:
            if not d.url.startswith("https://"):
                raise RegistryError(
                    f"{where}: [{e.key}] downloads {d.url!r}, which is not https"
                )
            if len(d.sha256) != 64 or not _is_hex(d.sha256):
                raise RegistryError(
                    f"{where}: [{e.key}] gives {d.path} a sha256 that is not "
                    "64 hex digits"
                )
            for inside in (d.path, d.unpacked):
                if inside is not None and (
                    os.path.isabs(inside) or ".." in inside.split("/")
                ):
                    raise RegistryError(
                        f"{where}: [{e.key}] saves to {inside!r}, which is not "
                        "a path inside the download folder"
                    )
            other_file = saved.setdefault(d.path, (d, e.key))
            if other_file[0] != d:
                raise RegistryError(
                    f"{where}: [{other_file[1]}] and [{e.key}] save different "
                    f"files to {d.path}"
                )
        if e.source == "none" and e.vetted is not None:
            raise RegistryError(f"{where}: [{e.key}] has no weights to vet")
        for repo, sha in e.pinned.items():
            if not _is_commit(sha):
                raise RegistryError(
                    f"{where}: [{e.key}] pins {repo} to {sha!r}, which is not a "
                    "full commit id (40 hex digits): a branch or tag can move"
                )
            other = pins.setdefault(repo.lower(), (sha, e.key))
            if other[0] != sha:
                raise RegistryError(
                    f"{where}: {repo} is pinned to two revisions, by [{other[1]}] "
                    f"and [{e.key}]"
                )
        if e.default:
            seats = e.backends if isinstance(e.default, bool) else e.default
            for backend in seats or ("",):
                seat = (e.server, e.slot, backend)
                if seat in defaults:
                    raise RegistryError(
                        f"{where}: [{defaults[seat]}] and [{e.key}] are both the "
                        f"default {e.slot} of {e.server}"
                        + (f" for backend {backend}" if backend else "")
                    )
                defaults[seat] = e.key


def _is_hex(text: str) -> bool:
    return all(c in "0123456789abcdef" for c in text)


def _is_commit(sha: str) -> bool:
    return len(sha) == 40 and _is_hex(sha)


@lru_cache(maxsize=4)
def _load(path: str) -> dict[str, Entry]:
    try:
        with open(path, encoding="utf-8") as f:
            text = f.read()
    except OSError as exc:
        raise RegistryError(f"cannot read the model registry {path}: {exc}") from None
    return parse(text, path)


def registry() -> dict[str, Entry]:
    """Every entry of the registry in use, by ``server.slot.alias``, in file order."""
    return _load(registry_path())


def reload() -> None:
    """Forget the registry that was read, so the next call reads the file again."""
    _load.cache_clear()
    _pins.cache_clear()
    _saved.cache_clear()


# ---------------------------------------------------------------------------
# Looking entries up
# ---------------------------------------------------------------------------


def entries(server: str | None = None, slot: str | None = None) -> list[Entry]:
    """The entries of *server* (all servers if ``None``) and *slot* (all slots)."""
    return [
        e
        for e in registry().values()
        if (server is None or e.server == server) and (slot is None or e.slot == slot)
    ]


def servers() -> list[str]:
    """The servers the registry lists, in file order."""
    return list(dict.fromkeys(e.server for e in registry().values()))


def get(server: str, slot: str, alias: str) -> Entry:
    """The entry ``server.slot.alias``; ``UnlistedModelError`` if there is none."""
    try:
        return registry()[f"{server}.{slot}.{alias}"]
    except KeyError:
        raise UnlistedModelError(_refusal(server, slot, alias, None)) from None


def find(server: str, slot: str, name: str, backend: str | None = None) -> Entry | None:
    """The entry *name* refers to, by alias or by the model it loads, or ``None``.

    With *backend*, only an entry that backend can load.
    """
    for e in entries(server, slot):
        if e.names(name, backend):
            return e
    return None


def default(server: str, slot: str, backend: str | None = None) -> Entry | None:
    """The default entry of *slot*, for *backend* where the server has several."""
    for e in entries(server, slot):
        if e.is_default(backend):
            return e
    return None


def allow_unvetted_everywhere() -> bool:
    """Whether ``NAMED_PIPES_ALLOW_UNVETTED`` lifts the restriction for every server."""
    return os.environ.get(ALLOW_UNVETTED_ENV, "").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


def resolve(
    server: str,
    slot: str,
    name: str | None,
    *,
    backend: str | None = None,
    allow_unvetted: bool = False,
) -> Entry | None:
    """The entry a config's *name* refers to, or ``None`` for an unlisted one it may load.

    *name* is an alias or the model an entry loads; ``None`` means the default
    of *backend*. An unlisted name raises ``UnlistedModelError`` unless
    *allow_unvetted* is set, here or in the environment.
    """
    if name is None:
        entry = default(server, slot, backend)
        if entry is not None:
            return entry
        name = "(default)"
    else:
        entry = find(server, slot, name, backend)
        if entry is not None:
            return entry
    if allow_unvetted or allow_unvetted_everywhere():
        return None
    raise UnlistedModelError(_refusal(server, slot, name, backend))


def _refusal(server: str, slot: str, name: str, backend: str | None) -> str:
    known = [e.alias for e in entries(server, slot) if e.loads_with(backend)]
    what = "model" if slot == "model" else slot
    where = f"the {server} server" + (f" with backend {backend}" if backend else "")
    listed = ", ".join(known) if known else "none"
    return (
        f"{name!r} is not a {what} the model registry lists for {where} "
        f"(listed: {listed}). To load it anyway, set allow_unvetted in the "
        f"server's config (cpipe --serve {server} --allow-unvetted)."
    )


# ---------------------------------------------------------------------------
# Pinned revisions
# ---------------------------------------------------------------------------


@lru_cache(maxsize=4)
def _pins(path: str) -> dict[str, str]:
    pins: dict[str, str] = {}
    for e in _load(path).values():
        for repo, sha in e.pinned.items():
            pins[repo.lower()] = sha
    return pins


def revision_of(repo: Any) -> str | None:
    """The commit the registry pins the Hugging Face repository *repo* to.

    ``None`` for a repository it does not list, and for anything that is not
    a repository id (a local path, ``None``): those load as they always did.
    Code that downloads weights passes this as the ``revision``, so a listed
    model is always the same weights.
    """
    if not isinstance(repo, str):
        return None
    return _pins(registry_path()).get(repo.lower())


@lru_cache(maxsize=4)
def _saved(path: str) -> dict[str, Download]:
    return {d.path: d for e in _load(path).values() for d in e.downloads}


def download(path: str) -> Download | None:
    """The download the registry lists for *path*, a path inside the download folder.

    ``None`` when it lists none, or lists one for another system or machine.
    A component asks this for the file it is about to fetch
    (``models.download("ulunas/ulunas_stream_simple.onnx")``) and hands the
    answer to ``named_pipes.stt.enhance._download.fetch``, which checks the
    file against its SHA-256.
    """
    listed = _saved(registry_path()).get(path)
    return listed if listed is not None and listed.applies() else None


def downloads_in(folder: str) -> list[Download]:
    """Every download for this machine that is saved under *folder* (``"hush"``)."""
    prefix = folder.rstrip("/") + "/"
    return [
        d
        for d in _saved(registry_path()).values()
        if d.path.startswith(prefix) and d.applies()
    ]


def pin(repo: Any) -> dict[str, str]:
    """``{"revision": commit}`` for a repository the registry pins, else ``{}``.

    Keyword arguments for whatever downloads *repo*
    (``hf_hub_download(repo, name, **models.pin(repo))``): a listed model
    is fetched at its pinned commit, and anything else as before.
    """
    revision = revision_of(repo)
    return {"revision": revision} if revision is not None else {}


def pinned_files(repo: Any, filenames: Iterable[str]) -> str | None:
    """A folder holding *filenames* of *repo* at its pinned commit.

    For a loader that takes a repository id or a folder, but no revision:
    hand it this folder. ``None`` when the registry does not pin *repo* (the
    loader then gets the id, as before). Downloads what is not cached.
    """
    revision = revision_of(repo)
    if revision is None:
        return None
    from huggingface_hub import hf_hub_download

    folder = None
    for name in filenames:
        folder = os.path.dirname(hf_hub_download(repo, name, revision=revision))
    return folder


# ---------------------------------------------------------------------------
# Recording a vetting run
# ---------------------------------------------------------------------------


def _toml_key(part: str) -> str:
    bare = part and all(c.isalnum() or c in "_-" for c in part) and part.isascii()
    return part if bare else json.dumps(part)


def _toml_value(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return repr(value)
    if isinstance(value, str):
        return json.dumps(value, ensure_ascii=False)
    if isinstance(value, dict):
        inner = ", ".join(
            f"{_toml_key(k)} = {_toml_value(v)}" for k, v in value.items()
        )
        return "{ " + inner + " }"
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(_toml_value(v) for v in value) + "]"
    raise TypeError(f"cannot write {type(value).__name__} to the registry")


def record_vetted(path: str, key: str, evidence: dict) -> None:
    """Write *evidence* as the ``vetted`` block of entry *key* in the file at *path*.

    *key* is ``server.slot.alias``. The block replaces the entry's earlier
    one; every other line of the file, comments included, is kept. The
    result is read back before it replaces the file, so a block that would
    not parse, or would not make a valid registry, is never written.

    The vetting suite calls this after a run that passed (``vetting/``).
    """
    with open(path, encoding="utf-8") as f:
        text = f.read()
    entry = parse(text, path).get(key)
    if entry is None:
        raise UnlistedModelError(f"{path} has no entry [{key}]")
    header = "[" + ".".join(
        _toml_key(p) for p in (entry.server, entry.slot, entry.alias)
    )
    own = header[1:] + "."
    lines = text.split("\n")

    def is_header(line: str) -> bool:
        return line.startswith("[")

    start = next(
        (i for i, line in enumerate(lines) if line.strip() == header + "]"), None
    )
    if start is None:
        raise RegistryError(f"{path}: cannot find the line {header}] to write under")

    # Drop the block that is there, with the blank line before it.
    old = next(
        (i for i, line in enumerate(lines) if line.strip() == header + ".vetted]"),
        None,
    )
    if old is not None:
        end = next(
            (i for i in range(old + 1, len(lines)) if is_header(lines[i])), len(lines)
        )
        while end > old + 1 and (
            not lines[end - 1].strip() or lines[end - 1].startswith("#")
        ):
            end -= 1  # the comments and blank lines after it introduce what follows
        del lines[old:end]
        if old > 0 and not lines[old - 1].strip():
            del lines[old - 1]

    # The entry ends where the next table that is not one of its own begins.
    end = next(
        (
            i
            for i in range(start + 1, len(lines))
            # [entry.repos] and [[entry.downloads]] are the entry's own.
            if is_header(lines[i]) and not lines[i].lstrip("[").startswith(own)
        ),
        len(lines),
    )
    while end > start + 1 and (
        not lines[end - 1].strip() or lines[end - 1].startswith("#")
    ):
        end -= 1  # before the comments that introduce what follows

    block = ["", header + ".vetted]"]
    block += [f"{_toml_key(k)} = {_toml_value(v)}" for k, v in evidence.items()]
    lines[end:end] = block
    if end + len(block) < len(lines) and lines[end + len(block)].strip():
        lines.insert(end + len(block), "")
    written = "\n".join(lines)

    after = parse(written, path).get(key)
    if after is None or after.vetted is None:
        raise RegistryError(f"{path}: the vetted block of [{key}] did not take")
    tmp = f"{path}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(written)
    os.replace(tmp, path)
    reload()
