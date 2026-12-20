"""© 2025–2026, Stefan Webb. Some Rights Reserved.

Except where otherwise noted, this work is licensed under a
Creative Commons Attribution-ShareAlike 4.0 International License
https://creativecommons.org/licenses/by-sa/4.0/deed.en

Catalogue of pipeline components.

Each entry maps a short name (used in ``STTConfig`` and on the wire) to a lazily
imported class plus metadata. Nothing heavy is imported until :func:`build` is
called, so listing components is free.

The components are the ``[stt.<kind>.<name>]`` entries of the model registry
(``named_pipes/models.toml``): add one there, with its ``target`` class.

Every component class accepts ``model: str | None = None`` and arbitrary
``**options`` in its constructor; ``model=None`` selects ``default_model``.
"""

from __future__ import annotations

import importlib
from dataclasses import asdict, dataclass, field
from typing import Literal, get_args

from named_pipes import models
from named_pipes.errors import RegistryError, UnlistedModelError

Kind = Literal["asr", "vad", "turn", "denoiser", "isolator", "aec", "aligner"]
KINDS: tuple[str, ...] = get_args(Kind)
#: The server whose slots of the model registry are the component kinds.
SERVER = "stt"


@dataclass(frozen=True)
class ComponentSpec:
    kind: Kind
    target: str  # "module.path:ClassName"
    default_model: str | None = None
    license: str = ""
    languages: str = ""
    runtime: str = ""  # e.g. "MLX (Metal GPU)", "ONNX Runtime (CPU)"
    description: str = ""
    #: Licence or deployment restrictions worth surfacing to the user.
    caution: str = ""
    #: Extra pip packages needed beyond the project's ``stt`` extra.
    requires: tuple[str, ...] = field(default_factory=tuple)
    #: Fixed constructor options (e.g. model variant) applied before user options.
    preset: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["requires"] = list(self.requires)
        return d


COMPONENTS: dict[str, ComponentSpec] = {}


def _add(name: str, spec: ComponentSpec) -> None:
    COMPONENTS[f"{spec.kind}:{name}"] = spec


def _from_entry(entry: models.Entry) -> ComponentSpec:
    """The component an ``[stt.<kind>.<name>]`` entry of the model registry describes."""
    if entry.target is None:
        raise RegistryError(
            f"[{entry.key}] needs a target: the class that implements it"
        )
    return ComponentSpec(
        kind=entry.slot,  # type: ignore[arg-type]
        target=entry.target,
        default_model=entry.model,
        license=entry.license or "n/a",
        languages=entry.languages,
        runtime=entry.runtime,
        description=entry.description,
        caution=entry.caution,
        requires=entry.requires,
        preset=dict(entry.preset),
    )


# Every component is an entry of the model registry (``models.toml``), which
# also pins its weights and says whether it has been vetted.
for _entry in models.entries(SERVER):
    if _entry.slot not in KINDS:
        raise RegistryError(f"[{_entry.key}]: {_entry.slot!r} is not a component kind")
    _add(_entry.alias, _from_entry(_entry))


def spec(kind: Kind, name: str) -> ComponentSpec:
    try:
        return COMPONENTS[f"{kind}:{name}"]
    except KeyError:
        known = ", ".join(names(kind))
        raise ValueError(f"unknown {kind} component {name!r}; known: {known}") from None


def names(kind: Kind) -> list[str]:
    prefix = f"{kind}:"
    return [k[len(prefix) :] for k in COMPONENTS if k.startswith(prefix)]


def catalogue() -> dict[str, dict[str, dict]]:
    """``{kind: {name: spec_dict}}`` for every registered component.

    A component of the model registry also has its ``status`` there
    (``builtin``, ``vetted``, ``experimental`` or ``deprecated``).
    """
    out: dict[str, dict[str, dict]] = {}
    for key, s in COMPONENTS.items():
        kind, name = key.split(":", 1)
        row = s.to_dict()
        listed = entry(kind, name)  # type: ignore[arg-type]
        if listed is not None:
            row["status"] = listed.status
        out.setdefault(kind, {})[name] = row
    return out


def entry(kind: Kind, name: str, model: str | None = None) -> models.Entry | None:
    """The model registry's entry for component *name* loading *model*.

    *model* ``None`` is the component's own. Another model is listed when an
    entry of the same kind and class loads it (``qwen3-8bit`` for ``qwen3``).
    ``None`` when the registry lists no such thing.
    """
    own = models.registry().get(f"{SERVER}.{kind}.{name}")
    if own is None or model is None or model == own.model:
        return own
    for other in models.entries(SERVER, kind):
        if other.target == own.target and other.model == model:
            return other
    return None


def check_model(
    kind: Kind, name: str, model: str | None, allow_unvetted: bool = False
) -> None:
    """Raise ``UnlistedModelError`` if *model* is not one the registry lists for *name*.

    A component registered in code (not from the registry) may load anything:
    whoever registered it chose it.
    """
    if model is None or models.registry().get(f"{SERVER}.{kind}.{name}") is None:
        return
    if entry(kind, name, model) is not None:
        return
    if allow_unvetted or models.allow_unvetted_everywhere():
        return
    own = spec(kind, name).default_model
    raise UnlistedModelError(
        f"{model!r} is not a model the model registry lists for the {name} "
        f"{kind} (its own is {own!r}). To load it anyway, set allow_unvetted "
        "in the server's config (cpipe --serve stt --allow-unvetted)."
    )


def build(kind: Kind, name: str, model: str | None = None, **options):
    """Import and construct a component (does not call ``load()``)."""
    s = spec(kind, name)
    module_name, cls_name = s.target.split(":")
    cls = getattr(importlib.import_module(module_name), cls_name)
    kwargs = {**s.preset, **options}
    obj = cls(model=model or s.default_model, **kwargs)
    obj.name = name
    return obj
