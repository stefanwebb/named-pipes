"""
© 2025–2026, Stefan Webb. Some Rights Reserved.

Except where otherwise noted, this work is licensed under a
Creative Commons Attribution-ShareAlike 4.0 International License
https://creativecommons.org/licenses/by-sa/4.0/deed.en

The model catalogue of the docs site: the model registry as pages, one per
modality.

    python -m named_pipes.catalog docs/catalog

writes the pages. They are generated, never edited: ``models.toml`` is the
source, and a test fails when the pages in the repository are not what this
module writes from it (``tests/test_model_registry.py``). The vetting suite
rewrites them when it records a run, since a model's status is on the page.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

from named_pipes import models

#: Entries that stand in for a model in tests: not part of a catalogue.
TEST_DOUBLES = {"stub", "sine"}


@dataclass(frozen=True)
class Section:
    """One table of a page: the entries of one slot of one server."""

    title: str
    server: str
    slot: str
    intro: str = ""
    #: Show which backend loads each entry (a server with several).
    backend: bool = False


@dataclass(frozen=True)
class Page:
    """One modality."""

    name: str
    title: str
    description: str
    icon: str
    intro: str
    sections: tuple[Section, ...]


PAGES: tuple[Page, ...] = (
    Page(
        "text",
        "Text",
        "Language models for the chat server.",
        "comments",
        "Language models, served by the [chat server](/servers/chat). It is the "
        "one server that also loads models the registry does not list.",
        (Section("Language models", "chat", "model", backend=True),),
    ),
    Page(
        "speech-synthesis",
        "Speech synthesis",
        "Text-to-speech models for the TTS server.",
        "volume-high",
        "Text-to-speech models, served by the [TTS server](/servers/tts): "
        "`cpipe --serve tts --tts-model NAME`.",
        (Section("Voices", "tts", "model", backend=True),),
    ),
    Page(
        "speech-recognition",
        "Speech recognition",
        "Recognizers for the live STT server and for transcribing files.",
        "microphone",
        "Speech-to-text models. A live recognizer hears a microphone as it is "
        "spoken; a file recognizer transcribes a recording, with the whole of "
        "it to go by. The two are not interchangeable: the "
        "[stt-batch server](/servers/stt-batch) refuses streaming models.",
        (
            Section(
                "Live: streaming recognizers",
                "stt",
                "asr",
                "For the [STT server](/servers/stt): `cpipe --serve stt --asr NAME`.",
            ),
            Section(
                "Files: offline recognizers",
                "stt-batch",
                "model",
                "For the [stt-batch server](/servers/stt-batch): "
                "`cpipe --serve stt-batch --stt-batch-model NAME`.",
                backend=True,
            ),
        ),
    ),
    Page(
        "speech-processing",
        "Speech processing",
        "Voice activity, turn-taking, enhancement, alignment and diarization models.",
        "wave-square",
        "The models around a recognizer: they decide when someone is speaking "
        "and when they have finished, clean the audio, time the words and say "
        "who spoke. Most are stages of the [STT server](/servers/stt)'s "
        "pipeline, described in [pipeline components](/servers/stt-components).",
        (
            Section("Voice activity detection", "stt", "vad", "`--vad NAME`"),
            Section("End-of-turn detection", "stt", "turn", "`--turn NAME`"),
            Section("Denoising", "stt", "denoiser", "`--denoiser NAME`"),
            Section("Target-speaker isolation", "stt", "isolator", "`--isolator NAME`"),
            Section("Echo cancellation", "stt", "aec", "`--aec NAME`"),
            Section(
                "Forced alignment",
                "stt",
                "aligner",
                "Times the words of a known text: the STT server's `--aligner "
                "NAME`, and the stt-batch server's `align` command and word "
                "times.",
            ),
            Section(
                "Speaker diarization",
                "stt-batch",
                "diarizer",
                "Labels who speaks when, for the stt-batch server's `diarize`.",
            ),
        ),
    ),
    Page(
        "music",
        "Music",
        "Audio-to-MIDI transcription models for the amt server.",
        "music",
        "Music transcription models, served by the [amt server](/servers/amt): "
        "audio in, MIDI out.",
        (Section("Audio to MIDI", "amt", "model", backend=True),),
    ),
    Page(
        "motion",
        "Motion",
        "Motion generation models for the Ardy server.",
        "person-running",
        "Character motion models, served by the [Ardy server](/servers/ardy).",
        (Section("Motion diffusion", "ardy", "model"),),
    ),
)

_STATUS_NOTE = (
    "**Status**: `vetted` models passed the vetting suite on exactly the "
    "pinned weights; `experimental` ones are listed and load with a warning; "
    "`builtin` ones have no weights. See the [model registry](/servers/models)."
)


def _text(value: str) -> str:
    """*value* as plain text inside an MDX table cell."""
    for char, safe in (
        ("&", "&amp;"),
        ("<", "&lt;"),
        (">", "&gt;"),
        ("{", "&#123;"),
        ("}", "&#125;"),
        ("|", "\\|"),
    ):
        value = value.replace(char, safe)
    return value.replace("\n", " ")


def _listed(section: Section) -> list[models.Entry]:
    return [
        e
        for e in models.entries(section.server, section.slot)
        if e.alias not in TEST_DOUBLES
    ]


def _weights(entry: models.Entry) -> str:
    """Where the entry's weights are: a link for a hub repository."""
    repos = list(entry.pinned)
    if entry.source == "hub" and repos:
        own = entry.model if entry.revision else None
        repo = own or repos[0]
        link = f"[{_text(repo)}](https://huggingface.co/{repo})"
        if entry.subfolder:
            link += f", `{entry.subfolder}/`"
        if own is None and len(repos) > 1:
            link += f" and {len(repos) - 1} more"
        return link
    if entry.source == "none":
        return "no weights"
    if entry.source == "package":
        return "in " + ", ".join(f"`{r}`" for r in entry.requires[:1] or ("a package",))
    if entry.source == "external":
        return "served by another process"
    return f"`{_text(entry.model)}`" if entry.model else "downloaded"


def _licence(entry: models.Entry) -> str:
    licence = _text(entry.license or "")
    if entry.commercial == "no":
        licence += " (non-commercial)"
    elif entry.commercial == "restricted":
        licence += " (restricted)"
    return licence or "-"


def _notes(entry: models.Entry) -> str:
    notes = [_text(entry.description)]
    if entry.languages:
        notes.append(f"Languages: {_text(entry.languages)}.")
    if entry.gated:
        notes.append("Gated: accept the repository's terms first.")
    if entry.caution:
        notes.append(f"*{_text(entry.caution)}*")
    if entry.deprecated:
        notes.append(f"**Deprecated**: {_text(entry.deprecated)}")
    return " ".join(n for n in notes if n) or "-"


def _table(section: Section) -> list[str]:
    head = ["Name", "Status", "Weights", "Licence", "Notes"]
    if section.backend:
        head.insert(2, "Backend")
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for e in _listed(section):
        name = f"`{e.alias}`" + (" (default)" if e.default else "")
        row = [name, f"`{e.status}`", _weights(e), _licence(e), _notes(e)]
        if section.backend:
            row.insert(2, ", ".join(f"`{b}`" for b in e.backends) or "-")
        lines.append("| " + " | ".join(row) + " |")
    return lines


def _front(title: str, description: str, icon: str) -> list[str]:
    return [
        "---",
        f'title: "{title}"',
        f'description: "{description}"',
        f'icon: "{icon}"',
        "---",
        "",
        (
            "{/* Generated from src/named_pipes/models.toml by "
            "`python -m named_pipes.catalog docs/catalog`. Do not edit. */}"
        ),
        "",
    ]


def _page(page: Page) -> str:
    lines = _front(page.title, page.description, page.icon)
    lines += [page.intro, "", _STATUS_NOTE, ""]
    for section in page.sections:
        if not _listed(section):
            continue
        lines += [f"## {section.title}", ""]
        if section.intro:
            lines += [section.intro, ""]
        lines += [*_table(section), ""]
    return "\n".join(lines).rstrip("\n") + "\n"


def _index() -> str:
    lines = _front(
        "Model catalogue",
        "Every model the bundled servers can load, by modality.",
        "book-open",
    )
    lines += [
        (
            "Every model and pipeline component in the [model registry]"
            "(/servers/models), grouped by what it works on. A server loads only "
            "what is listed here, each at a pinned revision."
        ),
        "",
        "| Modality | Models | Vetted | Servers |",
        "|---|---|---|---|",
    ]
    for page in PAGES:
        listed = [e for s in page.sections for e in _listed(s)]
        vetted = sum(e.status == "vetted" for e in listed)
        servers = ", ".join(dict.fromkeys(f"`{s.server}`" for s in page.sections))
        lines.append(
            f"| [{page.title}](/catalog/{page.name}) | {len(listed)} | {vetted} | "
            f"{servers} |"
        )
    lines += [
        "",
        _STATUS_NOTE,
        "",
        "```bash",
        "cpipe --models          # the same list, with what is installed on this machine",
        "cpipe --installed       # only what is installed, with sizes",
        "```",
        "",
        (
            "These pages are generated from the registry file, so they are the "
            "list as of this version of the package. `cpipe --models` shows the "
            "list your installed version uses."
        ),
    ]
    return "\n".join(lines) + "\n"


def pages() -> dict[str, str]:
    """The catalogue's pages, by file name."""
    out = {"index.mdx": _index()}
    for page in PAGES:
        out[f"{page.name}.mdx"] = _page(page)
    return out


def write(folder: str | Path) -> list[Path]:
    """Write the catalogue into *folder*. The files that changed."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    changed = []
    for name, text in pages().items():
        path = folder / name
        if not path.exists() or path.read_text(encoding="utf-8") != text:
            path.write_text(text, encoding="utf-8")
            changed.append(path)
    return changed


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv if argv is None else argv
    if len(argv) != 2:
        print("usage: python -m named_pipes.catalog FOLDER", file=sys.stderr)
        return 2
    changed = write(argv[1])
    for path in changed:
        print(f"wrote {path}")
    if not changed:
        print(f"{argv[1]} is up to date")
    return 0


if __name__ == "__main__":
    sys.exit(main())
