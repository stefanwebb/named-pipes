"""© 2025–2026, Stefan Webb. Some Rights Reserved.

Except where otherwise noted, this work is licensed under a
Creative Commons Attribution-ShareAlike 4.0 International License
https://creativecommons.org/licenses/by-sa/4.0/deed.en
"""

"""Batch forced alignment CLI.

    python -m named_pipes.stt.align talk.wav --text-file talk.txt --format srt
    python -m named_pipes.stt.align clips/*.wav --aligner ctc-en --format ctm
    python -m named_pipes.stt.align meeting.wav --asr parakeet-tdt -o meeting.json

Transcript per file, first match wins: ``--text``, ``--text-file``, a sibling
``<audio>.txt``, otherwise the recognizer given by ``--asr``. Audio longer than
the aligner's limit is cut at silences (``--vad``), which also needs ``--asr``
to decide where a known transcript splits.
"""


import argparse
import json
import sys
from pathlib import Path

_FORMATS = ("json", "srt", "vtt", "ctm", "tsv")


def _parse(argv):
    p = argparse.ArgumentParser(
        prog="python -m named_pipes.stt.align",
        description="Forced-align transcripts to audio files (word timestamps).",
    )
    p.add_argument("audio", nargs="+", help="audio files (any format soundfile reads)")
    src = p.add_mutually_exclusive_group()
    src.add_argument("--text", help="transcript (single audio file only)")
    src.add_argument("--text-file", help="transcript file (single audio file only)")
    p.add_argument(
        "--aligner", default="qwen3", help="aligner name (see cpipe --stt-components)"
    )
    p.add_argument("--aligner-model", help="override the aligner's default model")
    p.add_argument(
        "--aligner-options",
        default="{}",
        metavar="JSON",
        help='extra aligner constructor options, e.g. \'{"language": "French"}\'',
    )
    p.add_argument(
        "--asr",
        help="recognizer for files without a transcript, and for splitting long files",
    )
    p.add_argument("--vad", default="silero", help="VAD used to cut long audio")
    p.add_argument(
        "--max-chunk-s",
        type=float,
        help="chunk limit in seconds (default: the aligner's own limit)",
    )
    p.add_argument("--format", choices=_FORMATS, default="json")
    p.add_argument(
        "-o",
        "--output",
        help="output file (one audio) or directory (several); default: stdout for "
        "one file, <audio>.<format> beside each file otherwise",
    )
    p.add_argument("-q", "--quiet", action="store_true", help="no progress on stderr")
    return p.parse_args(argv)


def _transcript(args, path: Path, single: bool) -> str | None:
    if args.text is not None or args.text_file is not None:
        if not single:
            sys.exit("--text/--text-file need exactly one audio file")
        if args.text is not None:
            return args.text
        return Path(args.text_file).read_text(encoding="utf-8")
    sibling = path.with_suffix(".txt")
    return sibling.read_text(encoding="utf-8") if sibling.exists() else None


def _destination(args, path: Path, single: bool) -> Path | None:
    if args.output:
        out = Path(args.output)
        if single and not out.is_dir():
            return out
        out.mkdir(parents=True, exist_ok=True)
        return out / f"{path.stem}.{args.format}"
    return None if single else path.with_suffix(f".{args.format}")


def main(argv=None) -> int:
    args = _parse(argv)
    from named_pipes.stt.align.batch import align_audio, format_result
    from named_pipes.stt.pipeline import registry
    from named_pipes.stt.pipeline.audio_io import load_audio

    log = (lambda *a: None) if args.quiet else (lambda *a: print(*a, file=sys.stderr))
    aligner = registry.build(
        "aligner", args.aligner, args.aligner_model, **json.loads(args.aligner_options)
    )
    asr = registry.build("asr", args.asr) if args.asr else None
    vad = registry.build("vad", args.vad) if args.vad and args.vad != "none" else None

    paths = [Path(a) for a in args.audio]
    single = len(paths) == 1
    failures = 0
    try:
        log(f"loading aligner {args.aligner} ...")
        for comp in (aligner, asr, vad):
            if comp is not None:
                comp.load()
        for path in paths:
            text = _transcript(args, path, single)
            audio = load_audio(path)
            log(
                f"{path}: {len(audio) / 16000:.1f} s, transcript: "
                f"{'given' if text else 'from ' + str(args.asr)}"
            )
            try:
                result = align_audio(
                    audio,
                    aligner,
                    text,
                    asr=asr,
                    vad=vad,
                    max_chunk_s=args.max_chunk_s,
                )
            except ValueError as exc:
                log(f"{path}: {exc}")
                failures += 1
                continue
            for c in result.chunks:
                if c.error:
                    log(f"{path}: chunk {c.start:.1f}-{c.end:.1f} s failed: {c.error}")
                    failures += 1
            rendered = format_result(result, args.format, file_id=path.stem)
            dest = _destination(args, path, single)
            if dest is None:
                sys.stdout.write(
                    rendered if rendered.endswith("\n") else rendered + "\n"
                )
            else:
                dest.write_text(rendered, encoding="utf-8")
                log(f"{path}: {len(result.words)} words → {dest}")
    finally:
        for comp in (aligner, asr, vad):
            if comp is not None:
                comp.close()
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
