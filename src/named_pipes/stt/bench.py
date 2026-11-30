"""© 2025–2026, Stefan Webb. Some Rights Reserved.

Except where otherwise noted, this work is licensed under a
Creative Commons Attribution-ShareAlike 4.0 International License
https://creativecommons.org/licenses/by-sa/4.0/deed.en

A/B harness for the voice pipeline.

Streams audio files through every combination of the components you list and
reports, per combination: WER against a reference, real-time factor, per-stage
compute, first-token latency, endpointing delay, flush time and how each turn
ended. Run it on your own recordings before committing to a component — the
research behind this package found no neutral cross-model Mac benchmark, and
ports of the same weights differ by several WER points.

Usage::

    python -m named_pipes.stt.bench clip.wav --ref "expected words" \\
        --asr voxtral,nemotron-en --vad silero,ten --turn silence,smart-turn

    # references from sibling .txt files; noise mixed in at 5 dB
    python -m named_pipes.stt.bench data/*.wav --noise cafe.wav --snr 5 \\
        --denoiser none,gtcrn --json results.json

Each audio file is followed by ``--tail-ms`` of silence so endpointing can fire.
"""

from __future__ import annotations

import argparse
import gc
import itertools
import json
import re
import sys
import time
from pathlib import Path

import numpy as np

from named_pipes.stt.pipeline.audio_io import load_audio, mix_at_snr
from named_pipes.stt.pipeline.engine import PipelineConfig, VoicePipeline


def normalize(text: str) -> list[str]:
    text = text.lower().replace("’", "'")
    text = re.sub(r"[^\w\s']", " ", text)
    return [w for w in text.split() if w]


def wer(ref: str, hyp: str) -> tuple[float, int, int]:
    """Word error rate, plus (edits, reference words)."""
    r, h = normalize(ref), normalize(hyp)
    d = list(range(len(h) + 1))
    for i in range(1, len(r) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(h) + 1):
            cur = d[j]
            d[j] = min(d[j] + 1, d[j - 1] + 1, prev + (r[i - 1] != h[j - 1]))
            prev = cur
    edits = d[len(h)]
    return (edits / len(r) if r else float(len(h) > 0)), edits, len(r)


def _split(value: str | None) -> list[str | None]:
    if not value:
        return [None]
    return [None if v in ("", "none") else v for v in value.split(",")]


def _reference(path: Path, ref: str | None) -> str | None:
    if ref is not None:
        return ref
    txt = path.with_suffix(".txt")
    return txt.read_text().strip() if txt.exists() else None


def run(args) -> list[dict]:
    files = [Path(p) for p in args.audio]
    noise = load_audio(args.noise) if args.noise else None
    combos = list(
        itertools.product(
            _split(args.asr) if args.asr else ["voxtral"],
            _split(args.vad) if args.vad else ["silero"],
            _split(args.turn) if args.turn else ["silence"],
            _split(args.denoiser),
            _split(args.isolator),
        )
    )
    extra = json.loads(args.config) if args.config else {}
    results = []
    for asr, vad, turn, den, iso in combos:
        label = f"asr={asr} vad={vad} turn={turn} denoiser={den or '-'} isolator={iso or '-'}"
        print(f"\n=== {label}", flush=True)
        cfg = PipelineConfig(
            asr=asr, vad=vad, turn=turn, denoiser=den, isolator=iso, **extra
        )
        pipe = VoicePipeline(cfg, verbose=args.verbose)
        t = time.perf_counter()
        try:
            pipe.load()
        except Exception as e:
            print(f"  load failed: {e}", flush=True)
            results.append({"config": label, "error": str(e)})
            continue
        load_s = time.perf_counter() - t
        edits = words = 0
        rows = []
        for path in files:
            audio = load_audio(path)
            if noise is not None:
                audio = mix_at_snr(audio, noise, args.snr)
            stats = pipe.run_file(
                audio, trailing_silence_ms=args.tail_ms, realtime=args.realtime
            )
            hyp = " ".join(t["text"].strip() for t in stats["turns"]).strip()
            ref = _reference(path, args.ref)
            row = {"file": str(path), "hyp": hyp, **stats}
            if ref is not None:
                w, e, n = wer(ref, hyp)
                edits, words = edits + e, words + n
                row.update(ref=ref, wer=round(w, 4))
            rows.append(row)
            turns = stats["turns"]
            print(
                f"  {path.name}: rtf={stats['rtf']} turns={len(turns)} "
                f"reasons={[t['reason'] for t in turns]} "
                + (f"wer={row['wer']:.3f} " if "wer" in row else "")
                + f"hyp={hyp!r}",
                flush=True,
            )
        all_turns = [t for r in rows for t in r["turns"]]

        def med(key, turns=all_turns):
            vals = [t[key] for t in turns if t.get(key) is not None]
            return float(np.median(vals)) if vals else None

        summary = {
            "config": label,
            "load_s": round(load_s, 2),
            "wer": round(edits / words, 4) if words else None,
            "rtf": round(
                sum(r["compute_s"] for r in rows)
                / max(sum(r["audio_s"] for r in rows), 1e-9),
                4,
            ),
            "turns": len(all_turns),
            "median_first_token_ms": med("first_token_ms"),
            "median_endpoint_ms": med("endpoint_ms"),
            "median_flush_ms": med("flush_ms"),
            "files": rows,
        }
        results.append(summary)
        pipe.close()
        del pipe
        gc.collect()
        try:
            import mlx.core as mx

            mx.clear_cache()
        except Exception:
            pass

    print("\n" + _table(results))
    return results


def _table(results: list[dict]) -> str:
    head = [
        "config",
        "WER",
        "RTF",
        "turns",
        "1st tok ms",
        "endpoint ms",
        "flush ms",
        "load s",
    ]
    lines = [" | ".join(head), " | ".join("---" for _ in head)]

    def fmt(v):
        return "-" if v is None else (f"{v:.3f}" if isinstance(v, float) else str(v))

    for r in results:
        if "error" in r:
            lines.append(f"{r['config']} | load failed: {r['error']}")
            continue
        lines.append(
            " | ".join(
                [
                    r["config"],
                    fmt(r["wer"]),
                    fmt(r["rtf"]),
                    fmt(r["turns"]),
                    fmt(r["median_first_token_ms"]),
                    fmt(r["median_endpoint_ms"]),
                    fmt(r["median_flush_ms"]),
                    fmt(r["load_s"]),
                ]
            )
        )
    return "\n".join(lines)


def main(argv=None) -> None:
    p = argparse.ArgumentParser(
        prog="python -m named_pipes.stt.bench",
        description="A/B voice-pipeline components on audio files.",
    )
    p.add_argument(
        "audio", nargs="+", help="audio files (any rate; .txt sibling = reference)"
    )
    p.add_argument("--ref", help="reference transcript (applies to every file)")
    p.add_argument("--asr", help="comma-separated recognizers (default voxtral)")
    p.add_argument("--vad", help="comma-separated VADs (default silero)")
    p.add_argument("--turn", help="comma-separated turn detectors (default silence)")
    p.add_argument(
        "--denoiser", help="comma-separated denoisers; 'none' for a no-denoiser arm"
    )
    p.add_argument(
        "--isolator", help="comma-separated isolators; 'none' for a no-isolator arm"
    )
    p.add_argument(
        "--config", help="extra PipelineConfig fields as JSON (applied to all arms)"
    )
    p.add_argument("--noise", help="noise file to mix into every clip")
    p.add_argument(
        "--snr", type=float, default=10.0, help="SNR in dB for --noise (default 10)"
    )
    p.add_argument(
        "--tail-ms", type=int, default=3000, help="trailing silence (default 3000)"
    )
    p.add_argument(
        "--realtime", action="store_true", help="pace input at wall-clock speed"
    )
    p.add_argument("--json", help="write full results to this file")
    p.add_argument("-v", "--verbose", action="store_true")
    args = p.parse_args(argv)
    results = run(args)
    if args.json:
        Path(args.json).write_text(json.dumps(results, indent=2))
        print(f"\nwrote {args.json}", file=sys.stderr)


if __name__ == "__main__":
    main()
