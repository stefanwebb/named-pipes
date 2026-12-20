"""
© 2025–2026, Stefan Webb. Some Rights Reserved.

Except where otherwise noted, this work is licensed under a
Creative Commons Attribution-ShareAlike 4.0 International License
https://creativecommons.org/licenses/by-sa/4.0/deed.en

Check that a built wheel holds what an installed package needs.

    python tests/check_wheel.py dist/named_pipes-*.whl

`get_help` serves the HELP.md beside each server, and every server reads the
model registry (models.toml); both are data, not code: a wheel built without
them still imports and still passes every test run from a checkout. Run by CI
on the wheel it has just built.
"""

import sys
import zipfile
from pathlib import Path

SRC = Path(__file__).resolve().parent.parent / "src" / "named_pipes"


def check(wheel: str) -> list[str]:
    names = set(zipfile.ZipFile(wheel).namelist())
    problems = []
    top_level = {name.split("/")[0] for name in names}
    extra = {
        t for t in top_level if t != "named_pipes" and not t.endswith(".dist-info")
    }
    if extra:
        problems.append(f"unexpected top-level entries: {sorted(extra)}")
    for data in [*sorted(SRC.rglob("HELP.md")), SRC / "models.toml"]:
        wanted = f"named_pipes/{data.relative_to(SRC).as_posix()}"
        if wanted not in names:
            problems.append(f"missing {wanted}")
    for source in sorted(SRC.rglob("*.py")):
        wanted = f"named_pipes/{source.relative_to(SRC).as_posix()}"
        if wanted not in names:
            problems.append(f"missing {wanted}")
    return problems


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print(__doc__, file=sys.stderr)
        return 2
    problems = check(argv[1])
    for problem in problems:
        print(f"{argv[1]}: {problem}", file=sys.stderr)
    if not problems:
        print(f"{argv[1]}: ok")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
