"""Check tracked text trees for disallowed U+2014 em dashes."""

from __future__ import annotations

import sys
from pathlib import Path

_CHECK_ROOTS = (
    "stnk_ocr",
    "scripts",
    "tests",
    "docs",
    "reports",
    "metadata",
    "config",
    "containers",
)
_CHECK_FILES = ("README.md", "CITATION.cff")
_CHECK_SUFFIXES = {".py", ".md", ".qmd", ".yml", ".yaml", ".tsv", ".toml", ".cff"}


def main() -> int:
    """Scan repository text files and exit non-zero if any U+2014 em-dash is present."""
    repo_root = Path(__file__).resolve().parent.parent
    candidates: list[Path] = []
    for root_name in _CHECK_ROOTS:
        root_path = repo_root / root_name
        if root_path.is_dir():
            candidates.extend(
                p for p in root_path.rglob("*") if p.is_file() and p.suffix in _CHECK_SUFFIXES
            )
    for file_name in _CHECK_FILES:
        file_path = repo_root / file_name
        if file_path.is_file():
            candidates.append(file_path)

    violations: list[str] = []
    for path in sorted(set(candidates)):
        rel = path.relative_to(repo_root).as_posix()
        for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            if "\u2014" in line:
                violations.append(f"{rel}:{line_no}")

    if violations:
        print("Disallowed U+2014 em-dash found at:", file=sys.stderr)
        for item in violations:
            print(f"  {item}", file=sys.stderr)
        return 1

    print(f"Em-dash check passed ({len(set(candidates))} files).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
