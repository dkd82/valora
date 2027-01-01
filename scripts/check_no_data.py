"""Fail if a change adds a dataset file or a file larger than 1 MB.

Usage: python scripts/check_no_data.py BASE_REF   (compares BASE_REF...HEAD)
Only files *added* by the change are examined, so existing small files stay valid.
"""
from __future__ import annotations

import subprocess
import sys

MAX_BYTES = 1_000_000
FORBIDDEN_SUFFIXES = (
    ".parquet", ".jsonl", ".jsonl.gz", ".csv.gz", ".arrow", ".feather", ".pkl", ".pickle",
)
FORBIDDEN_DIRS = ("/data/",)


def added_files(base: str) -> list[str]:
    out = subprocess.run(
        ["git", "diff", "--name-only", "--diff-filter=A", f"{base}...HEAD"],
        check=True, capture_output=True, text=True,
    ).stdout
    return [line for line in out.splitlines() if line]


def blob_size(path: str) -> int:
    return int(subprocess.run(
        ["git", "cat-file", "-s", f"HEAD:{path}"], check=True, capture_output=True, text=True
    ).stdout)


def problems(paths: list[str], size=blob_size) -> list[str]:
    found = []
    for path in paths:
        low = "/" + path.lower()
        if low.endswith(FORBIDDEN_SUFFIXES) or any(d in low for d in FORBIDDEN_DIRS):
            found.append(f"{path}: dataset or data file, download it locally, do not commit it")
        elif size(path) > MAX_BYTES:
            found.append(f"{path}: larger than 1 MB")
    return found


def main() -> int:
    base = sys.argv[1] if len(sys.argv) > 1 else "origin/main"
    bad = problems(added_files(base))
    for line in bad:
        print("ERROR", line)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
