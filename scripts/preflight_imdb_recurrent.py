#!/usr/bin/env python3
"""Read-only preflight for the canonical Linux/Python 3.12 IMDB recurrent run."""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
LOCK = "requirements/neural-py312-linux.txt"
# Same official archive fingerprint as ml_case_studies/imdb_benchmark.py.
ARCHIVE_SHA256 = "69664113be75683a8fe16e3ed0ab59fda8886cb3cd7ada244f7d9544e4676b9f"


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_pins(lock_text):
    pins = {}
    for line in lock_text.splitlines():
        # uv's unconditional, hash-locked Linux requirements are pinned on
        # unindented declaration lines; comments/continuations follow.
        if not line.strip() or line.lstrip().startswith("#") or line[0].isspace():
            continue
        match = re.fullmatch(r"([a-z0-9._-]+)==([0-9A-Za-z.+_-]+)\s*\\?", line)
        if not match:
            raise ValueError("unexpected lock declaration")
        name = re.sub(r"[-_.]+", "-", match[1]).lower()
        if name in pins:
            raise ValueError("duplicate lock pin")
        pins[name] = match[2]
    required = {"tensorflow-cpu", "keras", "numpy", "scikit-learn", "scipy"}
    if not required <= pins.keys():
        raise ValueError("required neural lock pins missing")
    return pins


def check(archive, lock_path, *, version=importlib.metadata.version,
          system=platform.system, machine=platform.machine,
          python_version=platform.python_version_tuple,
          implementation=platform.python_implementation):
    lock_bytes = Path(lock_path).read_bytes()
    pins = read_pins(lock_bytes.decode("utf-8"))
    platform_match = (system() == "Linux" and machine() == "x86_64"
                      and python_version()[:2] == ("3", "12")
                      and implementation() == "CPython")
    missing, mismatched = [], []
    for name, expected in sorted(pins.items()):
        try:
            actual = version(name)
        except importlib.metadata.PackageNotFoundError:
            missing.append(name)
            continue
        if actual != expected:
            mismatched.append(name)
    try:
        archive_state = "match" if sha256_file(archive) == ARCHIVE_SHA256 else "mismatch"
    except OSError:
        archive_state = "missing_or_unreadable"
    ready = platform_match and not missing and not mismatched and archive_state == "match"
    return {
        "status": "prerequisites_match" if ready else "blocked",
        "platform_match": platform_match,
        "lock_sha256": hashlib.sha256(lock_bytes).hexdigest(),
        "lock_package_count": len(pins),
        "missing_packages": missing,
        "mismatched_packages": mismatched,
        "archive": archive_state,
        "limitations": "Read-only metadata/byte checks only; not installed-wheel authenticity, data-use authorization, memory availability, durable compute, or benchmark completion.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path,
                        help="existing private Keras datasets/imdb.npz (never downloaded)")
    args = parser.parse_args()
    try:
        report = check(args.archive, ROOT / LOCK)
    except (OSError, ValueError):
        parser.exit(2, "Unusable canonical lock; no preflight report emitted.\n")
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["status"] == "prerequisites_match" else 2


if __name__ == "__main__":
    sys.exit(main())
