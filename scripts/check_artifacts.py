#!/usr/bin/env python3
"""Guard new tracked artifacts. Never expose matching secret contents."""
from __future__ import annotations
import argparse
import json
from pathlib import PurePosixPath
import re
import subprocess


# Deliberately narrow defense in depth, not a complete credential audit.
SECRET_PATTERNS = (
    re.compile(rb"-----BEGIN (?:RSA |EC |OPENSSH |DSA |ENCRYPTED )?PRIVATE KEY-----"),
    re.compile(rb"\bgh[pousr]_[A-Za-z0-9]{30,}\b"),
    re.compile(rb"\bgithub_pat_[A-Za-z0-9_]{40,}\b"),
    re.compile(rb"\bAKIA[0-9A-Z]{16}\b"),
)


def git(*args: str) -> bytes:
    return subprocess.check_output(["git", *args])


MAX_ARTIFACT_BYTES = 10 * 1024 * 1024
GENERATED_DIRS = {"artifacts", "checkpoints", "datasets", "results", "models", "weights", "logs", ".cache"}
SERIALIZED_SUFFIXES = {".keras", ".h5", ".hdf5", ".pt", ".pth", ".onnx",
                       ".ckpt", ".safetensors", ".pkl", ".pickle", ".joblib",
                       ".npy", ".npz", ".tfrecord"}
EXCLUDED_LEGACY = {"16. Gender Detection from face.ipynb"}
# Exact previously documented Git blob IDs, not ownership or safety claims.
# Reject byte-identical aliases before collecting content even under new names.
EXCLUDED_LEGACY_BLOBS = {
    "7b9c62865cf93a3ce3fae99d49cf1e9d0bc73c70",
    "64ea4b02287c8d3b87d485e79f43427d1ecb2b78",
    # Pre-sanitization MNIST aggregate receipt with held-out row tuples.
    "4c2522d38bae361713cb26f6333b750f9063ae18",
}


def check_path(name: str) -> list[str]:
    path = PurePosixPath(name)
    if name in EXCLUDED_LEGACY:
        return ["excluded legacy notebook; do not read or republish"]
    if any(part.lower() in GENERATED_DIRS for part in path.parts[:-1]):
        return ["generated data/model/output directory"]
    if path.suffix.lower() in SERIALIZED_SUFFIXES:
        return ["serialized model/array artifact; keep outside Git"]
    return []


def check_changed_blob(name: str, data: bytes) -> list[str]:
    problems = check_path(name)
    if problems:
        return problems
    path = PurePosixPath(name)
    if path.name == ".env" or (path.name.startswith(".env.") and path.name not in (".env.example", ".env.sample")):
        problems.append("environment credential file")
    if any(pattern.search(data) for pattern in SECRET_PATTERNS):
        problems.append("possible credential (content intentionally withheld)")
    if path.suffix == ".ipynb":
        try:
            notebook = json.loads(data)
        except (ValueError, UnicodeDecodeError):
            problems.append("invalid notebook JSON")
        else:
            if notebook.get("metadata", {}).get("ml_case_studies", {}).get("smoke") in ("core", "neural"):
                if any(output.get("output_type") == "error" for cell in notebook.get("cells", [])
                       for output in cell.get("outputs", [])):
                    problems.append("saved execution error in modernized notebook")
                if any(cell.get("outputs") or cell.get("execution_count") is not None
                       for cell in notebook.get("cells", [])):
                    problems.append("saved outputs or execution counts in modernized notebook")
    return problems


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", required=True, help="Comparison base commit")
    parser.add_argument("--head", required=True, help="Proposed head commit")
    args = parser.parse_args()
    files = git("diff", "--name-only", "--no-renames", "--diff-filter=AM", "-z", args.base, args.head)
    failures = 0
    for raw in files.split(b"\0"):
        if not raw:
            continue
        name = raw.decode("utf-8", errors="surrogateescape")
        path_problems = check_path(name)
        if path_problems:
            for problem in path_problems:
                print(f"Blocked {name!s}: {problem}")
                failures += 1
            continue
        target = f"{args.head}:{name}"
        oid = git("rev-parse", "--verify", target).decode("ascii").strip()
        if oid in EXCLUDED_LEGACY_BLOBS:
            print(f"Blocked {name!s}: excluded legacy blob alias; contents withheld")
            failures += 1
            continue
        size = int(git("cat-file", "-s", target))
        if size > MAX_ARTIFACT_BYTES:
            print(f"Blocked new/modified artifact over 10 MiB: {name!s} ({size} bytes)")
            failures += 1
            continue
        problems = check_changed_blob(name, git("show", f"{args.head}:{name}"))
        for problem in problems:
            print(f"Blocked {name!s}: {problem}")
            failures += 1
    if failures:
        raise SystemExit(1)
    print("Changed tracked files passed size and basic artifact checks")


if __name__ == "__main__":
    main()
