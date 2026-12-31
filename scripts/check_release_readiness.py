#!/usr/bin/env python3
"""Read-only, fail-closed release readiness audit. Never publishes a release."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import posixpath
import re
import subprocess
import sys
from urllib.parse import unquote, urlsplit

try:
    from .check_artifacts import check_path, MAX_ARTIFACT_BYTES, EXCLUDED_LEGACY_BLOBS
except ImportError:  # Direct CLI invocation.
    from check_artifacts import check_path, MAX_ARTIFACT_BYTES, EXCLUDED_LEGACY_BLOBS

CURATED = {
    "01. Movie review sentiment analysis.ipynb": "core",
    "02. Reuters Newswire classification.ipynb": "core",
    "03. Boston House Price Prediction.ipynb": "core",
    "04. MNIST Digit Classification.ipynb": "neural",
    "08. Create Word Embeddings.ipynb": "core",
    "09. NumPy Implementation of Recurrent Neural Network Forward Pass.ipynb": "core",
    "10. Recurrent Neural Networks in Keras.ipynb": "neural",
    "23. MiniVGGNet from Scratch on CIFAR-10 with BN.ipynb": "neural",
    "24. Synthetic Object Classification.ipynb": "core",
}
REQUIRED_CHECKS = (
    "rights_and_history_review", "source_archive_review", "exact_head_ci",
    "clean_core_install_and_smoke", "clean_neural_install_and_smoke",
    "numpy_rnn_rerun", "imdb_rerun", "synthetic_regression_rerun", "cifar10_rerun",
    "remaining_case_disposition", "release_notes_review", "owner_release_approval",
)


def git(*args: str) -> bytes:
    return subprocess.check_output(["git", *args])


def tracked_blobs(raw: bytes) -> dict[str, tuple[str, int]]:
    """Parse metadata only; no dataset, notebook output or weight blob is read."""
    files = {}
    for entry in raw.split(b"\0"):
        if not entry:
            continue
        meta, name = entry.split(b"\t", 1)
        mode, kind, oid, size = meta.split()
        path = name.decode("utf-8", errors="surrogateescape")
        if kind == b"blob":
            files[path] = (oid.decode("ascii"), int(size))
        else:
            # Unknown or unreviewed Gitlink objects are not ordinary files.
            files[path] = (oid.decode("ascii"), -1)
    return files


def relative_readme_paths(markdown: str) -> list[str]:
    """Resolve the README's ordinary inline links/images; remote URLs skipped."""
    found = []
    for destination in re.findall(r"\]\(([^)\s]+)\)", markdown):
        part = urlsplit(destination)
        if part.scheme or part.netloc or not part.path:
            continue
        found.append(posixpath.normpath(unquote(part.path)))
    return sorted(set(found))


def audit_tree(files, read_blob):
    structural, release_blocks = [], []
    for name, (oid, size) in sorted(files.items()):
        if oid in EXCLUDED_LEGACY_BLOBS:
            release_blocks.append(f"{name}: excluded legacy blob identity; contents withheld")
        problems = check_path(name)
        if problems:
            release_blocks.append(f"{name}: {', '.join(problems)}")
        if size < 0:
            release_blocks.append(f"{name}: unsupported non-blob entry")
        if size > MAX_ARTIFACT_BYTES:
            release_blocks.append(f"{name}: tracked file over 10 MiB")
        if name.endswith(".ipynb") and name not in CURATED:
            release_blocks.append(f"{name}: notebook outside curated allowlist")
    # Read only exact known, curated, small source notebooks and README.
    # Excluded historical objects are never opened, even in audit mode.
    for name, group in CURATED.items():
        if name not in files:
            structural.append(f"{name}: missing curated notebook")
            continue
        if files[name][0] in EXCLUDED_LEGACY_BLOBS:
            structural.append(f"{name}: excluded legacy blob alias; contents withheld")
            continue
        if not 0 <= files[name][1] <= MAX_ARTIFACT_BYTES:
            structural.append(f"{name}: invalid curated notebook size")
            continue
        try:
            nb = json.loads(read_blob(name))
        except (ValueError, UnicodeDecodeError):
            structural.append(f"{name}: invalid notebook source")
            continue
        if nb.get("metadata", {}).get("ml_case_studies", {}).get("smoke") != group:
            structural.append(f"{name}: expected smoke group {group}")
        if any(cell.get("outputs") or cell.get("execution_count") is not None
               for cell in nb.get("cells", [])):
            structural.append(f"{name}: saved outputs or execution counts")
    if "README.md" not in files or not 0 <= files["README.md"][1] <= MAX_ARTIFACT_BYTES:
        structural.append("README missing or too large")
    elif files["README.md"][0] in EXCLUDED_LEGACY_BLOBS:
        structural.append("README is an excluded legacy blob alias; contents withheld")
    else:
        for path in relative_readme_paths(read_blob("README.md").decode("utf-8")):
            if path not in files:
                structural.append(f"README unresolved relative path: {path}")
    return structural, release_blocks


def audit_receipt(receipt, candidate):
    """Check receipt completeness, not authenticity. Reviewer verifies evidence."""
    errors = []
    if not isinstance(receipt, dict) or receipt.get("candidate_commit") != candidate:
        errors.append("receipt absent or not bound to exact candidate commit")
    checks = receipt.get("checks", {}) if isinstance(receipt, dict) else {}
    if not isinstance(checks, dict):
        checks = {}
    for required in REQUIRED_CHECKS:
        item = checks.get(required)
        if (not isinstance(item, dict) or item.get("status") != "pass"
                or not isinstance(item.get("evidence"), str)
                or not item["evidence"].strip()):
            errors.append(f"missing reviewed passing receipt: {required}")
    return errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ref", default="HEAD")
    parser.add_argument("--receipt", type=Path,
                        help="External reviewed evidence JSON bound to candidate commit")
    parser.add_argument("--release", action="store_true",
                        help="Require all prerequisites; refuses blocked candidates")
    args = parser.parse_args()
    candidate = git("rev-parse", "--verify", "--end-of-options", args.ref + "^{commit}").decode().strip()
    files = tracked_blobs(git("ls-tree", "-r", "-z", "-l", candidate))
    structural, blocks = audit_tree(files, lambda p: git("show", f"{candidate}:{p}"))
    receipt = json.loads(args.receipt.read_text(encoding="utf-8")) if args.receipt else {}
    blocks.extend(audit_receipt(receipt, candidate))
    if args.release:
        # Rights checker must execute only from this exact clean checked-out
        # candidate, never arbitrary retrieved source from a historical ref.
        if (git("rev-parse", "HEAD").decode().strip() != candidate
                or git("status", "--porcelain", "--untracked-files=no").strip()):
            blocks.append("release gate requires exact clean checkout")
        elif "scripts/check_release_rights.py" not in files:
            blocks.append("artifact/data rights checker missing")
        else:
            result = subprocess.run([sys.executable, "scripts/check_release_rights.py",
                                     "--ref", candidate, "--release"], check=False)
            if result.returncode:
                blocks.append("artifact/data rights checker rejected candidate")
    print(f"Candidate {candidate}; {len(files)} tracked entries; {len(CURATED)} curated notebooks")
    for item in structural:
        print("STRUCTURAL ERROR:", item)
    for item in blocks:
        print("RELEASE BLOCKER:", item)
    print("Release readiness:", "BLOCKED" if structural or blocks else "REVIEW REQUIRED")
    print("Receipts are claims requiring independent review; this command never tags or publishes.")
    return 2 if structural or (args.release and blocks) else 0


if __name__ == "__main__":
    raise SystemExit(main())
