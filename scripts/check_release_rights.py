"""Fail-closed metadata audit for a review candidate (never a publication grant).

The blocked legacy objects are identified from tree entries, never read.
This gate does not rewrite files, create archives, or prove legal clearance.
"""
from __future__ import annotations

import argparse
import json
from pathlib import PurePosixPath
import re
import subprocess
from typing import Callable

try:
    from .check_artifacts import EXCLUDED_LEGACY_BLOBS
except ImportError:  # Direct CLI invocation.
    from check_artifacts import EXCLUDED_LEGACY_BLOBS

POLICY_PATH = "docs/asset-rights.json"
MAX_NOTEBOOK_BYTES = 1_000_000
SHA = re.compile(r"[0-9a-f]{40,64}\Z")
REMOTE_IMAGE = re.compile(
    r"!\[[^\]]*\]\(\s*(?:<\s*)?(?:https?:|//|data:)|<img\b", re.I
)


def parse_tree(data: bytes) -> dict[str, dict]:
    """Parse NUL-terminated git ls-tree --long -r -z output."""
    entries = {}
    for entry in data.split(b"\0"):
        if not entry:
            continue
        metadata, raw_path = entry.split(b"\t", 1)
        mode, kind, oid, size = metadata.decode("ascii").split()
        path = raw_path.decode("utf-8", errors="strict")
        if (
            path in entries
            or path.startswith("/")
            or any(part in {"", ".", ".."} for part in path.split("/"))
            or not SHA.fullmatch(oid)
        ):
            raise ValueError("Invalid tree entry")
        entries[path] = {
            "mode": mode,
            "kind": kind,
            "sha": oid,
            "size": int(size) if size != "-" else None,
        }
    return entries


def ordinary_source(path: str) -> bool:
    """Identify text/source paths requiring separate normal code review."""
    if path in {".gitignore", ".gitattributes", "LICENSE", "README.md", "CITATION.cff"}:
        return True
    p = PurePosixPath(path)
    if p.parts[0] == ".github":
        return p.suffix in {".yml", ".yaml", ".md"}
    if p.parts[0] in {"ml_case_studies", "scripts", "tests"}:
        return p.suffix == ".py"
    if p.parts[0] == "requirements":
        return p.suffix in {".txt", ".in"}
    if p.parts[0] == "docs" and p.parts[1:2] != ("assets",):
        return p.suffix in {".md", ".json"}
    return False


def notebook_problems(raw: bytes) -> list[str]:
    """Curated source notebooks must not carry outputs or external pictures."""
    n = json.loads(raw)
    if not isinstance(n, dict) or n.get("nbformat") != 4 or not isinstance(n.get("cells"), list):
        return ["invalid notebook structure"]
    errors = []
    for cell in n["cells"]:
        if not isinstance(cell, dict):
            errors.append("invalid notebook cell")
            continue
        if cell.get("outputs") or cell.get("attachments") or cell.get("execution_count") is not None:
            errors.append("saved output, attachment, or execution state")
        source = cell.get("source", "")
        if isinstance(source, list):
            source = "".join(source)
        if not isinstance(source, str):
            errors.append("invalid notebook source")
        elif REMOTE_IMAGE.search(source):
            errors.append("external/embedded image reference")
    return sorted(set(errors))


def audit_tree(
    entries: dict[str, dict],
    policy: dict,
    read_blob: Callable[[str], bytes],
) -> dict:
    """Read only explicitly curated, reasonably sized notebooks.

    Excluded assets are always blockers, including a changed blob at the
    same path. Visual assets and reviewed external-data result receipts require
    exact reviewed blob identities. Receipt content is not fetched by this gate.
    """
    if policy.get("schema_version") != 1:
        raise ValueError("Unsupported rights ledger version")
    blocked = {a["path"]: a for a in policy["excluded_assets"]}
    blocked_oids = EXCLUDED_LEGACY_BLOBS | {a["git_blob_sha"] for a in blocked.values()}
    visuals = {a["path"]: a for a in policy["reviewed_visual_assets"]}
    notebooks = set(policy["curated_notebooks"])
    receipts = {a["path"]: a for a in policy.get("reviewed_result_receipts", [])}
    categories = [set(blocked), set(visuals), notebooks, set(receipts)]
    if sum(map(len, categories)) != len(set().union(*categories)):
        raise ValueError("Rights ledger categorization overlaps")
    if len(receipts) != len(policy.get("reviewed_result_receipts", [])):
        raise ValueError("Duplicate reviewed result receipt")
    if any(a.get("export_disposition") not in {"aggregate_candidate", "sanitize_before_export"}
           for a in receipts.values()):
        raise ValueError("Unexpected result receipt disposition")

    excluded_present, unreviewed, verified_notebooks, verified_visuals = [], [], [], []
    verified_receipts, pending_receipt_exports = [], []
    for path, e in sorted(entries.items()):
        if path in blocked:
            b = blocked[path]
            excluded_present.append({
                "path": path, "sha": e["sha"], "size_bytes": e["size"],
                "matches_reviewed_legacy_blob": (
                    e["sha"] == b["git_blob_sha"] and e["size"] == b["size_bytes"]
                )
            })
            continue  # never inspect blocked bytes
        if e["sha"] in blocked_oids:
            unreviewed.append({"path": path, "reason": "excluded legacy blob alias; contents withheld"})
            continue  # exact identity is excluded regardless of path/category
        if e["kind"] != "blob" or e["mode"] not in {"100644", "100755"}:
            unreviewed.append({"path": path, "reason": "not a regular Git blob"})
            continue
        if path in visuals:
            a = visuals[path]
            if e["sha"] == a["git_blob_sha"] and e["size"] == a["size_bytes"]:
                verified_visuals.append(path)
            else:
                unreviewed.append({"path": path, "reason": "visual asset has changed"})
            continue
        if path in receipts:
            a = receipts[path]
            if e["sha"] == a["git_blob_sha"] and e["size"] == a["size_bytes"]:
                verified_receipts.append(path)
                if a["export_disposition"] == "sanitize_before_export":
                    pending_receipt_exports.append(path)
            else:
                unreviewed.append({"path": path, "reason": "reviewed result receipt has changed"})
            continue  # never inspect receipt bytes in this gate
        if path in notebooks:
            if e["size"] is None or e["size"] > MAX_NOTEBOOK_BYTES:
                unreviewed.append({"path": path, "reason": "notebook too large to audit"})
                continue
            try:
                problems = notebook_problems(read_blob(e["sha"]))
            except (ValueError, TypeError, UnicodeError):
                problems = ["notebook content could not be validated"]
            if problems:
                unreviewed.append({"path": path, "reason": "; ".join(problems)})
            else:
                verified_notebooks.append(path)
            continue
        if not ordinary_source(path):
            unreviewed.append({"path": path, "reason": "unreviewed asset or source path"})
    for path in sorted(notebooks - set(entries)):
        unreviewed.append({"path": path, "reason": "curated notebook missing"})

    for path in sorted(set(receipts) - set(entries)):
        unreviewed.append({"path": path, "reason": "reviewed result receipt missing; reconcile ledger"})

    conditions = policy["release_conditions"]
    pending = [
        key for key in ("owner_approved_current_tree_remediation",
                        "historical_public_refs_reconciled",
                        "actual_release_archive_reviewed")
        if conditions.get(key) is not True
    ]
    return {
        "scope": "metadata and curated notebook-output checks only; separate content/licence review required",
        "tracked_entries": len(entries),
        "excluded_present": excluded_present,
        "unreviewed": unreviewed,
        "verified_curated_notebooks": verified_notebooks,
        "verified_visual_assets": verified_visuals,
        "verified_result_receipts": verified_receipts,
        "pending_receipt_export_reviews": pending_receipt_exports,
        "pending_owner_release_gates": pending,
        "release_ready": not (excluded_present or unreviewed or pending or pending_receipt_exports),
    }


def git(*args: str) -> bytes:
    return subprocess.check_output(["git", *args])


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ref", default="HEAD", help="Candidate commit or ref")
    p.add_argument("--release", action="store_true", help="Fail while publication is blocked")
    args = p.parse_args(argv)
    if args.ref.startswith("-"):
        p.error("Invalid candidate ref")
    commit = git("rev-parse", "--verify", "--end-of-options", args.ref + "^{commit}").decode().strip()
    if not SHA.fullmatch(commit):
        raise ValueError("Invalid commit identity")
    entries = parse_tree(git("ls-tree", "-r", "--long", "-z", commit))
    policy_entry = entries[POLICY_PATH]
    if policy_entry["sha"] in EXCLUDED_LEGACY_BLOBS:
        raise ValueError("Rights ledger is an excluded legacy blob alias; contents withheld")
    if policy_entry["kind"] != "blob" or policy_entry["mode"] not in {"100644", "100755"}:
        raise ValueError("Rights ledger must be a regular Git blob")
    policy = json.loads(git("cat-file", "blob", policy_entry["sha"]))
    report = audit_tree(entries, policy, lambda oid: git("cat-file", "blob", oid))
    report["candidate_commit"] = commit
    print(json.dumps(report, indent=2))
    if args.release:
        return 0 if report["release_ready"] else 1
    # Regular CI can audit the still-blocked tree without pretending it is
    # ready for release. Unexpected unreviewed assets do fail this audit.
    return 1 if report["unreviewed"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
