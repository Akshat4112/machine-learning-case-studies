"""Offline data provenance and partition preflight; never acquire or expose raw records.

The registry is a protocol declaration, not benchmark evidence. File hashes must
be checked on separately authorized local archives before parsing or fitting.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import re
from collections.abc import Mapping, Iterable

ROOT = Path(__file__).resolve().parents[1]
REGISTRY = ROOT / "docs" / "data-manifests.json"
HEX64 = re.compile(r"[0-9a-f]{64}")
HEX40 = re.compile(r"[0-9a-f]{40}")


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def json_digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True,
                                     allow_nan=False).encode("utf-8")).hexdigest()


def required_text(value, key):
    if not isinstance(value.get(key), str) or not value[key].strip():
        raise ValueError(f"Missing {key}")


def validate_registry(registry, *, root=ROOT):
    """Validate metadata; never traverse archived notebooks or data directories."""
    if registry.get("schema_version") != 1 or not registry.get("cases") or not registry.get("sources"):
        raise ValueError("Invalid protocol registry")
    for name, source in registry["sources"].items():
        for key in ("provider", "version", "url", "terms_url", "loader", "sha256", "schema", "terms"):
            required_text(source, key)
        if not HEX64.fullmatch(source["sha256"]) or not all(source[key].startswith("https://")
                        for key in ("url", "terms_url", "loader")) or source.get("redistribute") is not False:
            raise ValueError(f"Unsafe or unpinned external source: {name}")
    seen_ids, seen_notebooks = set(), set()
    for case in registry["cases"]:
        required_text(case, "id")
        required_text(case, "notebook")
        name, path = case["id"], Path(case["notebook"])
        if name in seen_ids or case["notebook"] in seen_notebooks:
            raise ValueError("Repeated case/notebook")
        seen_ids.add(name)
        seen_notebooks.add(case["notebook"])
        if path.is_absolute() or ".." in path.parts or path.suffix != ".ipynb" or not (Path(root) / path).is_file():
            raise ValueError(f"Invalid curated notebook path: {name}")
        if not case.get("modes"):
            raise ValueError(f"Missing protocol modes: {name}")
        for mode, protocol in case["modes"].items():
            for key in ("kind", "partition", "fit", "limits"):
                required_text(protocol, key)
            if protocol["kind"] == "external":
                if protocol.get("source") not in registry["sources"]:
                    raise ValueError(f"Unknown external source: {name}/{mode}")
            elif protocol["kind"] in {"generated", "optional_local"}:
                required_text(protocol, "generator")
                required_text(protocol, "schema")
            else:
                raise ValueError(f"Unknown protocol mode: {name}/{mode}")
            counts = protocol.get("counts", {})
            if not counts or any(type(n) is not int or n <= 0 for n in counts.values()):
                raise ValueError(f"Invalid split counts: {name}/{mode}")
            if not protocol.get("metrics") or any(not isinstance(v, str) or not v.strip() for v in protocol["metrics"].values()):
                raise ValueError(f"Metric definitions required: {name}/{mode}")
            if "seed" not in protocol:
                raise ValueError(f"Seed required: {name}/{mode}")
    return {"cases": len(seen_ids), "external_sources": len(registry["sources"])}


def load_registry():
    registry = json.loads(REGISTRY.read_text(encoding="utf-8"))
    validate_registry(registry)
    return registry


def verify_local_source(source_id, path, *, terms_ack=False, registry=None):
    """Verify bytes before decoding; acknowledgement isn't blanket legal permission.

    The caller must independently review terms and authorization. No network I/O
    or extraction is performed. Return only non-sensitive, aggregate metadata.
    """
    sources = (load_registry() if registry is None else registry)["sources"]
    if source_id not in sources:
        raise ValueError("Unknown source")
    if terms_ack is not True:
        raise ValueError("Review source terms and explicitly acknowledge permitted use")
    source = sources[source_id]
    actual = sha256_file(path)
    if actual != source["sha256"]:
        raise ValueError("Source SHA-256 mismatch; refuse to decode or train")
    if "expected_bytes" in source and Path(path).stat().st_size != source["expected_bytes"]:
        raise ValueError("Source byte length mismatch")
    return {"source_id": source_id, "version": source["version"], "url": source["url"],
            "terms_url": source["terms_url"], "local_use_acknowledged": True,
            "source_sha256": actual, "bytes": Path(path).stat().st_size,
            "redistribution_permitted_by_this_protocol": False}


def partition_receipt(splits: Mapping[str, Iterable[str]], *, pool_ids=None, test_ids=None,
                      groups=None, sample_sha256=None, expected_counts=None, excluded_ids=()):
    """Verify ordered IDs, exhaustive pool coverage, and optional cross-split leakage.

    Caller provides IDs for the actual experimental unit and, where relevant,
    group identifiers or exact-sample fingerprints. Fingerprints must be derived
    independently of labels (e.g. original normalized input). Same-split group/
    content repeats are allowed. The optional explicit exclusions model a pre-
    declared decontamination procedure; validation/test membership and original
    test order must be frozen before selection. A stable row ID alone cannot
    detect duplicates or grouping leaks. No IDs, groups, or raw samples are returned.
    """
    names = ("train", "validation", "test")
    if set(splits) != set(names):
        raise ValueError("Expected train, validation and test")
    rows = {name: list(splits[name]) for name in names}
    seen = set()
    ownership = {}
    content_ownership = {}
    for name, ids in rows.items():
        if not ids or any(not isinstance(uid, str) or not uid for uid in ids):
            raise ValueError(f"Expected nonempty stable string IDs: {name}")
        if len(set(ids)) != len(ids) or seen.intersection(ids):
            raise ValueError("Duplicate or overlapping sample IDs")
        seen.update(ids)
        for uid in ids:
            if groups is not None:
                group = groups.get(uid)
                if not isinstance(group, str) or not group:
                    raise ValueError("Missing or invalid sample group")
                if ownership.setdefault(group, name) != name:
                    raise ValueError("Group leakage across partitions")
            if sample_sha256 is not None:
                content = sample_sha256.get(uid)
                if not isinstance(content, str) or not HEX64.fullmatch(content):
                    raise ValueError("Missing or invalid content SHA-256")
                if content_ownership.setdefault(content, name) != name:
                    raise ValueError("Exact input duplicate leakage across partitions")
    counts = {name: len(ids) for name, ids in rows.items()}
    if expected_counts is not None and counts != dict(expected_counts):
        raise ValueError("Unexpected split counts")
    excluded = list(excluded_ids)
    if len(set(excluded)) != len(excluded) or seen.intersection(excluded):
        raise ValueError("Exclusions must be unique and outside retained partitions")
    if pool_ids is not None:
        pool = list(pool_ids)
        if len(set(pool)) != len(pool) or set(pool) != set(rows["train"] + rows["validation"] + excluded):
            raise ValueError("Training pool membership changed or uncovered")
    elif excluded:
        raise ValueError("Explicit exclusions require original training pool IDs")
    if test_ids is not None and rows["test"] != list(test_ids):
        raise ValueError("Held-out membership or order changed")
    return {"counts": counts, "ordered_id_sha256": {name: json_digest(ids) for name, ids in rows.items()},
            "original_pool_verified": pool_ids is not None, "original_test_order_verified": test_ids is not None,
            "excluded_count": len(excluded), "excluded_ids_sha256": json_digest(excluded),
            "group_leakage_checked": groups is not None,
            "exact_content_leakage_checked": sample_sha256 is not None}


def make_run_receipt(*, case, mode, commit, seed, partition, metric_definitions,
                     lockfile, source=None, packages=("numpy", "scikit-learn"), registry=None):
    """Build provenance only; training and held-out metrics remain separate results."""
    registry = load_registry() if registry is None else registry
    if not isinstance(commit, str) or not HEX40.fullmatch(commit):
        raise ValueError("Exact source commit required")
    if type(seed) is not int or not isinstance(metric_definitions, Mapping) or not metric_definitions or any(
            not isinstance(v, str) or not v.strip() for v in metric_definitions.values()):
        raise ValueError("Explicit seed and metric semantics required")
    protocol = next((row["modes"].get(mode) for row in registry["cases"] if row["id"] == case), None)
    if protocol is None:
        raise ValueError("Unknown case or mode")
    if protocol["kind"] == "external":
        expected = registry["sources"][protocol["source"]]
        if (source is None or source.get("source_id") != protocol["source"]
                or source.get("source_sha256") != expected["sha256"]
                or any(source.get(key) != expected[key] for key in ("version", "url", "terms_url"))
                or type(source.get("bytes")) is not int or source["bytes"] <= 0
                or ("expected_bytes" in expected and source["bytes"] != expected["expected_bytes"])
                or source.get("local_use_acknowledged") is not True
                or source.get("redistribution_permitted_by_this_protocol") is not False):
            raise ValueError("Exact local external-source receipt required")
        if not partition.get("original_pool_verified") or not partition.get("original_test_order_verified"):
            raise ValueError("External case requires training pool and original test membership checks")
    elif protocol["kind"] == "optional_local":
        raise ValueError("Optional vectors require separate file-specific terms/hash receipt")
    elif source is not None:
        raise ValueError("Generated fixtures must not have external source receipts")
    counts = partition.get("counts")
    hashes = partition.get("ordered_id_sha256")
    if not isinstance(counts, Mapping) or not isinstance(hashes, Mapping) or set(counts) != {
            "train", "validation", "test"} or set(hashes) != set(counts) or any(
                type(n) is not int or n <= 0 for n in counts.values()) or any(
                not isinstance(v, str) or not HEX64.fullmatch(v) for v in hashes.values()):
        raise ValueError("Supply verified partition receipt")
    if protocol["kind"] == "external":
        if dict(counts) != protocol["counts"] or seed != protocol["seed"]:
            raise ValueError("External run split counts or seed do not match frozen protocol")
        if protocol.get("content_policy") == "exact_cross_partition_disjoint" and partition.get("exact_content_leakage_checked") is not True:
            raise ValueError("Frozen disjoint-content protocol requires exact fingerprint verification")
        source = {key: source[key] for key in ("source_id", "version", "url", "terms_url",
                  "local_use_acknowledged", "source_sha256", "bytes",
                  "redistribution_permitted_by_this_protocol")}
    partition = {key: partition[key] for key in (
        "counts", "ordered_id_sha256", "original_pool_verified", "original_test_order_verified",
        "excluded_count", "excluded_ids_sha256", "group_leakage_checked",
        "exact_content_leakage_checked")}
    return {"schema_version": 1, "case": case, "mode": mode, "source_commit": commit,
            "seed": seed, "source": source, "partition": partition,
            "metric_definitions": dict(metric_definitions),
            "environment": {"python": platform.python_version(), "platform": platform.platform(),
                            "requirements_sha256": sha256_file(lockfile),
                            "packages": {name: importlib.metadata.version(name) for name in packages}},
            "status": "provenance only; not a measured result"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    command = parser.add_subparsers(dest="command", required=True)
    command.add_parser("registry", help="Validate all curated metadata (offline)")
    check = command.add_parser("verify-source", help="Verify separately authorized local archive")
    check.add_argument("source_id")
    check.add_argument("path", type=Path)
    check.add_argument("--acknowledge-source-terms", action="store_true")
    args = parser.parse_args()
    if args.command == "registry":
        result = validate_registry(load_registry())
    else:
        result = verify_local_source(args.source_id, args.path, terms_ack=args.acknowledge_source_terms)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
