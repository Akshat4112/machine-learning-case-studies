"""Leakage guards and result manifests for independent learning experiments."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
from typing import Any

import numpy as np
from sklearn.datasets import make_regression
from sklearn.model_selection import train_test_split


def verify_disjoint_splits(splits: Mapping[str, Iterable[str | int]]) -> dict[str, int]:
    """Reject duplicate IDs within/across train, validation and test partitions."""
    expected = {"train", "validation", "test"}
    if set(splits) != expected:
        raise ValueError(f"Expected exactly {sorted(expected)}")
    seen: set[str | int] = set()
    counts: dict[str, int] = {}
    for name in ("train", "validation", "test"):
        ids = list(splits[name])
        unique = set(ids)
        if not ids:
            raise ValueError(f"Empty {name} partition")
        if len(unique) != len(ids):
            raise ValueError(f"Duplicate IDs within {name}")
        if seen.intersection(unique):
            raise ValueError(f"Overlapping IDs in {name}")
        seen.update(unique)
        counts[name] = len(ids)
    return counts


def seeded_split_ids(n_samples: int, *, seed: int = 42) -> dict[str, np.ndarray]:
    """Construct an 80/10/10-style split for a synthetic local fixture only.

    Never use this helper to replace published official corpus splits. The
    validation and test partitions are approximately 10% each (integer rounding).
    """
    if n_samples < 10:
        raise ValueError("At least 10 examples are required")
    indices = np.arange(n_samples)
    train, remaining = train_test_split(indices, test_size=0.2, random_state=seed)
    validation, test = train_test_split(remaining, test_size=0.5, random_state=seed)
    split = dict(train=train, validation=validation, test=test)
    verify_disjoint_splits(split)
    return split


def synthetic_regression_fixture(*, seed: int = 42) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    """Small network-free fixture; not a claim about real world performance."""
    x, y = make_regression(n_samples=80, n_features=4, noise=1.0, random_state=seed)
    return x, y, seeded_split_ids(len(x), seed=seed)


def sha256_file(path: str | Path) -> str:
    """Hash the actual local bytes; avoid putting restricted examples in manifests."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_run_manifest(
    *,
    commit: str,
    seed: int,
    dataset: Mapping[str, str],
    splits: Mapping[str, Iterable[str | int]],
    metric_definitions: Mapping[str, str],
    packages: Iterable[str] = ("numpy", "scikit-learn"),
) -> dict[str, Any]:
    """Describe a run's inputs and metric semantics, not an unexecuted result."""
    if len(commit) != 40 or any(c not in "0123456789abcdef" for c in commit):
        raise ValueError("commit must be an exact lowercase 40-digit Git SHA")
    for key in ("name", "source", "version", "license"):
        if not isinstance(dataset.get(key), str) or not dataset[key].strip():
            raise ValueError(f"Missing dataset {key}")
    if not metric_definitions or any(not v for v in metric_definitions.values()):
        raise ValueError("Provide explicit metric definitions")
    normalized = {name: list(ids) for name, ids in splits.items()}
    counts = verify_disjoint_splits(normalized)
    hashes = {
        name: hashlib.sha256(json.dumps(
            [int(value) if isinstance(value, np.integer) else value for value in ids], separators=(",", ":"), ensure_ascii=False
        ).encode("utf-8")).hexdigest()
        for name, ids in normalized.items()
    }
    return {
        "schema_version": 1,
        "commit": commit,
        "seed": seed,
        "dataset": dict(dataset),
        "split_counts": counts,
        "split_id_sha256": hashes,
        "metric_definitions": dict(metric_definitions),
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "packages": {name: importlib.metadata.version(name) for name in packages},
        },
    }
