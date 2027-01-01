"""Emit candidate-bound aggregate evidence for two generated core experiments.

No external data, model weights, raw predictions, source archives or release
approval are emitted. Run only from a clean checkout in the canonical core
environment installed with --require-hashes.
"""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import re
import subprocess
import time

import numpy as np

from .regression_study import run_regression
from .rnn import forward

ROOT = Path(__file__).resolve().parents[1]
LOCK = "requirements/core-py312-linux.txt"
SOURCES = (
    "ml_case_studies/release_core_receipt.py",
    "ml_case_studies/rnn.py",
    "ml_case_studies/regression_study.py",
    "09. NumPy Implementation of Recurrent Neural Network Forward Pass.ipynb",
    "03. Boston House Price Prediction.ipynb",
)
REQUIRED = {"numpy", "scipy", "scikit-learn", "joblib", "threadpoolctl"}


def parse_pins(text):
    """Read unconditional version declarations in the generated core lock."""
    pins = {}
    for line in text.splitlines():
        if not line.strip() or line.lstrip().startswith("#") or line[0].isspace():
            continue
        match = re.fullmatch(r"([a-z0-9._-]+)==([0-9A-Za-z.+_-]+)\s*\\?", line)
        if not match:
            raise ValueError("Unexpected core lock declaration")
        name = re.sub(r"[-_.]+", "-", match[1]).lower()
        if name in pins:
            raise ValueError("Duplicate core lock pin")
        pins[name] = match[2]
    if not REQUIRED <= pins.keys():
        raise ValueError("Missing essential core lock pins")
    return pins


def verify_pins(pins, version=importlib.metadata.version):
    """Fail closed on any missing or mismatched version (not wheel provenance)."""
    discrepancies = []
    for name, expected in sorted(pins.items()):
        try:
            actual = version(name)
        except importlib.metadata.PackageNotFoundError:
            actual = "missing"
        if actual != expected:
            discrepancies.append(f"{name}: expected {expected}, found {actual}")
    if discrepancies:
        raise ValueError("Core lock mismatch: " + "; ".join(discrepancies))


def rnn_experiment(seed=42):
    """Independent scalar oracle for the same generated recurrence as notebook 09."""
    rng = np.random.default_rng(seed)
    batch, steps, features, hidden = 2, 4, 3, 2
    x = rng.normal(size=(batch, steps, features))
    w = rng.normal(size=(hidden, features))
    u = rng.normal(size=(hidden, hidden))
    b = rng.normal(size=(hidden,))
    h0 = rng.normal(size=(batch, hidden))
    states, last = forward(x, w, u, b, h0)
    reference = np.empty((batch, steps, hidden), dtype=np.float64)
    for sample in range(batch):
        h = h0[sample].copy()
        for step in range(steps):
            h = np.array([
                np.tanh(sum(w[i, j] * x[sample, step, j] for j in range(features))
                        + sum(u[i, j] * h[j] for j in range(hidden)) + b[i])
                for i in range(hidden)
            ])
            reference[sample, step] = h
    np.testing.assert_allclose(states, reference, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(last, reference[:, -1], rtol=1e-12, atol=1e-12)
    return {
        "seed": seed,
        "mode": "generated functional oracle, no training or task accuracy",
        "input_shape": list(x.shape),
        "state_shape": list(states.shape),
        "final_state_shape": list(last.shape),
        "max_absolute_state_error": float(np.max(np.abs(states - reference))),
        "max_absolute_final_error": float(np.max(np.abs(last - reference[:, -1]))),
        "relative_tolerance": 1e-12,
        "absolute_tolerance": 1e-12,
    }


def core_experiments():
    start = time.perf_counter()
    rnn = rnn_experiment()
    rnn["elapsed_seconds"] = time.perf_counter() - start
    start = time.perf_counter()
    result = run_regression(seed=42)
    regression = result.manifest.copy()
    regression["elapsed_seconds"] = time.perf_counter() - start
    if regression["sample_counts"] != {"development": 640, "heldout": 160}:
        raise ValueError("Unexpected generated regression split")
    if not np.all(np.isfinite(result.prediction)):
        raise ValueError("Nonfinite regression predictions")
    return {"numpy_rnn": rnn, "synthetic_regression": regression}


def git(*args):
    return subprocess.check_output(["git", "-C", str(ROOT), *args], text=True).strip()


def build_receipt():
    if (platform.system(), platform.machine(), platform.python_implementation(),
            platform.python_version_tuple()[:2]) != ("Linux", "x86_64", "CPython", ("3", "12")):
        raise ValueError("Canonical core receipt requires Linux x86_64 CPython 3.12")
    head = git("rev-parse", "HEAD")
    if Path(git("rev-parse", "--show-toplevel")).resolve() != ROOT:
        raise ValueError("Run from the actual checked-out project")
    if git("status", "--porcelain", "--untracked-files=no"):
        raise ValueError("Canonical core receipt requires no tracked checkout changes")
    lock = (ROOT / LOCK).read_bytes()
    pins = parse_pins(lock.decode("utf-8"))
    verify_pins(pins)
    evidence = {
        "schema_version": 1,
        "candidate_commit": head,
        "command": "python -m ml_case_studies.release_core_receipt",
        "platform": {"python": platform.python_version(), "system": platform.system(),
                     "machine": platform.machine()},
        "lock": {"path": LOCK, "sha256": hashlib.sha256(lock).hexdigest(),
                 "verified_version_count": len(pins),
                 "numeric_versions": {name: pins[name] for name in sorted(REQUIRED)}},
        "source_sha256": {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
                          for name in SOURCES},
        "cases": core_experiments(),
        "limitations": ("Version metadata checked; use accompanied hash-locked install, pip check "
                        "and hosted notebook smoke logs. Generated studies only; not a full release "
                        "receipt, external benchmark, data-rights clearance, or publication approval."),
    }
    if git("rev-parse", "HEAD") != head or git("status", "--porcelain", "--untracked-files=no"):
        raise ValueError("Checkout changed during execution")
    return evidence


def main():
    print(json.dumps(build_receipt(), indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
