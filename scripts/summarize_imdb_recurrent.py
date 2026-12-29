#!/usr/bin/env python3
"""Verify completed local IMDB recurrent receipts and emit an aggregate-only report.

Read only the caller's run metadata and selected weight bytes for hashing; this
does not load a model, acquire data, score a test set, train, or approve release.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import re

ARCHITECTURES = ("SimpleRNN", "LSTM")
HISTORY_KEYS = ("accuracy", "val_accuracy", "loss", "val_loss")
REAL_ARCHIVE_SHA256 = "69664113be75683a8fe16e3ed0ab59fda8886cb3cd7ada244f7d9544e4676b9f"
HEX = re.compile(r"[0-9a-f]{64}")
REAL_COUNTS = {"train": {"0": 9900, "1": 9964},
               "validation": {"0": 2483, "1": 2499},
               "test": {"0": 12500, "1": 12500}}
REAL_SPLIT_SHA256 = {"train": "a3fd40624573a4792ff2d50d5855e107e569b669ac03bfe6be58dc22aec9aaeb",
                  "validation": "ea6a5612e31ef7b227ab0e40a4926efc3649de93017d521414398394dfb2112e",
                  "test": "9ccada528985303a6d3b6b81f47557689d4c023ed61dbc35beb1144d90c459c4"}


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path):
    with Path(path).open(encoding="utf-8") as stream:
        result = json.load(stream)
    if not isinstance(result, dict):
        raise ValueError("receipt must be a JSON object")
    return result


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha_value(value):
    return isinstance(value, str) and HEX.fullmatch(value) is not None


def number(value, *, upper=None):
    return (type(value) in (float, int) and math.isfinite(value) and value >= 0
            and (upper is None or value <= upper))


def counts(value):
    require(isinstance(value, dict) and set(value) == {"0", "1"}
            and all(type(n) is int and n > 0 for n in value.values()),
            "expected complete binary class support")
    return {key: value[key] for key in ("0", "1")}


def expected_config(mode):
    # This documents the already frozen run protocol, not a new experiment.
    return {"seed": 42, "epochs": 2 if mode == "synthetic" else 5,
            "max_length": 40 if mode == "synthetic" else 300, "max_words": 4000,
            "batch_size": 16, "embedding_width": 8, "hidden_width": 8,
            "optimizer": "adam", "loss": "binary_crossentropy", "threshold": .5,
            "selection": "minimum validation loss", "architectures": list(ARCHITECTURES)}


def verify_metrics(metrics, support):
    matrix = metrics["confusion_matrix"]
    require(isinstance(matrix, list) and len(matrix) == 2 and all(
        isinstance(row, list) and len(row) == 2 and all(type(x) is int and x >= 0 for x in row)
        for row in matrix), "invalid binary confusion matrix")
    row_counts = [sum(row) for row in matrix]
    n = sum(row_counts)
    require(row_counts == list(support.values()) and metrics["support"] == support
            and type(metrics["n"]) is int and metrics["n"] == n, "test support mismatch")
    f1 = [2 * matrix[i][i] / (row_counts[i] + sum(row[i] for row in matrix))
          for i in range(2)]
    expected = {"accuracy": (matrix[0][0] + matrix[1][1]) / n,
                "macro_f1": sum(f1) / 2,
                "weighted_f1": sum(row_counts[i] * f1[i] for i in range(2)) / n}
    for key, value in expected.items():
        require(number(metrics.get(key), upper=1) and math.isclose(
            metrics[key], value, rel_tol=1e-10, abs_tol=1e-12), f"confusion-derived {key} mismatch")
    # Explicit allowlist prevents local error IDs/records from entering output.
    return {"n": n, "support": support, "confusion_matrix": matrix, **expected}


def verify_checkout(checkout, hashes, packages, python):
    """Bind the allowlisted receipt source files and versions to a local checkout.

    Compare contents, not a branch name; an installed package or its wheel may
    not be the same as the recorded dependency. This check compares only the
    reported package versions against the exact lock, not the live environment.
    """
    checkout = Path(checkout).resolve(strict=True)
    require(checkout.is_dir(), "checkout must be a directory")
    lock_path = f"requirements/neural-py3{python.split('.')[1]}-linux.txt"
    lock_text = None
    for path, digest in hashes.items():
        local = (checkout / path).resolve(strict=True)
        require(local.is_relative_to(checkout) and local.is_file(),
                "invalid checkout source path")
        source_bytes = local.read_bytes()
        require(hashlib.sha256(source_bytes).hexdigest() == digest,
                "checkout source or lock digest mismatch")
        if path == lock_path:
            lock_text = source_bytes.decode("utf-8")
    require(lock_text is not None, "lock missing from receipt source hashes")
    pins = {}
    for line in lock_text.splitlines():
        # uv declares each pinned distribution on its own unindented line,
        # followed by whitespace, continuation, and indented wheel hashes.
        match = re.fullmatch(r"([a-z0-9._-]+)==([0-9A-Za-z.+_-]+)\s*\\?", line)
        if match:
            name = re.sub(r"[-_.]+", "-", match[1]).lower()
            if name in packages:
                require(name not in pins, "duplicate tracked package pin")
                pins[name] = match[2]
    require(pins == packages, "receipt package versions differ from checkout lock")


def summarize(root, mode, *, checkout=None):
    require(mode in ("synthetic", "keras"), "unsupported mode")
    root = Path(root)
    plan_path = root / "protocol.json"
    plan = read_json(plan_path)
    plan_hash = file_sha256(plan_path)
    params = expected_config(mode)
    require(plan["mode"] == mode and plan["config"] == params, "mode or frozen config mismatch")
    split = plan["split"]
    require(split["synthetic"] is (mode == "synthetic") and split["split_seed"] == 42,
            "split mode or seed mismatch")
    split_counts = {k: counts(split["counts"][k]) for k in ("train", "validation", "test")}
    split_hashes = {k: split["sha256"][k] for k in split_counts}
    require(all(sha_value(x) for x in split_hashes.values()) and sha_value(plan["vocabulary_sha256"]),
            "invalid split or vocabulary fingerprint")
    hashes = plan["source_sha256"]
    python = plan["python"]
    require(isinstance(python, str) and re.fullmatch(r"3\.(11|12)\.\d+", python),
            "unsupported Python version")
    required_paths = {"scripts/run_imdb_recurrent.py", "ml_case_studies/imdb_benchmark.py",
                      "ml_case_studies/text.py", "ml_case_studies/evaluation.py",
                      f"requirements/neural-py3{python.split('.')[1]}-linux.txt"}
    require(isinstance(hashes, dict) and set(hashes) == required_paths
            and all(sha_value(x) for x in hashes.values()), "invalid source receipt")
    source = plan["source"]
    if mode == "keras":
        require(source.get("sha256") == REAL_ARCHIVE_SHA256 and split_counts == REAL_COUNTS
                and split_hashes == REAL_SPLIT_SHA256,
                "official screened source/counts/split fingerprint mismatch")
        pairs = source["exact_encoded_content_overlap"]["cross_partition"]
        require(set(pairs) == {"train/validation", "train/test", "validation/test"}
                and all(type(x["shared_unique_sequences"]) is int
                        and x["shared_unique_sequences"] == 0 for x in pairs.values()),
                "real receipt must establish exact-sequence screening")
    packages = plan["packages"]
    package_names = ("numpy", "scikit-learn", "scipy", "keras", "tensorflow-cpu")
    require(isinstance(packages, dict) and set(packages) == set(package_names)
            and all(isinstance(v, str) and re.fullmatch(r"[0-9A-Za-z.+_-]+", v) for v in packages.values()),
            "invalid package versions")
    if checkout is not None:
        verify_checkout(checkout, hashes, packages, python)
    gate_path = root / "heldout-gate.json"
    gate = read_json(gate_path)
    gate_hash = file_sha256(gate_path)
    expected_gate = {"protocol_sha256": plan_hash,
                     "training_receipts_sha256": {name: file_sha256(root / name / "training.json")
                                                  for name in ARCHITECTURES}}
    require(gate == expected_gate, "held-out gate mismatch")
    reports = {}
    for name in ARCHITECTURES:
        directory = root / name
        train = read_json(directory / "training.json")
        require(train["architecture"] == name and train["protocol_sha256"] == plan_hash,
                "architecture or protocol mismatch")
        require(sha_value(train["weights_sha256"]) and
                file_sha256(directory / "selected.weights.h5") == train["weights_sha256"],
                "checkpoint bytes mismatch")
        history = {}
        for key in HISTORY_KEYS:
            values = train["history"][key]
            require(isinstance(values, list) and len(values) == params["epochs"]
                    and all(number(v, upper=1 if "accuracy" in key else None) for v in values),
                    "incomplete or invalid model history")
            history[key] = values
        chosen = min(range(params["epochs"]), key=history["val_loss"].__getitem__) + 1
        require(type(train["selected_epoch"]) is int and train["selected_epoch"] == chosen,
                "checkpoint selection mismatch")
        require(type(train["parameter_count"]) is int and train["parameter_count"] > 0
                and number(train["fit_seconds"]), "invalid training statistics")
        test = read_json(directory / "test.json")
        require(test["architecture"] == name and test["heldout_gate_sha256"] == gate_hash
                and number(test["evaluation_seconds"]), "invalid held-out receipt binding or runtime")
        reports[name] = {
            "selected_epoch": chosen, "parameter_count": train["parameter_count"],
            "history": history, "fit_seconds": train["fit_seconds"],
            "evaluation_seconds": test["evaluation_seconds"],
            "weights_sha256": train["weights_sha256"],
            "test_receipt_sha256": file_sha256(directory / "test.json"),
            "held_out": verify_metrics(test["held_out"], split_counts["test"]),
        }
    return {
        "schema_version": 1, "kind": "synthetic_fixture" if mode == "synthetic" else "screened_imdb",
        "status": "verified_local_receipt_consistency_only", "config": params,
        "protocol_sha256": plan_hash, "heldout_gate_sha256": gate_hash,
        "split_counts": split_counts, "split_sha256": split_hashes,
        "source_archive_sha256": REAL_ARCHIVE_SHA256 if mode == "keras" else None,
        "source_sha256": hashes, "vocabulary_sha256": plan["vocabulary_sha256"],
        "python": python, "packages": packages, "models": reports,
        "checkout_binding": ("local_source_and_lock_match" if checkout is not None
                             else "not_checked"),
        "metric_definitions": {"accuracy": "sum diagonal / total",
                               "macro_f1": "unweighted mean of per-class F1",
                               "weighted_f1": "mean per-class F1 weighted by support"},
        "limitation": "Checks receipt consistency and hashes only; not independent rerun, source authenticity, statistical superiority, data rights, or release approval.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="private run directory")
    parser.add_argument("--mode", choices=("keras", "synthetic"), default="keras")
    parser.add_argument("--checkout", type=Path,
                        help="also verify allowlisted source bytes and reported lock versions")
    args = parser.parse_args()
    try:
        report = summarize(args.root, args.mode, checkout=args.checkout)
    except (OSError, KeyError, TypeError, ValueError, OverflowError, RuntimeError):
        # Do not expose private paths, raw receipt fields, or data IDs in errors.
        parser.exit(2, "Incomplete or inconsistent recurrent receipts; no report emitted.\n")
    print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
