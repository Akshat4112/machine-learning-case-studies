"""Research-only Keras Reuters benchmark with exact-content leakage guard."""
from __future__ import annotations

from collections import Counter
from dataclasses import replace
from hashlib import sha256
import json
import os

import numpy as np
from sklearn.model_selection import train_test_split

from ml_case_studies.evaluation import sha256_file, verify_disjoint_splits
from ml_case_studies.text import SEED, TextSplit, load_text_split

ARCHIVE_URL = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/reuters.npz"
ARCHIVE_SHA256 = "d6586e694ee56d7a4e65172e12b3e987c03096cb01eab99753921ef915959916"
LOADER_SEED = 113
TOKEN_LIMIT = 2 ** 31  # fixed in advance, not inferred from held-out token IDs
CLASSES = tuple(range(46))
QUALIFIED_COUNTS = {"train": 6762, "validation": 1759, "test": 2246}
QUALIFIED_SHA256 = {
    "train": "d0f158db80c2056e16849f9f2a64c4d0614c1ee8548e79785547a292fafc4e77",
    "validation": "74ce1e8cd51e09ee74d20c459c14ba58111a0cb5116c54778413d11a21bc280e",
    "test": "33c5ea5eea736405f671b1a547bbae847f0869b46f578eae9d03b1db67e13540",
}


def fingerprints(documents):
    """Hash the exact opaque token sequence, not a row ID or label."""
    return [sha256(json.dumps(doc, separators=(",", ":"), ensure_ascii=False).encode("utf-8")).hexdigest()
            for doc in documents]


def decontaminate(split: TextSplit):
    """Preserve every test row; remove exact-content matches from earlier folds.

    No held-out labels enter this filtering. Content hashes are used solely
    for a predeclared contamination exclusion, not feature fitting, parameter
    selection, or resplitting the test corpus.
    """
    partitions = ("train", "validation", "test")
    ids = {part: getattr(split, part + "_ids") for part in partitions}
    verify_disjoint_splits(ids)
    hashes = {part: fingerprints(getattr(split, part)) for part in partitions}
    unique = {part: set(hashes[part]) for part in partitions}
    before = {part: len(hashes[part]) for part in partitions}
    overlap = {f"{a}_{b}": len(unique[a] & unique[b])
               for a, b in (("train", "validation"), ("train", "test"), ("validation", "test"))}
    validate_keep = [i for i, h in enumerate(hashes["validation"]) if h not in unique["test"]]
    kept_validation = {hashes["validation"][i] for i in validate_keep}
    train_keep = [i for i, h in enumerate(hashes["train"])
                  if h not in unique["test"] and h not in kept_validation]
    updates = {}
    for part, keep in (("train", train_keep), ("validation", validate_keep)):
        updates[part] = [getattr(split, part)[i] for i in keep]
        updates[part + "_ids"] = [ids[part][i] for i in keep]
        updates["y_" + part] = np.asarray(getattr(split, "y_" + part))[keep]
    clean = replace(split, **updates)
    if set(map(int, np.unique(clean.y_train))) != set(split.classes):
        raise ValueError("decontamination removed an entire training class")
    after_hashes = {part: fingerprints(getattr(clean, part)) for part in partitions}
    after_unique = {part: set(after_hashes[part]) for part in partitions}
    remaining = {f"{a}_{b}": len(after_unique[a] & after_unique[b])
                 for a, b in (("train", "validation"), ("train", "test"), ("validation", "test"))}
    if any(remaining.values()):
        raise ValueError("cross-partition exact content overlap")
    after = {part: len(after_hashes[part]) for part in partitions}
    verify_disjoint_splits({part: getattr(clean, part + "_ids") for part in partitions})
    class_attrition = {
        part: {str(label): int(np.sum(getattr(split, "y_" + part) == label) -
                              np.sum(getattr(clean, "y_" + part) == label))
               for label in split.classes}
        for part in ("train", "validation")
    }
    report = {
        "policy": "keep packaged test intact; remove validation rows matching test, "
                  "then remove train rows matching retained validation or test; retain within-fold duplicates",
        "before": before, "after": after,
        "removed": {p: before[p] - after[p] for p in partitions},
        "cross_partition_unique_fingerprints_before": overlap,
        "cross_partition_unique_fingerprints_after": remaining,
        "within_partition_duplicate_rows_after": {
            p: after[p] - len(after_unique[p]) for p in partitions},
        "removed_by_label": class_attrition,
        "scope": "exact opaque token sequence only; not a near-duplicate detector",
    }
    return clean, report


def load_reuters_split(*, mode=None):
    """Load synthetic fixture by default; official archive only with explicit opt-in."""
    mode = mode or ("synthetic" if os.environ.get("ML_CASE_MODE") == "smoke"
                    else os.environ.get("ML_CASE_STUDIES_DATA", "synthetic"))
    if mode == "synthetic":
        split = load_text_split("reuters", mode="synthetic")
        clean, audit = decontaminate(split)
        return clean, {"synthetic": True, "decontamination": audit}
    if mode != "keras":
        raise ValueError("ML_CASE_STUDIES_DATA must be synthetic or keras")
    if os.environ.get("ML_CASE_STUDIES_DATA_APPROVED") != "1":
        raise ValueError("Review dataset access/usage terms and set ML_CASE_STUDIES_DATA_APPROVED=1 explicitly")
    import keras
    from keras.datasets import reuters
    archive = keras.utils.get_file("reuters.npz", origin=ARCHIVE_URL, file_hash=ARCHIVE_SHA256,
                                   hash_algorithm="sha256")
    archive_digest = sha256_file(archive)
    if archive_digest != ARCHIVE_SHA256:
        raise ValueError("unexpected Reuters archive byte identity")
    (raw_train, y_train), (raw_test, y_test) = reuters.load_data(
        num_words=TOKEN_LIMIT, seed=LOADER_SEED, test_split=0.2,
        skip_top=0, maxlen=None, start_char=1, oov_char=2, index_from=3)
    y_train, y_test = np.asarray(y_train), np.asarray(y_test)
    if (len(raw_train), len(raw_test)) != (8982, 2246):
        raise ValueError("unexpected packaged Reuters split counts")
    if set(map(int, np.unique(y_train))) != set(CLASSES) or set(map(int, np.unique(y_test))) != set(CLASSES):
        raise ValueError("unexpected packaged Reuters label map")
    def opaque(sequences):
        return [[f"id_{int(token)}" for token in seq if int(token) not in {0, 1, 2}]
                for seq in sequences]
    train, test = opaque(raw_train), opaque(raw_test)
    train_indices, val_indices = train_test_split(
        np.arange(len(train)), test_size=0.2, random_state=SEED, stratify=y_train)
    split = TextSplit(
        [train[i] for i in train_indices], [train[i] for i in val_indices], test,
        y_train[train_indices], y_train[val_indices], y_test,
        [f"source-train:{i}" for i in train_indices], [f"source-train:{i}" for i in val_indices],
        [f"source-test:{i}" for i in range(len(test))],
        list(CLASSES), "Keras 3.6.0 packaged Reuters corpus, seed113 random split, exact-content decontaminated",
        False, SEED)
    if keras.__version__ != "3.6.0":
        raise ValueError("real Reuters benchmark requires pinned Keras 3.6.0")
    clean, audit = decontaminate(split)
    if audit["after"] != QUALIFIED_COUNTS or clean.summary()["sha256"] != QUALIFIED_SHA256:
        raise ValueError("qualified Reuters split fingerprint or count differs from frozen preflight")
    if set(map(int, np.unique(clean.y_validation))) != set(CLASSES):
        raise ValueError("qualified Reuters validation class map changed")
    return clean, {
        "synthetic": False, "archive_url": ARCHIVE_URL, "archive_sha256": archive_digest,
        "keras_version": keras.__version__, "loader_seed": LOADER_SEED, "num_words": TOKEN_LIMIT,
        "source_training_pool": len(raw_train), "source_test": len(raw_test),
        "loader_split_policy": "Keras seeded random 80% train, 20% test (not original ModApte)",
        "decontamination": audit,
    }


def aggregate_only(results):
    """Do not publish individual source IDs or per-document predictions."""
    cleaned = {}
    for model, record in results.items():
        cleaned[model] = dict(record)
        for part in ("validation", "held_out"):
            metrics = {k: v for k, v in record[part].items() if k != "example_errors"}
            labels = list(map(int, metrics["support"]))
            cm = np.asarray(metrics["confusion_matrix"], dtype=np.int64)
            if cm.shape != (len(labels), len(labels)) or int(cm.sum()) != metrics["n"]:
                raise ValueError("confusion matrix does not match scored support")
            if list(cm.sum(axis=1)) != [metrics["support"][str(l)] for l in labels]:
                raise ValueError("confusion matrix rows do not match report support")
            metrics["top_confused_label_pairs"] = [
                {"true_label": labels[i], "predicted_label": labels[j], "count": n}
                for n, i, j in sorted(
                    ((int(cm[i, j]), i, j) for i in range(len(labels)) for j in range(len(labels))
                     if i != j and cm[i, j]), key=lambda x: (-x[0], x[1], x[2]))[:10]]
            metrics["per_class_recall"] = {
                str(label): (float(cm[i, i] / cm[i].sum()) if cm[i].sum() else None)
                for i, label in enumerate(labels)}
            cleaned[model][part] = metrics
    return cleaned
