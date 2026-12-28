"""Checksum-pinned CIFAR-10 binary ingestion and fixed-protocol CPU benchmark.

Research use only. No raw image, archive, weight, prediction, or checkpoint is
written by this module; the CLI emits only an aggregate JSON receipt. The
provider binary format avoids deserializing pickled dataset files.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import tarfile
import time
from pathlib import Path

import numpy as np
from sklearn import __version__ as sklearn_version
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split

from ml_case_studies.vision_studies import CIFAR_NAMES, SEED, _digest, build_minivggnet

SOURCE_URL = "https://www.cs.toronto.edu/~kriz/cifar-10-binary.tar.gz"
SOURCE_PROVIDER = "https://cave.cs.toronto.edu/kriz/cifar.html"
SOURCE_HASH_REFERENCE = "https://raw.githubusercontent.com/tensorflow/datasets/master/tensorflow_datasets/url_checksums/cifar10.txt"
ARCHIVE_SHA256 = "c4a38c50a1bc5f3a1c5537f2155ab9d68f9f25eb1ed8d9ddda3db29a59bca1dd"
ARCHIVE_MD5 = "c32a1d4ab5d03f1284b67883e8d87530"
ARCHIVE_BYTES = 170052171
PREFIX = "cifar-10-batches-bin/"
TRAIN_FILES = tuple(f"{PREFIX}data_batch_{i}.bin" for i in range(1, 6))
TEST_FILE = f"{PREFIX}test_batch.bin"
RECORD_BYTES = 3073
BATCH_RECORDS = 10000
ALLOWED_EPOCH_BUDGETS = (3, 40)
ROOT = Path(__file__).resolve().parents[1]


def file_sha256(path):
    with open(path, "rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def verify_archive(path):
    path = Path(path)
    if path.stat().st_size != ARCHIVE_BYTES or file_sha256(path) != ARCHIVE_SHA256:
        raise ValueError("CIFAR-10 archive does not match the pinned official binary release")
    return path


def parse_binary_records(raw, *, records=BATCH_RECORDS):
    """Parse only fixed-size label+RGB-plane records, with no executable format."""
    if len(raw) != records * RECORD_BYTES:
        raise ValueError("Invalid CIFAR binary batch size")
    matrix = np.frombuffer(raw, dtype=np.uint8).reshape(records, RECORD_BYTES)
    labels = matrix[:, 0].astype(np.int64)
    if np.any(labels > 9):
        raise ValueError("CIFAR label outside 0..9")
    images = np.ascontiguousarray(matrix[:, 1:].reshape(records, 3, 32, 32).transpose(0, 2, 3, 1))
    return images, labels


def _read_member(archive, name):
    member = archive.getmember(name)
    if not member.isfile() or member.size != BATCH_RECORDS * RECORD_BYTES:
        raise ValueError(f"Unexpected CIFAR binary member: {name}")
    file = archive.extractfile(member)
    if file is None:
        raise ValueError(f"Missing CIFAR binary member: {name}")
    with file:
        return parse_binary_records(file.read())


def load_binary_cifar10(path):
    """Read the exact official train and test splits; never extract to disk."""
    path = verify_archive(path)
    pool_x = np.empty((50000, 32, 32, 3), dtype=np.uint8)
    pool_y = np.empty(50000, dtype=np.int64)
    expected = set(TRAIN_FILES + (TEST_FILE,))
    with tarfile.open(path, "r:gz") as archive:
        members = archive.getmembers()
        names = [m.name for m in members]
        if len(names) != len(set(names)):
            raise ValueError("Duplicate archive member")
        if not expected.issubset(names):
            raise ValueError("Incomplete official CIFAR binary archive")
        for i, member in enumerate(TRAIN_FILES):
            x, y = _read_member(archive, member)
            pool_x[i * BATCH_RECORDS:(i + 1) * BATCH_RECORDS] = x
            pool_y[i * BATCH_RECORDS:(i + 1) * BATCH_RECORDS] = y
        test_x, test_y = _read_member(archive, TEST_FILE)
    if not np.array_equal(np.bincount(pool_y, minlength=10), np.full(10, 5000)):
        raise ValueError("Official CIFAR train class count mismatch")
    if not np.array_equal(np.bincount(test_y, minlength=10), np.full(10, 1000)):
        raise ValueError("Official CIFAR test class count mismatch")
    return (pool_x, pool_y), (test_x, test_y)


def split_ids(labels, seed=SEED):
    ids = np.arange(len(labels), dtype=np.int64)
    train, development = train_test_split(ids, test_size=0.2, random_state=seed, stratify=labels)
    if np.intersect1d(train, development).size or len(train) + len(development) != len(ids):
        raise RuntimeError("Training and validation split coverage mismatch")
    return train, development


def exact_pixel_overlap(pool_images, test_images, train_ids, dev_ids):
    """Count byte-identical images; do not mutate official split or inspect images."""
    train_hashes = {hashlib.sha256(pool_images[i].tobytes()).digest() for i in train_ids}
    dev_hashes = [hashlib.sha256(pool_images[i].tobytes()).digest() for i in dev_ids]
    test_hashes = [hashlib.sha256(x.tobytes()).digest() for x in test_images]
    development = train_hashes | set(dev_hashes)
    return {
        "validation_rows_matching_training_pixels": sum(x in train_hashes for x in dev_hashes),
        "test_rows_matching_training_pixels": sum(x in train_hashes for x in test_hashes),
        "test_rows_matching_official_training_pool_pixels": sum(x in development for x in test_hashes),
        "definition": "SHA-256 of exact raw uint8 RGB bytes; not a near-duplicate audit; official splits unchanged",
    }


def _dataset(tf, images, labels, batch_size, *, seed=None):
    """Keep the held arrays compact; perform the existing /255 scaling in batches."""
    ds = tf.data.Dataset.from_tensor_slices((images, labels))
    if seed is not None:
        ds = ds.shuffle(len(labels), seed=seed, reshuffle_each_iteration=True)
    opt = tf.data.Options()
    opt.threading.private_threadpool_size = 1
    opt.threading.max_intra_op_parallelism = 1
    opt.deterministic = True
    return ds.batch(batch_size).map(lambda x, y: (tf.cast(x, tf.float32) / 255.0, y)).with_options(opt)


def run_cifar_benchmark(archive, *, epoch_budget=3):
    """One seed; official training/validation, then one test inference pass.

    The budget is fixed before execution: either the bounded CPU study (3
    maximum epochs) or the extended notebook study (40 maximum epochs).
    Early stopping uses validation loss only. Neither mode compares budgets
    or tunes against test labels.
    """
    if epoch_budget not in ALLOWED_EPOCH_BUDGETS:
        raise ValueError("Choose the preregistered epoch budget 3 or 40")
    if os.environ.get("ML_CASE_CIFAR10_TERMS_ACK") != "yes":
        raise ValueError("Review CIFAR-10 terms before local research; see docs/cifar10-benchmark.md")
    os.environ.setdefault("KERAS_BACKEND", "tensorflow")
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
    import keras
    import tensorflow as tf
    if keras.backend.backend() != "tensorflow":
        raise ValueError("Use KERAS_BACKEND=tensorflow")
    keras.backend.clear_session()
    keras.utils.set_random_seed(SEED)
    tf.config.experimental.enable_op_determinism()
    start = time.perf_counter()
    (pool_x, pool_y), (test_x, test_y) = load_binary_cifar10(archive)
    train_ids, val_ids = split_ids(pool_y)
    assert len(train_ids) == 40000 and len(val_ids) == 10000 and len(test_y) == 10000
    source_sha, test_sha = _digest(pool_x, pool_y), _digest(test_x, test_y)
    # Exact pixel duplicates are a descriptive property of the official split;
    # neither train IDs nor model choice changes based on this audit.
    overlap = exact_pixel_overlap(pool_x, test_x, train_ids, val_ids)
    x_train, y_train = pool_x[train_ids], pool_y[train_ids]
    x_val, y_val = pool_x[val_ids], pool_y[val_ids]
    del pool_x, pool_y
    batch_size = 64
    model = build_minivggnet()
    training = _dataset(tf, x_train, y_train, batch_size, seed=SEED)
    validation = _dataset(tf, x_val, y_val, batch_size)
    # No test set argument to fit, callbacks or the selection function.
    selector = keras.callbacks.EarlyStopping(monitor="val_loss", mode="min", patience=3,
                                             restore_best_weights=True)
    training_start = time.perf_counter()
    history = model.fit(training, validation_data=validation, epochs=epoch_budget,
                        callbacks=[selector], verbose=2).history
    training_seconds = time.perf_counter() - training_start
    if not all(np.isfinite(values).all() for values in history.values()):
        raise RuntimeError("Nonfinite training/validation history")
    selected = int(np.argmin(history["val_loss"])) + 1
    # The checkpoint is selected before constructing test inputs. Bind it by
    # content hash, without saving any learned weights into Git.
    weights_sha = _digest(*model.get_weights())
    inference_start = time.perf_counter()
    scores = np.concatenate([np.asarray(model(tf.cast(test_x[i:i+batch_size], tf.float32) / 255.0,
                                             training=False))
                             for i in range(0, len(test_y), batch_size)])
    inference_seconds = time.perf_counter() - inference_start
    if scores.shape != (10000, 10) or not np.isfinite(scores).all():
        raise RuntimeError("Incomplete/nonfinite held-out scores")
    np.testing.assert_allclose(scores.sum(axis=1), 1.0, rtol=1e-5, atol=1e-5)
    predictions = scores.argmax(axis=1)
    majority = int(np.bincount(y_train, minlength=10).argmax())
    majority_predictions = np.full_like(test_y, majority)
    loss = -np.log(np.clip(scores[np.arange(len(test_y)), test_y], 1e-7, 1.0))
    confusion = confusion_matrix(test_y, predictions, labels=np.arange(10))
    if int(confusion.sum()) != 10000:
        raise RuntimeError("Held-out coverage mismatch")
    return {
        "case": "cifar10", "mode": "full", "evidence": "official full corpus, single predeclared seed and budget",
        "protocol": "bounded_cpu_3_epochs" if epoch_budget == 3 else "extended_40_epoch_budget",
        "source_url": SOURCE_URL, "source_provider": SOURCE_PROVIDER,
        "source_hash_reference": SOURCE_HASH_REFERENCE, "dataset_archive_sha256": ARCHIVE_SHA256,
        "source_sha256": source_sha, "heldout_sha256": test_sha,
        "train_ids_sha256": _digest(train_ids), "validation_ids_sha256": _digest(val_ids),
        "sample_counts": {"train": len(y_train), "validation": len(y_val), "heldout": len(test_y)},
        "class_counts": {name: np.bincount(values, minlength=10).tolist()
                         for name, values in (("train", y_train), ("validation", y_val), ("heldout", test_y))},
        "exact_pixel_overlap": overlap,
        "seed": SEED, "architecture": "minivggnet_bn", "parameter_count": model.count_params(),
        "max_epochs": epoch_budget, "epochs_run": len(history["loss"]), "batch_size": batch_size,
        "selected_epoch": selected, "selection_metric": "minimum validation loss",
        "selected_weights_sha256": weights_sha,
        "transform": "NHWC RGB uint8 -> float32 / 255; no fitted normalization or augmentation",
        "source_files_sha256": {file: file_sha256(ROOT / file) for file in (
            "ml_case_studies/cifar_benchmark.py", "ml_case_studies/vision_studies.py",
            "requirements/neural-py312-linux.txt")},
        "versions": {"python": platform.python_version(), "numpy": np.__version__, "sklearn": sklearn_version,
                     "keras": keras.__version__, "tensorflow": tf.__version__},
        "platform": {"machine": platform.machine(), "system": platform.system(),
                     "tensorflow_intraop": os.environ.get("TF_NUM_INTRAOP_THREADS"),
                     "tensorflow_interop": os.environ.get("TF_NUM_INTEROP_THREADS"),
                     "gpu_count": len(tf.config.list_physical_devices("GPU"))},
        "runtime_seconds": {"total": time.perf_counter() - start, "training": training_seconds,
                            "heldout_inference": inference_seconds},
        "history": {key: [float(x) for x in values] for key, values in history.items()},
        "heldout_metrics": {
            "accuracy": float(accuracy_score(test_y, predictions)),
            "macro_f1": float(f1_score(test_y, predictions, labels=np.arange(10), average="macro", zero_division=0)),
            "cross_entropy": float(loss.mean()),
            "majority_accuracy": float(accuracy_score(test_y, majority_predictions)),
            "majority_macro_f1": float(f1_score(test_y, majority_predictions, labels=np.arange(10), average="macro", zero_division=0)),
        },
        "class_report": classification_report(test_y, predictions, labels=np.arange(10),
                                               target_names=CIFAR_NAMES, output_dict=True, zero_division=0),
        "confusion": confusion.tolist(),
        "limitations": "One seed; fixed budget; no convergence/SOTA claim; original split exact duplicates audited only; no raw images, weights, or row-level outputs included.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--epochs", type=int, choices=ALLOWED_EPOCH_BUDGETS, default=3)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError("Refusing to overwrite an existing receipt")
    receipt = run_cifar_benchmark(args.archive, epoch_budget=args.epochs)
    # Exclusive creation; the receipt contains only finite aggregate metrics.
    with args.out.open("x", encoding="utf-8") as file:
        json.dump(receipt, file, indent=2, sort_keys=True, allow_nan=False)
        file.write("\n")


if __name__ == "__main__":
    main()
