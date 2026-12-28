"""Pin the official IMDB research artifact and record reproducible run provenance."""
from __future__ import annotations

import hashlib
import importlib.metadata
import os
import platform
from pathlib import Path
import subprocess
import time
from collections import Counter

from ml_case_studies.evaluation import sha256_file, verify_disjoint_splits
from ml_case_studies.text import load_text_split

IMDB_URL = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/imdb.npz"
IMDB_SHA256 = "69664113be75683a8fe16e3ed0ab59fda8886cb3cd7ada244f7d9544e4676b9f"
IMDB_SOURCE = "https://ai.stanford.edu/~amaas/data/sentiment/"
KERAS_VERSION = "3.6.0"
ROOT = Path(__file__).resolve().parents[1]


def verify_archive(path):
    """Never deserialize a corpus archive unless its trusted bytes match."""
    digest = sha256_file(path)
    if digest != IMDB_SHA256:
        raise ValueError("Pinned IMDB archive SHA-256 mismatch")
    return digest


def exact_content_overlap(split):
    """Count equal encoded token sequences; never return content or row IDs."""
    def fingerprint(document):
        digest = hashlib.sha256()
        for token in document:
            digest.update(token.encode("utf-8") + b"\x00")
        return digest.digest()
    partitions = {key: Counter(map(fingerprint, getattr(split, key)))
                  for key in ("train", "validation", "test")}
    result = {key: len(getattr(split, key)) - len(freq)
              for key, freq in partitions.items()}
    pairs = {}
    for first, second in (("train", "validation"), ("train", "test"), ("validation", "test")):
        shared = partitions[first].keys() & partitions[second].keys()
        pairs[f"{first}/{second}"] = {
            "shared_unique_sequences": len(shared),
            "first_rows": sum(partitions[first][h] for h in shared),
            "second_rows": sum(partitions[second][h] for h in shared),
        }
    return {"within_partition_duplicate_rows": result, "cross_partition": pairs}


def load_verified_imdb():
    """Use an explicit research-only opt-in for the pinned Keras distribution."""
    mode = ("synthetic" if os.environ.get("ML_CASE_MODE") == "smoke"
            else os.environ.get("ML_CASE_STUDIES_DATA", "synthetic"))
    if mode == "keras":
        if os.environ.get("ML_CASE_STUDIES_DATA_APPROVED") != "1":
            raise ValueError("Review dataset access/usage terms and opt in explicitly")
        if importlib.metadata.version("keras") != KERAS_VERSION:
            raise ValueError("Use the pinned Keras 3.6.0 benchmark environment")
        from keras.utils import get_file
        archive = get_file(fname="imdb.npz", origin=IMDB_URL, file_hash=IMDB_SHA256,
                           hash_algorithm="sha256")
        digest = verify_archive(archive)
        source = {"url": IMDB_URL, "sha256": digest, "keras": KERAS_VERSION,
                  "original_provider": IMDB_SOURCE, "use": "research only; no dataset rehosting",
                  "citation": "Maas et al. (2011), Learning Word Vectors for Sentiment Analysis",
                  "loader_seed": 113, "fixed_num_words": 2**31}
    else:
        source = {"use": "original synthetic fixture; no external data"}
    split = load_text_split("imdb", mode=mode)
    counts = verify_disjoint_splits({key: getattr(split, key + "_ids") for key in
                                      ("train", "validation", "test")})
    if mode == "keras":
        verify_archive(archive)
        if counts != {"train": 20000, "validation": 5000, "test": 25000}:
            raise ValueError("Unexpected official IMDB split counts")
        if split.classes != [0, 1] or split.synthetic:
            raise ValueError("Unexpected IMDB labels or source mode")
    source["document_counts"] = counts
    source["exact_encoded_content_overlap"] = exact_content_overlap(split)
    return split, source


def run_provenance(source, *, elapsed_seconds, benchmark):
    """Record source and requirements SHA values, even from a detached checkout."""
    notebooks = ["01. Movie review sentiment analysis.ipynb", "10. Recurrent Neural Networks in Keras.ipynb"]
    paths = ["ml_case_studies/text.py", "ml_case_studies/imdb_benchmark.py", *notebooks,
             "ml_case_studies/evaluation.py", "scripts/run_notebooks.py"]
    lock_path = f"requirements/neural-py3{platform.python_version_tuple()[1]}-linux.txt"
    if (ROOT / lock_path).is_file():
        paths.append(lock_path)
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        commit = None
    packages = {}
    for name in ("numpy", "scikit-learn", "scipy", "keras", "tensorflow-cpu", "matplotlib", "threadpoolctl", "joblib", "nbclient"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            pass
    return {"source": source, "commit": commit, "file_sha256": {p: sha256_file(ROOT / p) for p in paths},
            "environment": {"python": platform.python_version(), "platform": platform.platform(),
                            "logical_cpus": os.cpu_count(), "packages": packages,
                            "thread_settings": {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "TF_NUM_INTRAOP_THREADS", "TF_NUM_INTEROP_THREADS", "CUDA_VISIBLE_DEVICES")}},
            "benchmark": benchmark, "elapsed_seconds": round(elapsed_seconds, 3),
            "metric_definitions": {"accuracy": "correct / total", "macro_f1": "unweighted mean of per-class F1 (zero_division=0)",
                                   "weighted_f1": "class-support weighted mean of per-class F1 (zero_division=0)",
                                   "confusion_matrix": "rows true, columns predicted; labels [0,1]"}}
