"""Offline, non-personal synthetic image classification tutorial.

There are no external images, pretrained weights or network calls. Shapes are
generated independently for each split from explicit seeds. This demonstrates
an image preprocessing and classification pipeline, not real-world vision
performance.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json

import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

LABELS = ("circle", "square", "cross")
IMAGE_SIZE = 32
SPLIT_CONFIG = {"train": (123, 360), "validation": (456, 120), "test": (789, 120)}
CANDIDATES = (0.1, 1.0, 10.0)


@dataclass(frozen=True)
class ShapeSplit:
    name: str
    seed: int
    images: np.ndarray
    labels: np.ndarray
    ids: tuple[str, ...]


def generate_split(name: str) -> ShapeSplit:
    """Create a balanced split with independent random size, position, noise."""
    seed, count = SPLIT_CONFIG[name]
    rng = np.random.default_rng(seed)
    labels = np.tile(np.arange(len(LABELS)), count // len(LABELS))
    rng.shuffle(labels)
    images = np.empty((count, IMAGE_SIZE, IMAGE_SIZE), dtype=np.float32)
    yy, xx = np.mgrid[:IMAGE_SIZE, :IMAGE_SIZE]

    for index, label in enumerate(labels):
        radius = int(rng.integers(5, 10))
        cy, cx = rng.integers(radius + 2, IMAGE_SIZE - radius - 2, size=2)
        dx, dy = np.abs(xx - cx), np.abs(yy - cy)
        if label == 0:
            shape = dx**2 + dy**2 <= radius**2
        elif label == 1:
            shape = (dx <= radius) & (dy <= radius)
        else:
            width = max(radius // 3, 1)
            shape = ((dx <= width) & (dy <= radius)) | ((dy <= width) & (dx <= radius))
        background = rng.uniform(0.06, 0.17)
        foreground = rng.uniform(0.72, 0.97)
        pixels = np.where(shape, foreground, background)
        images[index] = np.clip(pixels + rng.normal(0, 0.09, pixels.shape), 0, 1)
    return ShapeSplit(name, seed, images, labels, tuple(f"{name}:{i:04d}" for i in range(count)))


def pixel_features(images: np.ndarray) -> np.ndarray:
    """Simple interpretable translation-invariant geometric descriptors.

    The foreground threshold is fixed by the synthetic generator's
    contrast, not fitted on validation or test data.
    """
    if images.ndim != 3 or images.shape[1:] != (IMAGE_SIZE, IMAGE_SIZE):
        raise ValueError(f"Expected shape (N,{IMAGE_SIZE},{IMAGE_SIZE}), got {images.shape}")
    if not np.all(np.isfinite(images)) or np.any((images < 0) | (images > 1)):
        raise ValueError("Pixels must be finite and in [0,1]")
    features = []
    for image in images:
        mask = image >= 0.5
        row, col = np.where(mask)
        if not len(row):
            features.append([0.0] * 5)
            continue
        area = len(row)
        height = row.max() - row.min() + 1
        width = col.max() - col.min() + 1
        padded = np.pad(mask, 1)
        perimeter = np.count_nonzero(padded[:, 1:] != padded[:, :-1])
        perimeter += np.count_nonzero(padded[1:, :] != padded[:-1, :])
        features.append([
            area / IMAGE_SIZE**2,
            area / float(height * width),
            perimeter / np.sqrt(area),
            height / width,
            np.mean(image[mask]),
        ])
    return np.asarray(features, dtype=np.float64).reshape(-1, 5)


def verify_disjoint(splits: tuple[ShapeSplit, ...]) -> None:
    seen_ids, seen_pixels = set(), set()
    for split in splits:
        if len(set(split.ids)) != len(split.ids):
            raise ValueError("Duplicate sample IDs within split")
        for sample_id, img in zip(split.ids, split.images, strict=True):
            fingerprint = hashlib.sha256(img.tobytes()).hexdigest()
            if sample_id in seen_ids or fingerprint in seen_pixels:
                raise ValueError("Duplicate sample across splits")
            seen_ids.add(sample_id)
            seen_pixels.add(fingerprint)


def score(labels, predictions):
    return {
        "accuracy": float(accuracy_score(labels, predictions)),
        "macro_f1": float(f1_score(labels, predictions, average="macro", zero_division=0)),
        "confusion_matrix": confusion_matrix(labels, predictions, labels=np.arange(len(LABELS))).tolist(),
        "samples": len(labels),
    }


def run_experiment() -> dict:
    train, val, test = (generate_split(name) for name in SPLIT_CONFIG)
    verify_disjoint((train, val, test))
    x_train, x_val = pixel_features(train.images), pixel_features(val.images)

    baseline = DummyClassifier(strategy="most_frequent").fit(x_train, train.labels)
    candidates = []
    for c in CANDIDATES:
        model = make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=500, random_state=123))
        model.fit(x_train, train.labels)
        val_f1 = f1_score(val.labels, model.predict(x_val), average="macro", zero_division=0)
        candidates.append((float(val_f1), c, model))
    # Deterministic tie break favors stronger regularization / smaller C.
    val_f1, chosen_c, model = max(candidates, key=lambda x: (x[0], -x[1]))

    # Freeze all choices before evaluating the held-out split.
    x_test = pixel_features(test.images)
    return {
        "dataset": "generated-geometry-v1",
        "scope": "synthetic educational demonstration only",
        "labels": list(LABELS),
        "split_seeds": {split.name: split.seed for split in (train, val, test)},
        "split_counts": {split.name: len(split.labels) for split in (train, val, test)},
        "validation_candidates": [{"C": c, "macro_f1": f1} for f1, c, _ in candidates],
        "selected_C": chosen_c,
        "selected_validation_macro_f1": val_f1,
        "baseline_test": score(test.labels, baseline.predict(x_test)),
        "model_test": score(test.labels, model.predict(x_test)),
    }


if __name__ == "__main__":
    print(json.dumps(run_experiment(), indent=2))
