"""Reproducible MNIST/CIFAR-10 experiments with offline synthetic smoke mode.

Keras/TensorFlow is imported only inside model/training functions so split and
normalization checks can execute in the lightweight core environment.
"""
from __future__ import annotations

import hashlib
import os
import platform
import time
from dataclasses import dataclass

import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split

SEED = 42
CLASS_COUNT = 10
CIFAR_NAMES = ("airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck")
SHAPES = {"mnist": (28, 28, 1), "cifar10": (32, 32, 3)}


def _digest(*arrays):
    sha = hashlib.sha256()
    for arr in arrays:
        arr = np.ascontiguousarray(arr)
        sha.update(str(arr.dtype).encode())
        sha.update(str(arr.shape).encode())
        sha.update(memoryview(arr).cast("B"))
    return sha.hexdigest()


def synthetic_images(case, seed=SEED, *, per_class=12):
    """Distinct generated patterns, not MNIST digits or CIFAR images."""
    shape = SHAPES[case]
    rng = np.random.default_rng(seed)
    labels = np.repeat(np.arange(CLASS_COUNT), per_class)
    images = rng.integers(0, 25, size=(len(labels), *shape), dtype=np.uint8)
    for i, label in enumerate(labels):
        row = 2 + (int(label) // 5) * 12
        col = 2 + (int(label) % 5) * 5
        images[i, row:row+6, col:col+4, :] = 160 + int(label) * 8
    order = rng.permutation(len(labels))
    return images[order], labels[order]


def normalize_images(images, case):
    """Constant 0..255 scaling (no fitted statistics), explicit channels-last."""
    x = np.asarray(images)
    shape = SHAPES[case]
    if case == "mnist" and x.ndim == 3:
        x = x[..., None]
    if x.ndim != 4 or x.shape[1:] != shape or x.dtype != np.uint8:
        raise ValueError(f"Expected uint8 (N, {shape}) array, got {x.shape}, {x.dtype}")
    return x.astype(np.float32) / 255.0


def labels_1d(labels):
    y = np.asarray(labels)
    if y.ndim == 2 and y.shape[1] == 1:
        y = y[:, 0]
    if y.ndim != 1 or not np.issubdtype(y.dtype, np.integer) or not len(y) or np.any((y < 0) | (y >= CLASS_COUNT)):
        raise ValueError("Expected nonempty integer class labels in 0..9")
    return y.astype(np.int64)


@dataclass
class VisionData:
    x_train: np.ndarray
    y_train: np.ndarray
    x_validation: np.ndarray
    y_validation: np.ndarray
    x_test: np.ndarray
    y_test: np.ndarray
    train_ids: np.ndarray
    validation_ids: np.ndarray
    source_sha256: str
    test_sha256: str


def prepare_split(case, train, heldout, *, seed=SEED, validation_fraction=0.2):
    """Only the official training pool is split; held-out order is retained."""
    x_pool, y_pool = train
    x_test_raw, y_test_raw = heldout
    y_pool = labels_1d(y_pool)
    y_test = labels_1d(y_test_raw)
    if len(x_pool) != len(y_pool) or len(x_test_raw) != len(y_test):
        raise ValueError("Image/label length mismatch")
    train_ids, val_ids = train_test_split(np.arange(len(y_pool)), test_size=validation_fraction,
                                           random_state=seed, stratify=y_pool)
    # Only normalize selected train/validation portions to avoid duplicating a
    # float32 copy of the complete CIFAR training pool.
    return VisionData(normalize_images(x_pool[train_ids], case), y_pool[train_ids],
                      normalize_images(x_pool[val_ids], case), y_pool[val_ids],
                      normalize_images(x_test_raw, case), y_test, train_ids, val_ids,
                      _digest(x_pool, y_pool), _digest(x_test_raw, y_test))


def load_vision_data(case, mode="smoke", seed=SEED):
    """Full data is opt-in. Never silently replace a failed benchmark by smoke."""
    if mode == "smoke":
        train = synthetic_images(case, seed, per_class=12)
        heldout = synthetic_images(case, seed + 1, per_class=4)
    elif mode == "full":
        import keras
        if case == "mnist":
            train, heldout = keras.datasets.mnist.load_data()
        elif case == "cifar10":
            if os.environ.get("ML_CASE_CIFAR10_TERMS_ACK") != "yes":
                raise ValueError("Review CIFAR-10 data terms/provenance before full mode; see docs/vision-regression.md")
            train, heldout = keras.datasets.cifar10.load_data()
        else:
            raise ValueError(f"Unknown vision case {case!r}")
    else:
        raise ValueError("ML_CASE_MODE must be smoke or full")
    return prepare_split(case, train, heldout, seed=seed)


def build_mnist_cnn():
    import keras
    from keras import layers
    model = keras.Sequential([
        layers.Input(SHAPES["mnist"]),
        layers.Conv2D(16, 3, padding="same", activation="relu"),
        layers.MaxPooling2D(2),
        layers.Conv2D(32, 3, padding="same", activation="relu"),
        layers.MaxPooling2D(2),
        layers.Flatten(), layers.Dense(64, activation="relu"),
        layers.Dropout(0.25), layers.Dense(CLASS_COUNT, activation="softmax"),
    ], name="mnist_cnn")
    model.compile(optimizer=keras.optimizers.Adam(), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model


def build_minivggnet():
    import keras
    from keras import layers
    model_layers = [layers.Input(SHAPES["cifar10"])]
    for filters in (32, 64):
        for _ in range(2):
            model_layers.extend([layers.Conv2D(filters, 3, padding="same", use_bias=False),
                                 layers.BatchNormalization(), layers.Activation("relu")])
        model_layers.extend([layers.MaxPooling2D(2), layers.Dropout(0.25)])
    model_layers.extend([layers.Flatten(), layers.Dense(512, use_bias=False), layers.BatchNormalization(),
                         layers.Activation("relu"), layers.Dropout(0.5),
                         layers.Dense(CLASS_COUNT, activation="softmax")])
    model = keras.Sequential(model_layers, name="minivggnet_bn")
    model.compile(optimizer=keras.optimizers.SGD(learning_rate=0.01, momentum=0.9, nesterov=True),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model


def _tensor_dataset(tf, x, y, batch_size, *, seed=None):
    data = tf.data.Dataset.from_tensor_slices((x, y))
    if seed is not None:
        data = data.shuffle(len(y), seed=seed, reshuffle_each_iteration=True)
    # Constrained CPU runners (and CI): avoid hidden oversized worker pools.
    opts = tf.data.Options()
    opts.threading.private_threadpool_size = 1
    opts.threading.max_intra_op_parallelism = 1
    opts.deterministic = True
    return data.batch(batch_size).with_options(opts)


@dataclass
class VisionResult:
    manifest: dict
    history: dict
    confusion: np.ndarray
    errors: list[dict]


def run_vision(case, *, mode="smoke", seed=SEED, data=None):
    """Train with validation-only checkpoint selection; evaluate held-out once.

    `data` is only injectable for synthetic regression tests. The full mode must
    always use the canonical source loader (do not confuse injected data with it).
    """
    if mode not in {"smoke", "full"}:
        raise ValueError("ML_CASE_MODE must be smoke or full")
    if data is not None and mode == "full":
        raise ValueError("Injected data is for smoke only")
    os.environ.setdefault("KERAS_BACKEND", "tensorflow")
    if mode == "smoke":
        os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
    import keras
    import tensorflow as tf
    if keras.backend.backend() != "tensorflow":
        raise RuntimeError("Use KERAS_BACKEND=tensorflow for the documented run")
    keras.backend.clear_session()
    keras.utils.set_random_seed(seed)
    tf.config.experimental.enable_op_determinism()
    start = time.perf_counter()
    data = load_vision_data(case, mode, seed) if data is None else data
    model = build_mnist_cnn() if case == "mnist" else build_minivggnet()
    full_epochs = 8 if case == "mnist" else 40
    epochs = 1 if mode == "smoke" else full_epochs
    batch_size = 16 if mode == "smoke" else 64
    train_ds = _tensor_dataset(tf, data.x_train, data.y_train, batch_size, seed=seed)
    val_ds = _tensor_dataset(tf, data.x_validation, data.y_validation, batch_size)
    select = keras.callbacks.EarlyStopping(monitor="val_loss", mode="min", patience=3, restore_best_weights=True)
    history = model.fit(train_ds, validation_data=val_ds, epochs=epochs, callbacks=[select], verbose=2).history
    selected_epoch = int(np.argmin(history["val_loss"])) + 1
    # Make the only held-out inference after the development checkpoint has
    # been selected. Test labels are never passed to fit or callbacks.
    # Direct per-batch calls avoid building a second tf.data prediction pipeline.
    scores = np.concatenate([np.asarray(model(data.x_test[i:i+batch_size], training=False))
                             for i in range(0, len(data.y_test), batch_size)])
    pred = scores.argmax(axis=1)
    majority = int(np.bincount(data.y_train, minlength=CLASS_COUNT).argmax())
    majority_pred = np.full_like(data.y_test, majority)
    names = (tuple(str(i) for i in range(CLASS_COUNT)) if case == "mnist" else CIFAR_NAMES) if mode == "full" else tuple(f"pattern-{i}" for i in range(CLASS_COUNT))
    losses = -np.log(np.clip(scores[np.arange(len(pred)), data.y_test], 1e-7, 1.0))
    metrics = {"accuracy": float(accuracy_score(data.y_test, pred)),
               "macro_f1": float(f1_score(data.y_test, pred, labels=np.arange(CLASS_COUNT), average="macro", zero_division=0)),
               "cross_entropy": float(losses.mean()),
               "majority_accuracy": float(accuracy_score(data.y_test, majority_pred)),
               "majority_macro_f1": float(f1_score(data.y_test, majority_pred, labels=np.arange(CLASS_COUNT), average="macro", zero_division=0))}
    errors = [{"heldout_row": int(i), "expected": names[int(data.y_test[i])], "predicted": names[int(pred[i])]}
              for i in np.flatnonzero(data.y_test != pred)[:10]]
    manifest = {"case": case, "mode": mode, "evidence": "synthetic smoke only; not a benchmark" if mode == "smoke" else "official held-out data; report limits before comparison",
                "seed": seed, "split": "20% stratified validation from training pool, independent held-out set",
                "source_sha256": data.source_sha256, "heldout_sha256": data.test_sha256,
                "train_ids_sha256": _digest(data.train_ids), "validation_ids_sha256": _digest(data.validation_ids),
                "sample_counts": {"train": len(data.y_train), "validation": len(data.y_validation), "heldout": len(data.y_test)},
                "epochs_run": len(history["loss"]), "selected_epoch": selected_epoch,
                "selection_metric": "minimum validation loss", "batch_size": batch_size,
                "parameter_count": model.count_params(), "runtime_seconds": round(time.perf_counter() - start, 3),
                "versions": {"python": platform.python_version(), "numpy": np.__version__, "keras": keras.__version__, "tensorflow": tf.__version__},
                "heldout_metrics": metrics,
                "class_report": classification_report(data.y_test, pred, labels=np.arange(CLASS_COUNT), target_names=names, output_dict=True, zero_division=0)}
    return VisionResult(manifest, history, confusion_matrix(data.y_test, pred, labels=np.arange(CLASS_COUNT)), errors)
