"""Reproducible, offline-first examples for the text classification notebooks."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import json
import os
import re
import time
import warnings

import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline

SEED = 42
PAD = 0
UNK = 1


def tokenize(text: str) -> list[str]:
    """A deliberately simple, inspectable word tokenizer."""
    return re.findall(r"\b\w+\b", text.lower(), flags=re.UNICODE)


def fit_vocabulary(documents, *, max_words=None):
    """Fit on training documents only; reserve zero for PAD and one for UNK."""
    counts = Counter(token for doc in documents for token in doc)
    words = sorted(counts, key=lambda token: (-counts[token], token))
    if max_words is not None:
        if max_words < 2:
            raise ValueError("max_words must leave room for PAD and UNK")
        words = words[: max_words - 2]
    return {word: i for i, word in enumerate(words, 2)}


def encode_tokens(documents, vocabulary, max_length):
    if max_length <= 0:
        raise ValueError("max_length must be positive")
    result = np.full((len(documents), max_length), PAD, dtype=np.int32)
    for i, document in enumerate(documents):
        indices = [vocabulary.get(token, UNK) for token in document[:max_length]]
        result[i, :len(indices)] = indices
    return result


def one_hot(indices, dimension):
    """Position-wise one-hot with zero padding kept all-zero."""
    indices = np.asarray(indices)
    if dimension < 2 or not np.issubdtype(indices.dtype, np.integer):
        raise ValueError("invalid one-hot dimensions or indices")
    if np.any(indices < 0) or np.any(indices >= dimension):
        raise ValueError("index outside one-hot dimension")
    result = np.zeros((*indices.shape, dimension), dtype=np.float32)
    np.put_along_axis(result, indices[..., None], (indices != PAD).astype(np.float32)[..., None], axis=-1)
    return result


def hash_bucket(token, dimension):
    """Stable across processes (unlike Python's randomized built-in hash)."""
    if dimension <= 0:
        raise ValueError("dimension must be positive")
    return int.from_bytes(sha256(token.encode("utf-8")).digest()[:8], "big") % dimension


def hashed_tokens(documents, dimension, max_length):
    if dimension <= 0 or max_length <= 0:
        raise ValueError("dimensions must be positive")
    result = np.zeros((len(documents), max_length, dimension), dtype=np.float32)
    for i, doc in enumerate(documents):
        for j, token in enumerate(doc[:max_length]):
            result[i, j, hash_bucket(token, dimension)] = 1
    return result


def binary_presence(sequences, dimension):
    """Original multi-hot exercise: presence is 1, never the sample index."""
    if dimension <= 0:
        raise ValueError("dimension must be positive")
    result = np.zeros((len(sequences), dimension), dtype=np.float32)
    for i, seq in enumerate(sequences):
        if len(seq) == 0:
            continue
        indices = np.asarray(seq)
        if not np.issubdtype(indices.dtype, np.integer):
            raise ValueError("token indices must be integers")
        if np.any(indices < 0) or np.any(indices >= dimension):
            raise ValueError("token outside vector dimension")
        result[i, indices] = 1
    return result


def identity(tokens):
    return tokens


def binary_vectorizer(max_features=10000):
    return CountVectorizer(analyzer=identity, binary=True, max_features=max_features)


def tfidf_vectorizer(max_features=10000):
    return TfidfVectorizer(analyzer=identity, max_features=max_features)


@dataclass
class TextSplit:
    train: list[list[str]]
    validation: list[list[str]]
    test: list[list[str]]
    y_train: np.ndarray
    y_validation: np.ndarray
    y_test: np.ndarray
    train_ids: list[str]
    validation_ids: list[str]
    test_ids: list[str]
    classes: list[int]
    source: str
    synthetic: bool
    seed: int

    def summary(self):
        def counts(labels):
            return {str(label): int(np.sum(labels == label)) for label in self.classes}
        def fingerprint(ids, documents, labels):
            digest = sha256()
            for uid, doc, label in zip(ids, documents, labels):
                payload = json.dumps((uid, doc, int(label)), ensure_ascii=False, separators=(",", ":"))
                digest.update(payload.encode("utf-8") + b"\n")
            return digest.hexdigest()
        return {
            "source": self.source,
            "synthetic": self.synthetic,
            "split_seed": self.seed,
            "counts": {"train": counts(self.y_train), "validation": counts(self.y_validation),
                       "test": counts(self.y_test)},
            "sha256": {"train": fingerprint(self.train_ids, self.train, self.y_train),
                       "validation": fingerprint(self.validation_ids, self.validation, self.y_validation),
                       "test": fingerprint(self.test_ids, self.test, self.y_test)},
            "split_policy": "stratified 20% validation from supplied training pool; test frozen",
        }


def synthetic_fixture(task):
    """Original toy text, no downloads or copied corpus records. Disjoint IDs."""
    patterns = {
        "imdb": [
            ["dull", "boring", "weak", "tedious"],
            ["warm", "engaging", "strong", "delightful"],
        ],
        "reuters": [
            ["market", "shares", "index", "trade"],
            ["grain", "wheat", "harvest", "crop"],
            ["energy", "oil", "gas", "fuel"],
        ],
    }
    words_by_class = patterns[task]

    def make(n, marker):
        docs, labels = [], []
        for label, words in enumerate(words_by_class):
            for i in range(n):
                # Held-out markers make the vocabulary isolation test meaningful.
                docs.append(["article", words[i % 4], words[(i+2) % 4],
                             "report", f"{marker}{i}"])
                labels.append(label)
        return docs, np.array(labels, dtype=int)

    return (*make(20, "train"), *make(8, "test"))


def load_text_split(task, *, mode=None, seed=SEED):
    """Load synthetic fixture by default; Keras dataset retrieval is explicit.

    Keras digit-encoded corpora are represented as opaque token identifiers.
    Neither a dictionary nor a fitted feature vectorizer is obtained from the
    held-out test set. Original corpus/license review is still prerequisite.
    """
    if task not in {"imdb", "reuters"}:
        raise ValueError(f"unknown task: {task}")
    mode = mode or ("synthetic" if os.environ.get("ML_CASE_MODE") == "smoke"
                    else os.environ.get("ML_CASE_STUDIES_DATA", "synthetic"))
    if mode == "synthetic":
        train, y_train, test, y_test = synthetic_fixture(task)
        source = f"original generated {task} fixture v1 (not real corpus)"
        synthetic = True
    elif mode == "keras":
        if os.environ.get("ML_CASE_STUDIES_DATA_APPROVED") != "1":
            raise ValueError("Review dataset access/usage terms and set ML_CASE_STUDIES_DATA_APPROVED=1 explicitly")
        from keras.datasets import imdb, reuters
        loader = imdb if task == "imdb" else reuters
        # A fixed effectively unbounded integer vocabulary cap avoids Keras deriving
        # the bound from concatenated train/test sequences when num_words=None.
        (raw_train, y_train), (raw_test, y_test) = loader.load_data(num_words=2**31, seed=113)
        def opaque(sequences):
            return [[f"id_{int(token)}" for token in seq if int(token) not in {0, 1, 2}]
                    for seq in sequences]
        train, test = opaque(raw_train), opaque(raw_test)
        source = f"Keras packaged {task} integer-token corpus, default split, seed 113"
        synthetic = False
    else:
        raise ValueError("ML_CASE_STUDIES_DATA must be synthetic or keras")
    y_train, y_test = np.asarray(y_train), np.asarray(y_test)
    train_indices, val_indices = train_test_split(
        np.arange(len(train)), test_size=0.2, random_state=seed, stratify=y_train
    )
    classes = sorted(int(label) for label in np.unique(y_train))
    if not set(map(int, np.unique(y_test))).issubset(classes):
        raise ValueError("unexpected held-out label; training label map is incomplete")
    return TextSplit(
        [train[i] for i in train_indices], [train[i] for i in val_indices], test,
        y_train[train_indices], y_train[val_indices], y_test,
        [f"source-train:{i}" for i in train_indices],
        [f"source-train:{i}" for i in val_indices],
        [f"source-test:{i}" for i in range(len(test))],
        classes, source, synthetic, seed,
    )


def score_predictions(y_true, prediction, labels, ids):
    true, pred = np.asarray(y_true), np.asarray(prediction)
    if true.shape != pred.shape or true.ndim != 1 or len(ids) != len(true):
        raise ValueError("prediction, label and ID alignment required")
    if not set(map(int, np.unique(true))).issubset(labels) or not set(map(int, np.unique(pred))).issubset(labels):
        raise ValueError("prediction or target contains an unmapped class")
    return {
        "n": int(len(true)),
        "accuracy": float(accuracy_score(true, pred)),
        "macro_f1": float(f1_score(true, pred, labels=labels, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(true, pred, labels=labels, average="weighted", zero_division=0)),
        "support": {str(label): int(np.sum(true == label)) for label in labels},
        "confusion_matrix": confusion_matrix(true, pred, labels=labels).tolist(),
        "example_errors": [{"id": uid, "true": int(y), "predicted": int(yhat)}
                           for uid, y, yhat in zip(ids, true, pred) if y != yhat][:5],
    }


def fit_text_models(split, *, max_features=10000, mlp_epochs=10,
                    logistic_candidates=(0.1, 1.0, 10.0), mlp_candidates=(8, 32)):
    """Select logistic and MLP hyperparameters on validation; test once/model."""
    if not logistic_candidates or not mlp_candidates:
        raise ValueError("At least one candidate per family is required")
    # Dummy receives an empty feature matrix: it never learns from text.
    dummy = DummyClassifier(strategy="most_frequent")
    dummy.fit(np.zeros((len(split.train), 1)), split.y_train)
    results = {
        "majority": {"validation": score_predictions(
            split.y_validation, dummy.predict(np.zeros((len(split.validation), 1))),
            split.classes, split.validation_ids)}
    }
    fitted = {}
    for family, candidates in {
        "tfidf_logistic": logistic_candidates,
        "binary_mlp": mlp_candidates,
    }.items():
        trials = []
        start = time.perf_counter()
        for candidate in candidates:
            if family == "tfidf_logistic":
                estimator = LogisticRegression(C=candidate, max_iter=500, random_state=split.seed)
                vectorizer = tfidf_vectorizer(max_features)
            else:
                estimator = MLPClassifier(hidden_layer_sizes=(candidate,), max_iter=mlp_epochs,
                                          random_state=split.seed, early_stopping=False)
                vectorizer = binary_vectorizer(max_features)
            pipe = Pipeline([("features", vectorizer), ("classifier", estimator)])
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always', ConvergenceWarning)
                pipe.fit(split.train, split.y_train)
                optimizer_warnings = [str(w.message) for w in caught if issubclass(w.category, ConvergenceWarning)]
            for warning in caught:
                if not issubclass(warning.category, ConvergenceWarning):
                    warnings.warn_explicit(warning.message, warning.category, warning.filename, warning.lineno)
            score = score_predictions(split.y_validation, pipe.predict(split.validation),
                                      split.classes, split.validation_ids)
            trials.append((score["macro_f1"], candidate, score, pipe, optimizer_warnings))
        # Ties choose simpler/smaller hyperparameter deterministically.
        _, chosen, score, pipe, optimizer_warnings = max(trials, key=lambda t: (t[0], -t[1]))
        fitted[family] = pipe
        results[family] = {"chosen_validation_hyperparameter": chosen, "validation": score,
                           "validation_candidates": [{"parameter": t[1], "macro_f1": t[0], "optimizer_warnings": t[4]} for t in trials],
                           "optimizer_warnings": optimizer_warnings,
                           "fit_seconds": round(time.perf_counter() - start, 3)}

    # Only after all candidate choices have been frozen, evaluate all baselines.
    results["majority"]["held_out"] = score_predictions(
        split.y_test, dummy.predict(np.zeros((len(split.test), 1))), split.classes, split.test_ids)
    for family, pipe in fitted.items():
        results[family]["held_out"] = score_predictions(split.y_test, pipe.predict(split.test),
                                                        split.classes, split.test_ids)
    return results, fitted


def history_series(history):
    """Require the actual validation loss (not validation accuracy)."""
    data = history.history if hasattr(history, "history") else history
    keys = ("accuracy", "val_accuracy", "loss", "val_loss")
    if any(key not in data for key in keys):
        raise ValueError(f"history must contain {keys}")
    out = {key: np.asarray(data[key], dtype=float) for key in keys}
    if not all(values.ndim == 1 and np.isfinite(values).all() for values in out.values()):
        raise ValueError("history must contain finite one-dimensional series")
    if len({len(values) for values in out.values()}) != 1 or len(out["loss"]) == 0:
        raise ValueError("inconsistent/empty history")
    return out


def plot_histories(histories):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(len(histories), 2, figsize=(10, 3.2 * len(histories)), squeeze=False)
    for (name, history), (left, right) in zip(histories.items(), axes):
        values = history_series(history)
        epochs = np.arange(1, len(values["loss"]) + 1)
        for ax, metric in [(left, "accuracy"), (right, "loss")]:
            ax.plot(epochs, values[metric], "o-", label="train")
            ax.plot(epochs, values["val_" + metric], "o-", label="validation")
            ax.set(title=f"{name}: {metric}", xlabel="epoch", ylabel=metric)
            ax.legend()
    fig.tight_layout()
    return fig, axes


def local_embedding_matrix(vocabulary, dim, seed=SEED):
    """Toy random lookup; not a pretrained or semantic embedding claim."""
    if dim <= 0:
        raise ValueError("embedding dimension must be positive")
    rng = np.random.default_rng(seed)
    matrix = rng.normal(0, .1, (len(vocabulary) + 2, dim)).astype(np.float32)
    matrix[PAD] = 0
    return matrix


def load_local_pretrained_vectors(path, vocabulary, dim, expected_sha256):
    """Load only requested rows from an owner-provided, rights-cleared text file."""
    path = Path(path)
    if not re.fullmatch(r"[a-fA-F0-9]{64}", expected_sha256):
        raise ValueError("provide expected SHA-256 for the authorized local file")
    digest = sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != expected_sha256.lower():
        raise ValueError("vector file hash does not match the recorded provenance")
    matrix = np.zeros((len(vocabulary) + 2, dim), np.float32)
    matches = set()
    with path.open(encoding="utf-8") as file:
        for line in file:
            pieces = line.split()
            if not pieces or pieces[0] not in vocabulary:
                continue
            word = pieces[0]
            if word in matches:
                raise ValueError(f"duplicate vector for vocabulary token: {word}")
            if len(pieces) != dim + 1:
                raise ValueError("vector row does not match requested dimension")
            row = np.asarray(pieces[1:], np.float32)
            if not np.isfinite(row).all():
                raise ValueError("vector row is non-finite")
            matrix[vocabulary[word]] = row
            matches.add(word)
    return matrix, {"matched": len(matches), "eligible": len(vocabulary),
                    "coverage": len(matches) / max(1, len(vocabulary)), "sha256": digest.hexdigest()}


def fit_recurrent_models(split, *, epochs=2, max_length=40, max_words=4000, batch_size=16):
    """Optional CPU TensorFlow/Keras comparison; same frozen split, separate history."""
    if split.classes != [0, 1]:
        raise ValueError("recurrent example expects binary labels")
    if epochs <= 0:
        raise ValueError("epochs must be positive")
    os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "1")
    os.environ.setdefault("TF_NUM_INTEROP_THREADS", "1")
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
    import keras
    import tensorflow as tf

    vocabulary = fit_vocabulary(split.train, max_words=max_words)
    x_train = encode_tokens(split.train, vocabulary, max_length)
    x_val = encode_tokens(split.validation, vocabulary, max_length)
    x_test = encode_tokens(split.test, vocabulary, max_length)

    def dataset(x, y, shuffle=False):
        ds = tf.data.Dataset.from_tensor_slices((x, y.astype(np.float32))).batch(batch_size)
        if shuffle:
            ds = tf.data.Dataset.from_tensor_slices((x, y.astype(np.float32))).shuffle(
                len(y), seed=split.seed, reshuffle_each_iteration=True).batch(batch_size)
        options = tf.data.Options()
        options.threading.private_threadpool_size = 1
        options.threading.max_intra_op_parallelism = 1
        return ds.with_options(options)

    results, histories, trained = {}, {}, {}
    for name, layer in [("SimpleRNN", keras.layers.SimpleRNN), ("LSTM", keras.layers.LSTM)]:
        keras.backend.clear_session()
        keras.utils.set_random_seed(split.seed)
        model = keras.Sequential([
            keras.Input(shape=(max_length,), dtype="int32"),
            keras.layers.Embedding(len(vocabulary) + 2, 8, mask_zero=True),
            layer(8),
            keras.layers.Dense(1, activation="sigmoid"),
        ], name=name)
        model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
        before = time.perf_counter()
        # Fixed comparison budget; restore best validation-loss checkpoint.
        callback = keras.callbacks.EarlyStopping(monitor="val_loss", patience=epochs,
                                                  restore_best_weights=True)
        history = model.fit(dataset(x_train, split.y_train, True),
                            validation_data=dataset(x_val, split.y_validation),
                            epochs=epochs, callbacks=[callback], verbose=0)
        histories[name] = {key: vals.tolist() for key, vals in history_series(history).items()}
        results[name] = {"fit_seconds": round(time.perf_counter() - before, 3),
                         "selected_epoch": int(np.argmin(histories[name]["val_loss"]) + 1),
                         "parameter_count": int(model.count_params())}
        trained[name] = model
    # Freeze all selections before scoring held-out records, with no retuning.
    for name, model in trained.items():
        probs = np.concatenate([np.asarray(model(batch, training=False)).reshape(-1)
                                for batch, _ in dataset(x_test, split.y_test)])
        pred = (probs >= .5).astype(int)
        results[name]["held_out"] = score_predictions(split.y_test, pred, split.classes, split.test_ids)
    return results, histories
