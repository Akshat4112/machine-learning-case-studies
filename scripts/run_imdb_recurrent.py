#!/usr/bin/env python3
"""Resume the fixed IMDB comparison at completed-model boundaries, without early test scoring.

Each invocation trains or evaluates just one architecture in its own Python
process. Interrupted attempts stay local, and verified completed checkpoints
can be reused for the other model. Never publish this local run directory.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import sys
import time
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
from ml_case_studies.evaluation import sha256_file
from ml_case_studies.imdb_benchmark import load_verified_imdb
from ml_case_studies.text import encode_tokens, fit_vocabulary, history_series, score_predictions

ARCHITECTURES = ("SimpleRNN", "LSTM")


def config(mode):
    if mode not in {"synthetic", "keras"}:
        raise ValueError("unsupported mode")
    # Same settings as notebook 10 and fit_recurrent_models. Process
    # isolation and freeing source arrays are execution-only changes.
    return {"seed": 42, "epochs": 2 if mode == "synthetic" else 5,
            "max_length": 40 if mode == "synthetic" else 300, "max_words": 4000,
            "batch_size": 16, "embedding_width": 8, "hidden_width": 8,
            "optimizer": "adam", "loss": "binary_crossentropy",
            "threshold": .5, "selection": "minimum validation loss", "architectures": list(ARCHITECTURES)}


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_once(path, value):
    # Atomic final receipt: interruption cannot expose partial JSON.
    path = Path(path)
    partial = path.with_name(path.name + f".{uuid.uuid4().hex}.tmp")
    with partial.open("x", encoding="utf-8") as file:
        json.dump(value, file, indent=2, sort_keys=True, allow_nan=False)
        file.write("\n")
        file.flush()
        os.fsync(file.fileno())
    # Hard link is atomic and refuses to replace an already committed receipt.
    try:
        os.link(partial, path)
    finally:
        partial.unlink()


def prepare(mode):
    if mode == "keras":
        os.environ["ML_CASE_MODE"] = "full"
        os.environ["ML_CASE_STUDIES_DATA"] = "keras"
        os.environ["ML_CASE_STUDIES_IMDB_SPLIT_POLICY"] = "screened"
    else:
        os.environ["ML_CASE_MODE"] = "smoke"
    split, source = load_verified_imdb()
    params = config(mode)
    if split.seed != params["seed"] or split.classes != [0, 1]:
        raise ValueError("unexpected split seed or labels")
    vocabulary = fit_vocabulary(split.train, max_words=params["max_words"])
    lock = f"requirements/neural-py3{platform.python_version_tuple()[1]}-linux.txt"
    paths = ["scripts/run_imdb_recurrent.py", "ml_case_studies/imdb_benchmark.py",
             "ml_case_studies/text.py", "ml_case_studies/evaluation.py", lock]
    packages = {name: importlib.metadata.version(name) for name in
                ("numpy", "scikit-learn", "scipy", "keras", "tensorflow-cpu")}
    plan = {"mode": mode, "config": params, "split": split.summary(), "source": source,
            "vocabulary_sha256": digest(vocabulary), "vocabulary_size": len(vocabulary) + 2,
            "python": platform.python_version(), "packages": packages,
            "source_sha256": {name: sha256_file(ROOT / name) for name in paths},
            "thread_settings": {k: os.environ.get(k) for k in
                                ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "TF_NUM_INTRAOP_THREADS",
                                 "TF_NUM_INTEROP_THREADS", "CUDA_VISIBLE_DEVICES")}}
    return split, vocabulary, plan


def freeze_plan(root, plan):
    path = root / "protocol.json"
    if path.exists():
        if read_json(path) != plan:
            raise ValueError("existing local run protocol differs; use a different run directory")
    else:
        write_once(path, plan)
    return sha256_file(path)


def verify_checkpoint(root, architecture, plan, plan_digest):
    if architecture not in ARCHITECTURES:
        raise ValueError("unknown architecture")
    directory = root / architecture
    receipt = read_json(directory / "training.json")
    if receipt.get("architecture") != architecture or receipt.get("protocol_sha256") != plan_digest:
        raise ValueError("checkpoint architecture/protocol mismatch")
    history = history_series(receipt["history"])
    if len(history["val_loss"]) != plan["config"]["epochs"]:
        raise ValueError("incomplete validation history")
    if receipt["selected_epoch"] != int(np.argmin(history["val_loss"]) + 1):
        raise ValueError("validation selection mismatch")
    if sha256_file(directory / "selected.weights.h5") != receipt["weights_sha256"]:
        raise ValueError("checkpoint bytes mismatch")
    if not isinstance(receipt.get("parameter_count"), int) or receipt["parameter_count"] <= 0:
        raise ValueError("invalid parameter count")
    return receipt


def validate_all_training(root, plan, plan_digest):
    """The only held-out gate: both complete, selected and hash-verified."""
    if not all((root / name / "training.json").is_file() for name in ARCHITECTURES):
        raise ValueError("both architectures must complete training before any held-out scoring")
    return {name: verify_checkpoint(root, name, plan, plan_digest) for name in ARCHITECTURES}


def model_for(architecture, plan):
    import keras
    p = plan["config"]
    keras.backend.clear_session()
    keras.utils.set_random_seed(p["seed"])
    layer = {"SimpleRNN": keras.layers.SimpleRNN, "LSTM": keras.layers.LSTM}[architecture]
    model = keras.Sequential([
        keras.Input(shape=(p["max_length"],), dtype="int32"),
        keras.layers.Embedding(plan["vocabulary_size"], p["embedding_width"], mask_zero=True),
        layer(p["hidden_width"]), keras.layers.Dense(1, activation="sigmoid"),
    ], name=architecture)
    model.compile(optimizer=p["optimizer"], loss=p["loss"], metrics=["accuracy"])
    return model


def dataset(x, y, plan, *, shuffle=False):
    import tensorflow as tf
    p = plan["config"]
    ds = tf.data.Dataset.from_tensor_slices((x, y.astype(np.float32)))
    if shuffle:
        ds = ds.shuffle(len(y), seed=p["seed"], reshuffle_each_iteration=True)
    ds = ds.batch(p["batch_size"])
    options = tf.data.Options()
    options.threading.private_threadpool_size = 1
    options.threading.max_intra_op_parallelism = 1
    return ds.with_options(options)


def train(root, architecture, mode):
    import keras
    split, vocabulary, plan = prepare(mode)
    plan_digest = freeze_plan(root, plan)
    if (root / architecture).exists():
        verify_checkpoint(root, architecture, plan, plan_digest)
        print(architecture, "already verified; skip training", flush=True)
        return
    attempt = root / "attempts" / f"{architecture}-{uuid.uuid4().hex}"
    attempt.mkdir(parents=True)
    write_once(attempt / "start.json", {"architecture": architecture, "protocol_sha256": plan_digest})
    x_train = encode_tokens(split.train, vocabulary, plan["config"]["max_length"])
    x_val = encode_tokens(split.validation, vocabulary, plan["config"]["max_length"])
    y_train, y_val = split.y_train.copy(), split.y_validation.copy()
    # Never encode or infer on held-out records during training. Drop source
    # tokens/test records and raw Python lists before allocating the model.
    del split, vocabulary
    gc.collect()
    p = plan["config"]
    model = model_for(architecture, plan)
    start = time.perf_counter()
    callback = keras.callbacks.EarlyStopping(monitor="val_loss", patience=p["epochs"], restore_best_weights=True)
    history = model.fit(dataset(x_train, y_train, plan, shuffle=True),
                        validation_data=dataset(x_val, y_val, plan), epochs=p["epochs"],
                        callbacks=[callback], verbose=2)
    series = {key: values.tolist() for key, values in history_series(history).items()}
    if len(series["val_loss"]) != p["epochs"]:
        raise ValueError("unexpected incomplete training history")
    weights = attempt / "selected.weights.h5"
    model.save_weights(weights)
    receipt = {"architecture": architecture, "protocol_sha256": plan_digest,
               "history": series, "selected_epoch": int(np.argmin(series["val_loss"]) + 1),
               "parameter_count": int(model.count_params()),
               "fit_seconds": round(time.perf_counter() - start, 3), "weights_sha256": sha256_file(weights)}
    write_once(attempt / "training.json", receipt)
    # One atomic rename commits the fully trained architecture; failed
    # attempts remain in attempts/ and are never mistaken for a completion.
    attempt.rename(root / architecture)
    verify_checkpoint(root, architecture, plan, plan_digest)
    print(architecture, "training complete, selected development epoch", receipt["selected_epoch"], flush=True)


def score(root, architecture, mode):
    # Refuse before loading data/model if either architecture is incomplete.
    if not (root / "protocol.json").is_file():
        raise ValueError("no frozen protocol")
    old_plan = read_json(root / "protocol.json")
    old_digest = sha256_file(root / "protocol.json")
    validate_all_training(root, old_plan, old_digest)
    split, vocabulary, plan = prepare(mode)
    plan_digest = freeze_plan(root, plan)
    trained = validate_all_training(root, plan, plan_digest)
    binding = {name: sha256_file(root / name / "training.json") for name in ARCHITECTURES}
    gate = root / "heldout-gate.json"
    expected_gate = {"protocol_sha256": plan_digest, "training_receipts_sha256": binding}
    if gate.exists():
        if read_json(gate) != expected_gate:
            raise ValueError("frozen held-out gate changed")
    else:
        write_once(gate, expected_gate)
    destination = root / architecture / "test.json"
    if destination.exists():
        prior = read_json(destination)
        if prior.get("heldout_gate_sha256") != sha256_file(gate) or prior.get("architecture") != architecture:
            raise ValueError("held-out receipt does not match frozen gate")
        print(architecture, "already scored; no rerun", flush=True)
        return
    x_test = encode_tokens(split.test, vocabulary, plan["config"]["max_length"])
    y_test, ids, classes = split.y_test.copy(), split.test_ids.copy(), split.classes.copy()
    del split, vocabulary
    gc.collect()
    model = model_for(architecture, plan)
    if model.count_params() != trained[architecture]["parameter_count"]:
        raise ValueError("checkpoint parameter count mismatch")
    model.load_weights(root / architecture / "selected.weights.h5")
    start = time.perf_counter()
    probs = np.concatenate([np.asarray(model(batch, training=False)).reshape(-1)
                            for batch, _ in dataset(x_test, y_test, plan)])
    if not np.isfinite(probs).all() or np.any((probs < 0) | (probs > 1)):
        raise ValueError("invalid probabilities")
    metrics = score_predictions(y_test, (probs >= plan["config"]["threshold"]).astype(int), classes, ids)
    write_once(destination, {"architecture": architecture, "heldout_gate_sha256": sha256_file(gate),
                             "evaluation_seconds": round(time.perf_counter() - start, 3), "held_out": metrics})
    print(architecture, "held-out coverage", metrics["n"], "accuracy", metrics["accuracy"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="private local run directory outside Git or ignored artifacts/")
    parser.add_argument("--mode", choices=("keras", "synthetic"), default="keras")
    parser.add_argument("--phase", choices=("train", "score"), required=True)
    parser.add_argument("--architecture", choices=ARCHITECTURES, required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    if root.is_relative_to(ROOT) and not root.is_relative_to(ROOT / "artifacts"):
        parser.error("use an ignored artifacts path or a directory outside the repository")
    if args.mode == "keras" and os.environ.get("ML_CASE_STUDIES_DATA_APPROVED") != "1":
        parser.error("explicit confirmed research-use opt-in is required")
    for key, setting in {"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "TF_NUM_INTRAOP_THREADS": "1",
                         "TF_NUM_INTEROP_THREADS": "1", "CUDA_VISIBLE_DEVICES": "-1"}.items():
        os.environ.setdefault(key, setting)
    root.mkdir(parents=True, exist_ok=True)
    (train if args.phase == "train" else score)(root, args.architecture, args.mode)


if __name__ == "__main__":
    main()
