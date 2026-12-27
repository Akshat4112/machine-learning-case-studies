"""Network-free regression case study, replacing the deprecated Boston example.

This is an educational synthetic simulation, not a housing market model.
"""
from __future__ import annotations

import hashlib
import platform
from dataclasses import dataclass

import numpy as np
import sklearn
from sklearn.datasets import make_regression
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import GridSearchCV, KFold, learning_curve, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

SEED = 42


def synthetic_dataset(seed: int = SEED):
    """Generated features and target (arbitrary units); no data is downloaded."""
    return make_regression(n_samples=800, n_features=8, n_informative=6,
                           noise=20.0, random_state=seed)


def regression_pipeline() -> Pipeline:
    # Scaling belongs inside the pipeline: GridSearchCV refits it per fold.
    return Pipeline([("scale", StandardScaler()), ("regressor", Ridge())])


def _metrics(y, predicted):
    return {"mae": float(mean_absolute_error(y, predicted)),
            "rmse": float(np.sqrt(mean_squared_error(y, predicted)))}


def _digest(*arrays):
    sha = hashlib.sha256()
    for arr in arrays:
        arr = np.ascontiguousarray(arr)
        sha.update(str(arr.dtype).encode())
        sha.update(str(arr.shape).encode())
        sha.update(memoryview(arr).cast("B"))
    return sha.hexdigest()


@dataclass
class RegressionResult:
    manifest: dict
    cv_results: dict
    learning_curve: tuple
    y_test: np.ndarray
    prediction: np.ndarray


def run_regression(seed: int = SEED) -> RegressionResult:
    x, y = synthetic_dataset(seed)
    train, test = train_test_split(np.arange(len(y)), test_size=0.2,
                                   random_state=seed)
    # Development folds are exclusively inside the 80% training pool.
    cv = KFold(n_splits=5, shuffle=True, random_state=seed)
    search = GridSearchCV(regression_pipeline(),
                          {"regressor__alpha": [0.01, 0.1, 1.0, 10.0, 100.0]},
                          scoring="neg_mean_absolute_error", cv=cv, refit=True)
    search.fit(x[train], y[train])
    best = search.best_estimator_
    dummy = DummyRegressor(strategy="median").fit(x[train], y[train])
    # Learning curves remain on the development pool, never the held-out test.
    sizes, train_neg_mae, val_neg_mae = learning_curve(
        best, x[train], y[train], cv=cv, scoring="neg_mean_absolute_error",
        train_sizes=[0.25, 0.5, 0.75, 1.0], shuffle=True, random_state=seed)
    pred = best.predict(x[test])
    manifest = {
        "case": "synthetic regression", "dataset": "sklearn.make_regression",
        "mode": "synthetic experiment (not a housing benchmark)", "seed": seed,
        "dataset_sha256": _digest(x, y),
        "development_ids_sha256": _digest(train), "heldout_ids_sha256": _digest(test),
        "sample_counts": {"development": len(train), "heldout": len(test)},
        "split": "80% development / 20% held-out; seeded fivefold development CV",
        "selected_alpha": float(search.best_params_["regressor__alpha"]),
        "validation_mean_mae": float(-search.best_score_),
        "heldout_metrics": {"median_baseline": _metrics(y[test], dummy.predict(x[test])),
                            "ridge": _metrics(y[test], pred)},
        "metric_units": "arbitrary simulated target units; lower MAE/RMSE is better",
        "versions": {"python": platform.python_version(), "numpy": np.__version__,
                     "scikit_learn": sklearn.__version__},
    }
    return RegressionResult(manifest, search.cv_results_,
                            (sizes, -train_neg_mae, -val_neg_mae), y[test], pred)
