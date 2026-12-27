import tempfile
import unittest
from pathlib import Path

import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ml_case_studies.evaluation import (
    build_run_manifest,
    seeded_split_ids,
    sha256_file,
    synthetic_regression_fixture,
    verify_disjoint_splits,
)


class EvaluationTests(unittest.TestCase):
    def test_seeded_disjoint_split(self):
        a, b = seeded_split_ids(100), seeded_split_ids(100)
        self.assertEqual(verify_disjoint_splits(a), {"train": 80, "validation": 10, "test": 10})
        for name in a:
            np.testing.assert_array_equal(a[name], b[name])
        np.testing.assert_array_equal(np.sort(np.concatenate(list(a.values()))), np.arange(100))

    def test_split_overlap_and_duplicate_rejected(self):
        with self.assertRaises(ValueError):
            verify_disjoint_splits({"train": [1], "validation": [1], "test": [2]})
        with self.assertRaises(ValueError):
            verify_disjoint_splits({"train": [1, 1], "validation": [2], "test": [3]})
        with self.assertRaises(ValueError):
            verify_disjoint_splits({"train": [1], "validation": [], "test": [3]})

    def test_train_only_preprocessing_on_fixed_fixture(self):
        x, y, split = synthetic_regression_fixture()
        train, test = split["train"], split["test"]
        x[test] += 1000  # this would noticeably poison an all-data scaler
        model = make_pipeline(StandardScaler(), LinearRegression()).fit(x[train], y[train])
        scaler = model.named_steps["standardscaler"]
        np.testing.assert_allclose(scaler.mean_, x[train].mean(axis=0))
        self.assertFalse(np.allclose(scaler.mean_, x.mean(axis=0)))
        self.assertTrue(np.all(np.isfinite(model.predict(x[test]))))

    def test_manifest_and_file_hash(self):
        dataset = {"name": "synthetic", "source": "local generated fixture", "version": "v1", "license": "project code"}
        split = {"train": ["a"], "validation": ["b"], "test": ["c"]}
        manifest = build_run_manifest(commit="a" * 40, seed=42, dataset=dataset, splits=split, metric_definitions={"mae": "mean absolute error"})
        self.assertEqual(manifest["split_counts"], {"train": 1, "validation": 1, "test": 1})
        self.assertEqual(len(manifest["split_id_sha256"]["train"]), 64)
        with tempfile.TemporaryDirectory() as root:
            p = Path(root) / "fixture"
            p.write_bytes(b"abc")
            self.assertEqual(sha256_file(p), "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad")


if __name__ == "__main__":
    unittest.main()
