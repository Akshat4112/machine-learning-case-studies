"""Offline tests for generated geometric-object classification."""
import unittest
from dataclasses import replace
import numpy as np

from ml_case_studies.synthetic_shapes import (
    IMAGE_SIZE, LABELS, SPLIT_CONFIG, generate_split, pixel_features,
    verify_disjoint, run_experiment,
)


class SyntheticShapesTests(unittest.TestCase):
    def test_seed_balance_shape_and_bounds(self):
        for name, (_, count) in SPLIT_CONFIG.items():
            first, second = generate_split(name), generate_split(name)
            self.assertEqual(first.images.shape, (count, IMAGE_SIZE, IMAGE_SIZE))
            self.assertEqual(len(first.ids), count)
            np.testing.assert_array_equal(first.images, second.images)
            np.testing.assert_array_equal(first.labels, second.labels)
            np.testing.assert_array_equal(np.bincount(first.labels), [count // len(LABELS)] * len(LABELS))
            self.assertTrue(np.all((first.images >= 0) & (first.images <= 1)))

    def test_split_overlap_is_rejected(self):
        train, val, test = (generate_split(name) for name in SPLIT_CONFIG)
        verify_disjoint((train, val, test))
        with self.assertRaises(ValueError):
            verify_disjoint((train, train))
        images = val.images.copy()
        images[0] = train.images[0]
        with self.assertRaises(ValueError):
            verify_disjoint((train, replace(val, images=images)))

    def test_feature_shape_and_invalid_inputs(self):
        with self.assertRaises(ValueError):
            pixel_features(np.zeros((2, 8, 8)))
        with self.assertRaises(ValueError):
            pixel_features(np.full((1, IMAGE_SIZE, IMAGE_SIZE), np.nan))
        with self.assertRaises(ValueError):
            pixel_features(np.full((1, IMAGE_SIZE, IMAGE_SIZE), -0.5))
        np.testing.assert_array_equal(pixel_features(np.zeros((1, IMAGE_SIZE, IMAGE_SIZE))), np.zeros((1, 5)))

    def test_experiment_selection_and_coverage(self):
        result = run_experiment()
        ranked = sorted(result["validation_candidates"], key=lambda x: (-x["macro_f1"], x["C"]))
        self.assertEqual(result["selected_C"], ranked[0]["C"])
        for key in ["baseline_test", "model_test"]:
            report = result[key]
            self.assertEqual(report["samples"], SPLIT_CONFIG["test"][1])
            self.assertEqual(np.sum(report["confusion_matrix"]), report["samples"])
            self.assertTrue(0 <= report["macro_f1"] <= 1)
        self.assertEqual(result["scope"], "synthetic educational demonstration only")


if __name__ == "__main__":
    unittest.main()
