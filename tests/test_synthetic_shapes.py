"""Offline tests for generated geometric-object classification."""
import unittest
from dataclasses import replace
import numpy as np

from ml_case_studies.synthetic_shapes import (
    IMAGE_SIZE, LABELS, SPLIT_CONFIG, generate_split, pixel_features,
    verify_disjoint, run_experiment, score,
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

    def test_split_integrity_rejects_bad_identity_and_labels(self):
        train = generate_split("train")
        with self.assertRaises(ValueError):
            verify_disjoint((replace(train, seed=train.seed + 1),))
        with self.assertRaises(ValueError):
            verify_disjoint((replace(train, ids=tuple(reversed(train.ids))),))
        with self.assertRaises(ValueError):
            verify_disjoint((replace(train, labels=train.labels[:-1]),))
        bad_labels = train.labels.copy()
        bad_labels[0] = len(LABELS)
        with self.assertRaises(ValueError):
            verify_disjoint((replace(train, labels=bad_labels),))
        with self.assertRaises(ValueError):
            verify_disjoint((replace(train, labels=np.zeros_like(train.labels)),))

    def test_weighted_f1_is_reported_with_declared_classes(self):
        # True support: 2, 1, 0. Predictions all class zero.
        report = score(np.array([0, 0, 1]), np.array([0, 0, 0]))
        self.assertAlmostEqual(report["accuracy"], 2 / 3)
        self.assertAlmostEqual(report["macro_f1"], 0.8 / 3)
        self.assertAlmostEqual(report["weighted_f1"], 0.8 * 2 / 3)
        self.assertEqual(report["confusion_matrix"], [[2, 0, 0], [1, 0, 0], [0, 0, 0]])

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
            self.assertTrue(0 <= report["weighted_f1"] <= 1)
        self.assertEqual(result["scope"], "synthetic educational demonstration only")
        self.assertTrue(result["exact_disjointness_verified"])
        for name, (_, count) in SPLIT_CONFIG.items():
            entry = result["split_evidence"][name]
            self.assertEqual(entry["count"], count)
            self.assertEqual(entry["class_counts"], [count // len(LABELS)] * len(LABELS))
            self.assertRegex(entry["images_sha256_le_f32_c_order"], r"^[0-9a-f]{64}$")
            self.assertRegex(entry["labels_sha256_le_i64_c_order"], r"^[0-9a-f]{64}$")
        repeated = run_experiment()
        self.assertEqual(result, repeated)


if __name__ == "__main__":
    unittest.main()
