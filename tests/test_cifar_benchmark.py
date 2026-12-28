"""Offline checks for the official binary CIFAR loader and split protocol."""
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from ml_case_studies.cifar_benchmark import (
    exact_pixel_overlap, parse_binary_records, run_cifar_benchmark, split_ids, verify_archive,
)


class CifarBenchmarkTests(unittest.TestCase):
    def test_binary_rgb_layout_and_label(self):
        row = np.zeros(3073, dtype=np.uint8)
        row[0] = 9
        row[1:1025] = 17
        row[1025:2049] = 29
        row[2049:] = 41
        row[1 + 32 + 3] = 88
        images, labels = parse_binary_records(row.tobytes(), records=1)
        self.assertEqual(images.shape, (1, 32, 32, 3))
        self.assertEqual(labels.tolist(), [9])
        self.assertEqual(images[0, 1, 3].tolist(), [88, 29, 41])
        with self.assertRaises(ValueError):
            parse_binary_records(row.tobytes()[:-1], records=1)
        row[0] = 10
        with self.assertRaises(ValueError):
            parse_binary_records(row.tobytes(), records=1)

    def test_pinned_archive_gate(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "data.tar.gz"
            path.write_bytes(b"not official bytes")
            with self.assertRaisesRegex(ValueError, "pinned official"):
                verify_archive(path)

    def test_split_stratified_and_repeatable(self):
        labels = np.repeat(np.arange(10), 50)
        train, dev = split_ids(labels)
        again = split_ids(labels)
        self.assertEqual(len(train), 400)
        self.assertEqual(len(dev), 100)
        self.assertEqual(np.intersect1d(train, dev).size, 0)
        np.testing.assert_array_equal(np.bincount(labels[dev]), np.full(10, 10))
        np.testing.assert_array_equal(train, again[0])
        np.testing.assert_array_equal(dev, again[1])

    def test_exact_pixel_overlap_counts_rows_not_distinct_hashes(self):
        pool = np.array([[[[1, 2, 3]]], [[[2, 3, 4]]], [[[1, 2, 3]]]], dtype=np.uint8)
        test = np.array([pool[0], pool[0], pool[1], np.zeros_like(pool[0])])
        counts = exact_pixel_overlap(pool, test, np.array([0]), np.array([1, 2]))
        self.assertEqual(counts["validation_rows_matching_training_pixels"], 1)
        self.assertEqual(counts["test_rows_matching_training_pixels"], 2)
        self.assertEqual(counts["test_rows_matching_official_training_pool_pixels"], 3)

    def test_published_bounded_receipt_matches_aggregate_confusion(self):
        root = Path(__file__).resolve().parents[1]
        path = root / "docs/cifar10-benchmark-results.json"
        status = json.loads((root / "docs/vision-regression-results.json").read_text())["cifar10_full"]
        self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), status["aggregate_receipt_sha256"])
        data = json.loads(path.read_text())
        matrix = np.asarray(data["confusion"])
        self.assertEqual(data["sample_counts"], {"train": 40000, "validation": 10000, "heldout": 10000})
        self.assertEqual(matrix.sum(), 10000)
        np.testing.assert_array_equal(matrix.sum(axis=1), np.full(10, 1000))
        self.assertAlmostEqual(np.trace(matrix) / matrix.sum(), data["heldout_metrics"]["accuracy"])
        f1 = 2 * np.diag(matrix) / (matrix.sum(axis=0) + matrix.sum(axis=1))
        self.assertAlmostEqual(f1.mean(), data["heldout_metrics"]["macro_f1"])
        self.assertEqual(data["selected_epoch"], np.argmin(data["history"]["val_loss"]) + 1)
        self.assertEqual(data["max_epochs"], 3)
        self.assertEqual(data["epochs_run"], 3)
        self.assertEqual(status["heldout_metrics"], data["heldout_metrics"])

    def test_preregistered_protocol_and_rights_gate(self):
        with self.assertRaisesRegex(ValueError, "epoch budget"):
            run_cifar_benchmark("missing", epoch_budget=2)
        with patch.dict("os.environ", {"ML_CASE_CIFAR10_TERMS_ACK": "no"}):
            with self.assertRaisesRegex(ValueError, "Review CIFAR"):
                run_cifar_benchmark("missing", epoch_budget=3)


if __name__ == "__main__":
    unittest.main()
