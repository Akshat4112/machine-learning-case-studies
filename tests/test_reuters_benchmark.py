import os
import unittest
from unittest.mock import patch

import numpy as np

from ml_case_studies.reuters import aggregate_only, decontaminate, fingerprints, load_reuters_split
from ml_case_studies.text import TextSplit, fit_text_models, score_predictions


class ReutersTests(unittest.TestCase):
    def test_exact_content_filter_keeps_test_and_ignores_labels(self):
        split = TextSplit([["a"], ["b"], ["c"], ["d"], ["c"]], [["a"], ["b"], ["e"]], [["a"], ["f"], ["a"]],
                          np.array([0, 0, 0, 1, 0]), np.array([1, 1, 0]), np.array([1, 0, 1]),
                          ["t0", "t1", "t2", "t3", "t4"], ["v0", "v1", "v2"], ["a0", "a1", "a2"],
                          [0, 1], "original toy", True, 42)
        cleaned, audit = decontaminate(split)
        self.assertEqual(cleaned.train_ids, ["t2", "t3", "t4"])
        self.assertEqual(cleaned.validation_ids, ["v1", "v2"])
        self.assertEqual(cleaned.test_ids, split.test_ids)
        self.assertEqual(cleaned.test, split.test)
        np.testing.assert_array_equal(cleaned.y_test, split.y_test)
        self.assertEqual(audit["removed"], {"train": 2, "validation": 1, "test": 0})
        self.assertTrue(all(v == 0 for v in audit["cross_partition_unique_fingerprints_after"].values()))
        self.assertEqual(audit["within_partition_duplicate_rows_after"]["train"], 1)
        self.assertNotEqual(fingerprints([["ab", "c"]]), fingerprints([["a", "bc"]]))

    def test_synthetic_and_aggregate_only(self):
        split, data = load_reuters_split(mode="synthetic")
        self.assertTrue(data["synthetic"])
        result, fitted = fit_text_models(split, mlp_epochs=1)
        sanitized = aggregate_only(result)
        for model, record in sanitized.items():
            for fold in ("validation", "held_out"):
                self.assertNotIn("example_errors", record[fold])
                self.assertEqual(set(record[fold]["per_class_recall"]), {"0", "1", "2"})
        self.assertEqual(split.classes, [0, 1, 2])

    def test_real_requires_opt_in(self):
        with patch.dict(os.environ, {"ML_CASE_STUDIES_DATA_APPROVED": "0"}):
            with self.assertRaisesRegex(ValueError, "Review dataset"):
                load_reuters_split(mode="keras")

    def test_multiclass_noncontiguous_labels_and_confusion(self):
        metrics = score_predictions([10, 20, 20, 30], [20, 20, 10, 30], [10, 20, 30], list("abcd"))
        m = aggregate_only({"demo": {"validation": metrics, "held_out": metrics}})["demo"]["held_out"]
        self.assertEqual(m["confusion_matrix"], [[0, 1, 0], [1, 1, 0], [0, 0, 1]])
        self.assertEqual(m["per_class_recall"], {"10": 0, "20": .5, "30": 1})
        self.assertEqual(m["top_confused_label_pairs"][0], {"true_label": 10, "predicted_label": 20, "count": 1})
