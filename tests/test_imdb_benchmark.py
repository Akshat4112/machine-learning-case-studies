import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from ml_case_studies.imdb_benchmark import load_verified_imdb, exact_content_overlap, verify_archive, screen_exact_duplicates


class ImdbBenchmarkTests(unittest.TestCase):
    def test_hash_rejection(self):
        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp) / "imdb.npz"
            bad.write_bytes(b"not a trusted archive")
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                verify_archive(bad)

    def test_synthetic_and_overlap_counts(self):
        with patch.dict(os.environ, {"ML_CASE_MODE": "smoke", "ML_CASE_STUDIES_DATA": "keras"}):
            split, provenance = load_verified_imdb()
        self.assertTrue(split.synthetic)
        self.assertEqual(provenance["document_counts"], {"train": 32, "validation": 8, "test": 16})
        split.test[0] = split.train[0]
        overlap = exact_content_overlap(split)
        self.assertEqual(overlap["cross_partition"]["train/test"]["shared_unique_sequences"], 1)

    def test_screen_uses_content_not_labels_and_preserves_holdout(self):
        with patch.dict(os.environ, {"ML_CASE_MODE": "smoke"}):
            split, _ = load_verified_imdb()
        original_test = split.test.copy()
        split.validation[0] = split.test[0]
        split.train[0] = split.validation[1]
        split.train[1] = split.test[1]
        result = screen_exact_duplicates(split)
        self.assertEqual(result.test, original_test)
        self.assertEqual(result.test_ids, split.test_ids)
        self.assertEqual(len(result.validation), len(split.validation) - 1)
        self.assertEqual(len(result.train), len(split.train) - 2)
        self.assertFalse(any(x["shared_unique_sequences"] for x in exact_content_overlap(result)["cross_partition"].values()))

    def test_no_implicit_download(self):
        with patch.dict(os.environ, {"ML_CASE_MODE": "full", "ML_CASE_STUDIES_DATA": "keras", "ML_CASE_STUDIES_DATA_APPROVED": "0"}):
            with self.assertRaisesRegex(ValueError, "opt in"):
                load_verified_imdb()
