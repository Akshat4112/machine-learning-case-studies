import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from ml_case_studies.data_protocol import (load_registry, make_run_receipt, partition_receipt,
                                             validate_registry, verify_local_source)


class DataProtocolTests(unittest.TestCase):
    def setUp(self):
        self.splits = {"train": ["source:0", "source:1"], "validation": ["source:2"], "test": ["test:0", "test:1"]}
        self.pool = ["source:0", "source:1", "source:2"]
        self.test = ["test:0", "test:1"]
        self.digests = {key: hashlib.sha256(key.encode()).hexdigest()
                        for ids in self.splits.values() for key in ids}
        self.registry = load_registry()

    def test_curated_registry_matches_maintained_notebooks(self):
        self.assertEqual(validate_registry(self.registry)["cases"], 9)
        self.assertEqual(len([s for s in self.registry["cases"] if s["id"] == "recurrent"]), 1)
        self.assertNotIn("gender detection", str(self.registry).lower())

    def test_registry_rejects_missing_hash_and_no_metadata(self):
        altered = json.loads(json.dumps(self.registry))
        altered["sources"]["imdb"].pop("sha256")
        with self.assertRaises(ValueError):
            validate_registry(altered)
        altered = json.loads(json.dumps(self.registry))
        altered["cases"][0]["modes"]["smoke"].pop("metrics")
        with self.assertRaises(ValueError):
            validate_registry(altered)

    def test_exact_local_bytes_requires_acknowledgement(self):
        payload = b"small original synthetic source fixture"
        registry = json.loads(json.dumps(self.registry))
        registry["sources"]["imdb"]["sha256"] = hashlib.sha256(payload).hexdigest()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "fixture.bin"
            path.write_bytes(payload)
            with self.assertRaises(ValueError):
                verify_local_source("imdb", path, registry=registry)
            receipt = verify_local_source("imdb", path, terms_ack=True, registry=registry)
            self.assertEqual(receipt["bytes"], len(payload))
            self.assertNotIn(str(path), str(receipt))
            path.write_bytes(payload + b"changed")
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                verify_local_source("imdb", path, terms_ack=True, registry=registry)

    def test_partition_coverage_determinism_and_frozen_test_order(self):
        a = partition_receipt(self.splits, pool_ids=self.pool, test_ids=self.test, sample_sha256=self.digests)
        b = partition_receipt(self.splits, pool_ids=self.pool, test_ids=self.test, sample_sha256=self.digests)
        self.assertEqual(a, b)
        self.assertEqual(a["counts"], {"train": 2, "validation": 1, "test": 2})
        self.assertTrue(a["exact_content_leakage_checked"])
        self.assertTrue(a["original_pool_verified"])
        self.assertNotIn("source:0", str(a))
        with self.assertRaisesRegex(ValueError, "order"):
            partition_receipt(self.splits, pool_ids=self.pool, test_ids=self.test[::-1])
        with self.assertRaisesRegex(ValueError, "pool"):
            partition_receipt(self.splits, pool_ids=self.pool + ["source:3"], test_ids=self.test)
        with self.assertRaisesRegex(ValueError, "counts"):
            partition_receipt(self.splits, expected_counts={"train": 2, "validation": 2, "test": 2})

    def test_id_group_and_exact_content_leakage(self):
        repeated = dict(self.splits, validation=["source:0"])
        with self.assertRaisesRegex(ValueError, "IDs"):
            partition_receipt(repeated)
        groups = {key: key for key in self.digests}
        groups["test:0"] = groups["source:0"]
        with self.assertRaisesRegex(ValueError, "Group leakage"):
            partition_receipt(self.splits, groups=groups)
        content = dict(self.digests)
        content["test:0"] = content["source:0"]
        with self.assertRaisesRegex(ValueError, "duplicate leakage"):
            partition_receipt(self.splits, sample_sha256=content)
        content = dict(self.digests)
        content["source:1"] = content["source:0"]
        self.assertEqual(partition_receipt(self.splits, sample_sha256=content)["counts"]["train"], 2)

    def test_exclusions_checked_against_original_pool(self):
        pool = self.pool + ["source:3"]
        receipt = partition_receipt(self.splits, pool_ids=pool, excluded_ids=["source:3"], test_ids=self.test)
        self.assertEqual(receipt["excluded_count"], 1)
        with self.assertRaisesRegex(ValueError, "Exclusions"):
            partition_receipt(self.splits, pool_ids=pool, excluded_ids=["source:0"])
        with self.assertRaisesRegex(ValueError, "pool"):
            partition_receipt(self.splits, excluded_ids=["source:3"])

    def test_manifest_binds_lock_commit_metrics_and_no_result_claim(self):
        partition = partition_receipt(self.splits, pool_ids=self.pool, test_ids=self.test)
        with tempfile.TemporaryDirectory() as directory:
            lock = Path(directory) / "fixture.txt"
            lock.write_text("test-only lock")
            receipt = make_run_receipt(case="imdb", mode="smoke", commit="a"*40, seed=42,
                 partition=partition, metric_definitions={"accuracy": "correct / total"}, lockfile=lock,
                 packages=())
            self.assertEqual(receipt["source_commit"], "a"*40)
            self.assertEqual(receipt["environment"]["requirements_sha256"], hashlib.sha256(b"test-only lock").hexdigest())
            self.assertNotIn("heldout_metrics", receipt)
            self.assertIn("not a measured result", receipt["status"])
            with self.assertRaisesRegex(ValueError, "external-source"):
                make_run_receipt(case="imdb", mode="full", commit="a"*40, seed=42, partition=partition,
                                 metric_definitions={"accuracy": "correct / total"}, lockfile=lock, packages=())
            with self.assertRaisesRegex(ValueError, "commit"):
                make_run_receipt(case="imdb", mode="smoke", commit="main", seed=42, partition=partition,
                                 metric_definitions={"accuracy": "correct / total"}, lockfile=lock, packages=())


    def test_screened_imdb_registered_separately_from_canonical_diagnostic(self):
        for case in ("imdb", "recurrent"):
            modes = next(row["modes"] for row in self.registry["cases"] if row["id"] == case)
            self.assertEqual(modes["full"]["counts"], {"train": 19864, "validation": 4982, "test": 25000})
            self.assertEqual(modes["full"]["content_policy"], "exact_cross_partition_disjoint")
            self.assertEqual(modes["full_canonical_diagnostic"]["counts"], {"train": 20000, "validation": 5000, "test": 25000})
            self.assertEqual(modes["full_canonical_diagnostic"]["content_policy"], "canonical_contamination_diagnostic")

    def test_external_manifest_rejects_wrong_counts_and_sanitizes_source(self):
        partition = partition_receipt(self.splits, pool_ids=self.pool, test_ids=self.test,
                                      sample_sha256=self.digests)
        registry = json.loads(json.dumps(self.registry))
        with tempfile.TemporaryDirectory() as directory:
            p = Path(directory) / "fixture.bin"
            p.write_bytes(b"synthetic authorized test bytes")
            registry["sources"]["imdb"]["sha256"] = hashlib.sha256(p.read_bytes()).hexdigest()
            source = verify_local_source("imdb", p, terms_ack=True, registry=registry)
            source["unwanted_local_path"] = str(p)
            kwargs = dict(case="imdb", mode="full", commit="a"*40, seed=42, partition=partition,
                          metric_definitions={"accuracy": "correct / total"}, lockfile=p,
                          packages=(), source=source, registry=registry)
            with self.assertRaisesRegex(ValueError, "split counts"):
                make_run_receipt(**kwargs)
            registry["cases"][0]["modes"]["full"]["counts"] = partition["counts"]
            receipt = make_run_receipt(**kwargs)
            self.assertNotIn(str(p), str(receipt))
            without_content_check = partition_receipt(self.splits, pool_ids=self.pool, test_ids=self.test)
            with self.assertRaisesRegex(ValueError, "fingerprint verification"):
                make_run_receipt(**dict(kwargs, partition=without_content_check))
            with self.assertRaisesRegex(ValueError, "split counts or seed"):
                make_run_receipt(**dict(kwargs, seed=41))
            bad = dict(source, url="https://invalid.example/not-the-authorized-source")
            with self.assertRaisesRegex(ValueError, "external-source"):
                make_run_receipt(**dict(kwargs, source=bad))


if __name__ == "__main__":
    unittest.main()
