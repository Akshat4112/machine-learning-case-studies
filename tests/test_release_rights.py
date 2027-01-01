"""Metadata-only tests: no legacy content is opened or executed."""
import hashlib
import json
from pathlib import Path
import unittest
from unittest.mock import patch

from scripts.check_release_rights import audit_tree, parse_tree, main
from scripts.check_artifacts import EXCLUDED_LEGACY_BLOBS


def entry(sha, size=1, mode="100644", kind="blob"):
    return {"size": size, "mode": mode, "kind": kind, "sha": sha}


NOTE = "a" * 40
FACE = "b" * 40
MODEL = "c" * 40
SVG = "d" * 40
SAFE = json.dumps({
    "nbformat": 4,
    "cells": [{"cell_type": "code", "execution_count": None, "outputs": [],
               "source": ["print('synthetic')"]}],
}).encode()


def policy():
    return {
        "schema_version": 1,
        "curated_notebooks": ["study.ipynb"],
        "excluded_assets": [
            {"path": "legacy.ipynb", "git_blob_sha": FACE, "size_bytes": 100},
            {"path": "models/legacy.h5", "git_blob_sha": MODEL, "size_bytes": 200},
        ],
        "reviewed_visual_assets": [
            {"path": "docs/assets/original.svg", "git_blob_sha": SVG, "size_bytes": 10}
        ],
        "release_conditions": {
            "owner_approved_current_tree_remediation": False,
            "historical_public_refs_reconciled": False,
            "actual_release_archive_reviewed": False,
        },
    }


class RightsAuditTests(unittest.TestCase):
    def test_metadata_only_excludes_legacy(self):
        calls = []
        def reader(sha):
            calls.append(sha)
            self.assertEqual(sha, NOTE)
            return SAFE
        entries = {
            "study.ipynb": entry(NOTE, len(SAFE)),
            "legacy.ipynb": entry(FACE, 100),
            "models/legacy.h5": entry(MODEL, 200),
            "docs/assets/original.svg": entry(SVG, 10),
            "README.md": entry("e" * 40),
        }
        receipt = audit_tree(entries, policy(), reader)
        self.assertEqual(calls, [NOTE])
        self.assertEqual(receipt["verified_curated_notebooks"], ["study.ipynb"])
        self.assertEqual(len(receipt["excluded_present"]), 2)
        self.assertEqual(receipt["unreviewed"], [])
        self.assertFalse(receipt["release_ready"])
        self.assertEqual(len(receipt["pending_owner_release_gates"]), 3)

    def test_legacy_aliases_are_rejected_before_all_content_reads(self):
        p = policy()
        p["release_conditions"] = {key: True for key in p["release_conditions"]}
        aliases = {
            "study.ipynb": entry(FACE, 100),
            "docs/evidence.json": entry(MODEL, 200),
            "README.md": entry(sorted(EXCLUDED_LEGACY_BLOBS)[0], 100),
        }
        report = audit_tree(aliases, p, lambda _: self.fail("unexpected legacy alias read"))
        self.assertEqual(report["excluded_present"], [])
        self.assertFalse(report["release_ready"])
        self.assertEqual({row["path"] for row in report["unreviewed"]}, set(aliases))
        self.assertTrue(all("excluded legacy blob alias" in row["reason"]
                            for row in report["unreviewed"]))

    def test_ledger_alias_stops_cli_before_read(self):
        alias = sorted(EXCLUDED_LEGACY_BLOBS)[0]
        tree = f"100644 blob {alias} 3000997\tdocs/asset-rights.json\0".encode()
        with patch("scripts.check_release_rights.git", side_effect=[b"a" * 40 + b"\n", tree]) as git:
            with self.assertRaisesRegex(ValueError, "ledger is an excluded legacy blob alias"):
                main([])
            self.assertEqual(git.call_count, 2)

    def test_changed_legacy_and_visual_never_read(self):
        def reader(sha):
            self.fail("unexpected blob read")
        receipt = audit_tree({
            "legacy.ipynb": entry("f" * 40, 100),
            "docs/assets/original.svg": entry("e" * 40, 10),
            "study.ipynb": entry(NOTE, 2_000_000),
            "data/photos.zip": entry("e" * 40, 20),
            "extra.ipynb": entry(NOTE),
            "tests/link.py": entry(NOTE, mode="120000"),
        }, policy(), reader)
        self.assertFalse(receipt["excluded_present"][0]["matches_reviewed_legacy_blob"])
        self.assertEqual(len(receipt["unreviewed"]), 5)

    def test_saved_outputs_and_remote_images_rejected(self):
        bad = json.dumps({"nbformat": 4, "cells": [
            {"cell_type": "code", "execution_count": 1, "outputs": [{"output_type": "display_data"}]},
            {"cell_type": "markdown", "source": "![x](https://example.invalid/image.jpg)"},
            {"cell_type": "markdown", "attachments": {"fixture": {}}},
        ]}).encode()
        receipt = audit_tree({"study.ipynb": entry(NOTE, len(bad))}, policy(), lambda _: bad)
        self.assertEqual(len(receipt["unreviewed"]), 1)
        self.assertIn("saved output", receipt["unreviewed"][0]["reason"])
        self.assertIn("external/embedded", receipt["unreviewed"][0]["reason"])

    def test_removal_alone_does_not_clear_release(self):
        p = policy()
        entries = {"study.ipynb": entry(NOTE, len(SAFE))}
        receipt = audit_tree(entries, p, lambda _: SAFE)
        self.assertFalse(receipt["release_ready"])
        self.assertEqual(receipt["excluded_present"], [])
        # Synthetic policy only: release is possible after all three human gates.
        p["release_conditions"] = {k: True for k in p["release_conditions"]}
        self.assertTrue(audit_tree(entries, p, lambda _: SAFE)["release_ready"])

    def test_approved_current_tree_removal_does_not_clear_other_release_gates(self):
        p = policy()
        p["release_conditions"]["owner_approved_current_tree_remediation"] = True
        p["reviewed_result_receipts"] = [{
            "path": "docs/evidence.json", "git_blob_sha": "f" * 40,
            "size_bytes": 42, "export_disposition": "sanitize_before_export",
        }]
        entries = {"study.ipynb": entry(NOTE, len(SAFE)),
                   "docs/evidence.json": entry("f" * 40, 42)}
        def reader(sha):
            self.assertEqual(sha, NOTE)
            return SAFE
        report = audit_tree(entries, p, reader)
        self.assertEqual(report["excluded_present"], [])
        self.assertEqual(report["unreviewed"], [])
        self.assertEqual(set(report["pending_owner_release_gates"]),
                         {"historical_public_refs_reconciled", "actual_release_archive_reviewed"})
        self.assertEqual(report["pending_receipt_export_reviews"], ["docs/evidence.json"])
        self.assertFalse(report["release_ready"])
        # The prior owner approval never licenses reintroduction of a blocked blob.
        report = audit_tree(dict(entries, **{"legacy.ipynb": entry(FACE, 100)}), p, reader)
        self.assertEqual(len(report["excluded_present"]), 1)
        self.assertFalse(report["release_ready"])

    def test_receipt_identity_and_export_hold(self):
        p = policy()
        p["release_conditions"] = {k: True for k in p["release_conditions"]}
        p["reviewed_result_receipts"] = [{
            "path": "docs/evidence.json", "git_blob_sha": "f" * 40,
            "size_bytes": 42, "export_disposition": "sanitize_before_export",
        }]
        entries = {"study.ipynb": entry(NOTE, len(SAFE)),
                   "docs/evidence.json": entry("f" * 40, 42)}
        calls = []
        def reader(sha):
            calls.append(sha)
            return SAFE
        report = audit_tree(entries, p, reader)
        self.assertEqual(calls, [NOTE])
        self.assertEqual(report["verified_result_receipts"], ["docs/evidence.json"])
        self.assertEqual(report["pending_receipt_export_reviews"], ["docs/evidence.json"])
        self.assertFalse(report["release_ready"])
        self.assertEqual(report["unreviewed"], [])
        p["reviewed_result_receipts"][0]["export_disposition"] = "aggregate_candidate"
        self.assertTrue(audit_tree(entries, p, reader)["release_ready"])
        changed = dict(entries, **{"docs/evidence.json": entry("f" * 40, 41)})
        self.assertFalse(audit_tree(changed, p, reader)["release_ready"])
        changed = dict(entries, **{"docs/evidence.json": entry("a" * 40, 42)})
        self.assertEqual(audit_tree(changed, p, reader)["unreviewed"][0]["reason"],
                         "reviewed result receipt has changed")
        del entries["docs/evidence.json"]
        self.assertIn("missing", audit_tree(entries, p, reader)["unreviewed"][0]["reason"])

    def test_invalid_receipt_disposition_and_duplicate_rejected(self):
        p = policy()
        receipt = {"path": "docs/evidence.json", "git_blob_sha": "f" * 40,
                   "size_bytes": 42, "export_disposition": "approved_without_review"}
        p["reviewed_result_receipts"] = [receipt]
        with self.assertRaises(ValueError):
            audit_tree({}, p, lambda _: SAFE)
        receipt["export_disposition"] = "aggregate_candidate"
        p["reviewed_result_receipts"] = [receipt, receipt]
        with self.assertRaises(ValueError):
            audit_tree({}, p, lambda _: SAFE)

    def test_retired_mnist_receipt_not_reaccepted_by_repinning(self):
        retired = "4c2522d38bae361713cb26f6333b750f9063ae18"
        p = policy()
        p["curated_notebooks"] = []
        p["release_conditions"] = {k: True for k in p["release_conditions"]}
        p["reviewed_result_receipts"] = [{
            "path": "docs/evidence.json", "git_blob_sha": retired,
            "size_bytes": 10242, "export_disposition": "aggregate_candidate",
        }]
        entries = {"docs/evidence.json": entry(retired, 10242),
                   "docs/alias.json": entry(retired, 10242)}
        result = audit_tree(entries, p, lambda _: self.fail("retired receipt read"))
        self.assertFalse(result["release_ready"])
        self.assertEqual(result["verified_result_receipts"], [])
        self.assertEqual({row["path"] for row in result["unreviewed"]}, set(entries))
        self.assertTrue(all("excluded legacy blob alias" in row["reason"]
                            for row in result["unreviewed"]))

    def test_sanitized_mnist_receipt_is_pinned_and_aggregate_only(self):
        root = Path(__file__).resolve().parents[1]
        ledger = json.loads((root / "docs/asset-rights.json").read_text())
        record = next(row for row in ledger["reviewed_result_receipts"]
                      if row["path"] == "docs/vision-regression-results.json")
        self.assertEqual(record["export_disposition"], "aggregate_candidate")
        self.assertNotIn(record["git_blob_sha"], EXCLUDED_LEGACY_BLOBS)
        self.assertIn(record["sanitized_from_git_blob_sha"], EXCLUDED_LEGACY_BLOBS)
        data = (root / record["path"]).read_bytes()
        oid = hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()
        self.assertEqual(record["git_blob_sha"], oid)
        self.assertEqual(record["size_bytes"], len(data))
        receipt = json.loads(data)
        mnist = receipt["mnist_full"]
        self.assertEqual(set(mnist), {"attribution", "command", "confusion", "dataset_archive_sha256",
                                     "history", "limits", "manifest", "run_date", "source_file",
                                     "source_file_sha256"})
        self.assertEqual(mnist["dataset_archive_sha256"], record["archive_sha256"])
        self.assertFalse(b'"heldout_row"' in data or b'"errors"' in data,
                         "row-level error records are not allowed in this aggregate receipt")
        self.assertEqual(len(mnist["confusion"]), 10)
        self.assertTrue(all(len(row) == 10 for row in mnist["confusion"]))
        self.assertEqual(sum(sum(row) for row in mnist["confusion"]),
                         mnist["manifest"]["sample_counts"]["heldout"])

    def test_tree_parser_supports_spaces_and_rejects_bad_paths(self):
        raw = f"100644 blob {NOTE}       10\tfile with spaces.ipynb\0".encode()
        self.assertEqual(parse_tree(raw)["file with spaces.ipynb"]["size"], 10)
        raw2 = f"100644 blob {NOTE}       10\t../escape\0".encode()
        with self.assertRaises(ValueError):
            parse_tree(raw2)


if __name__ == "__main__":
    unittest.main()
