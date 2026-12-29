"""Metadata-only tests: no legacy content is opened or executed."""
import json
import unittest

from scripts.check_release_rights import audit_tree, parse_tree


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

    def test_tree_parser_supports_spaces_and_rejects_bad_paths(self):
        raw = f"100644 blob {NOTE}       10\tfile with spaces.ipynb\0".encode()
        self.assertEqual(parse_tree(raw)["file with spaces.ipynb"]["size"], 10)
        raw2 = f"100644 blob {NOTE}       10\t../escape\0".encode()
        with self.assertRaises(ValueError):
            parse_tree(raw2)


if __name__ == "__main__":
    unittest.main()
