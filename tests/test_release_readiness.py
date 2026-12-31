import json
import unittest

from scripts.check_artifacts import EXCLUDED_LEGACY_BLOBS

from scripts.check_release_readiness import (
    CURATED, REQUIRED_CHECKS, audit_receipt, audit_tree,
    relative_readme_paths, tracked_blobs,
)


class ReleaseReadinessTests(unittest.TestCase):
    def fixture(self):
        content = {"README.md": b"[license](LICENSE) ![d](docs/plot.svg)", "LICENSE": b"MIT",
                   "docs/plot.svg": b"<svg/>"}
        for name, group in CURATED.items():
            content[name] = json.dumps({"metadata": {"ml_case_studies": {"smoke": group}},
                                        "cells": [{"outputs": [], "execution_count": None}]}).encode()
        files = {path: ("a" * 40, len(raw)) for path, raw in content.items()}
        return content, files

    def test_release_paths_checked_without_excluded_blob_reads(self):
        content, files = self.fixture()
        files["models/cats_and_dogs_small.h5"] = ("b" * 40, 27_664_944)
        files["16. Gender Detection from face.ipynb"] = ("c" * 40, 3_000_997)
        opened = []
        def read(name):
            opened.append(name)
            return content[name]
        errors, blockers = audit_tree(files, read)
        self.assertEqual(errors, [])
        self.assertTrue(any("cats_and_dogs" in b for b in blockers))
        self.assertTrue(any("Gender Detection" in b for b in blockers))
        self.assertEqual(set(opened), set(CURATED) | {"README.md"})

    def test_full_tree_aliases_block_release_without_opening_legacy_content(self):
        content, files = self.fixture()
        oid = sorted(EXCLUDED_LEGACY_BLOBS)[0]
        notebook = next(iter(CURATED))
        files[notebook] = (oid, 3_000_997)
        files["README.md"] = (oid, 3_000_997)
        files["docs/renamed.json"] = (oid, 3_000_997)
        opened = []
        def read(name):
            self.assertNotIn(name, {notebook, "README.md", "docs/renamed.json"})
            opened.append(name)
            return content[name]
        errors, blockers = audit_tree(files, read)
        self.assertEqual(set(opened), set(CURATED) - {notebook})
        self.assertTrue(any("README is an excluded legacy blob alias" in e for e in errors))
        self.assertTrue(any(notebook in e and "alias" in e for e in errors))
        self.assertTrue(any("docs/renamed.json" in e and "legacy blob identity" in e for e in blockers))

    def test_bad_output_groups_and_local_links_fail(self):
        content, files = self.fixture()
        name = next(iter(CURATED))
        content[name] = b'{"metadata":{},"cells":[{"outputs":[{}]}]}'
        content["README.md"] = b"[broken](missing.md)"
        errors, _ = audit_tree(files, content.__getitem__)
        self.assertTrue(any("expected smoke group" in e for e in errors))
        self.assertTrue(any("saved outputs" in e for e in errors))
        self.assertTrue(any("unresolved relative path" in e for e in errors))

    def test_receipt_requires_every_check_and_exact_candidate(self):
        checks = {name: {"status": "pass", "evidence": "reviewed evidence"} for name in REQUIRED_CHECKS}
        receipt = {"candidate_commit": "a" * 40, "checks": checks}
        self.assertEqual(audit_receipt(receipt, "a" * 40), [])
        self.assertTrue(audit_receipt(receipt, "b" * 40))
        checks["cifar10_rerun"] = {"status": "not_run", "evidence": "none"}
        self.assertTrue(any("cifar10_rerun" in e for e in audit_receipt(receipt, "a" * 40)))
        self.assertTrue(audit_receipt({}, "a" * 40))

    def test_metadata_and_encoded_relative_link(self):
        raw = b"100644 blob abcd 42\twith space.txt\0"
        self.assertEqual(tracked_blobs(raw), {"with space.txt": ("abcd", 42)})
        self.assertEqual(relative_readme_paths("[x](with%20space.txt#anchor) [y](https://example.com/)"),
                         ["with space.txt"])
