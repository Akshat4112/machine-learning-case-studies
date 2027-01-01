import json
import unittest
from unittest import mock
import subprocess
import tempfile
from pathlib import Path
import tarfile
import io
from scripts.check_artifacts import check_changed_blob, check_path, main


class ArtifactGuardTests(unittest.TestCase):
    def test_environment_file(self):
        self.assertIn("environment credential file", check_changed_blob(".env.prod", b"KEY=value"))
        self.assertFalse(check_changed_blob(".env.example", b"KEY=placeholder"))

    def test_saved_modern_notebook_error_rejected(self):
        notebook = {"metadata": {"ml_case_studies": {"smoke": "core"}},
                    "cells": [{"outputs": [{"output_type": "error"}]}]}
        self.assertIn("saved execution error in modernized notebook",
                      check_changed_blob("x.ipynb", json.dumps(notebook).encode()))
        notebook["metadata"] = {}
        self.assertFalse(check_changed_blob("legacy.ipynb", json.dumps(notebook).encode()))

    def test_blocks_generated_and_binary_names_without_reading(self):
        for name in ("models/tiny.bin", "checkpoints/run.txt", "x.NPZ",
                     "subdir/model.hdf5", "16. Gender Detection from face.ipynb"):
            with self.subTest(name=name):
                self.assertTrue(check_path(name))
                self.assertTrue(check_changed_blob(name, b"not inspected"))
        self.assertFalse(check_path("docs/benchmark.json"))
        self.assertFalse(check_path("docs/assets/original.svg"))

    def test_curated_outputs_and_execution_counts_rejected(self):
        for cell in ({"outputs": [{"output_type": "display_data"}]},
                     {"outputs": [], "execution_count": 1}):
            notebook = {"metadata": {"ml_case_studies": {"smoke": "neural"}},
                        "cells": [cell]}
            self.assertIn("saved outputs or execution counts in modernized notebook",
                          check_changed_blob("curated.ipynb", json.dumps(notebook).encode()))

    def test_path_policy_runs_before_blob_size_and_content_queries(self):
        with mock.patch("scripts.check_artifacts.git", return_value=b"models/tiny.h5\0") as git:
            with mock.patch("sys.argv", ["check_artifacts", "--base", "a", "--head", "b"]):
                with self.assertRaises(SystemExit) as exc:
                    main()
        self.assertEqual(exc.exception.code, 1)
        git.assert_called_once_with("diff", "--name-only", "--no-renames", "--diff-filter=AM", "-z", "a", "b")

    def test_exact_excluded_blob_alias_blocks_before_content(self):
        old = b"7b9c62865cf93a3ce3fae99d49cf1e9d0bc73c70\n"
        with mock.patch("scripts.check_artifacts.git", side_effect=[b"renamed.ipynb\0", old]) as git:
            with mock.patch("sys.argv", ["check_artifacts", "--base", "a", "--head", "b"]):
                with self.assertRaises(SystemExit) as exc:
                    main()
        self.assertEqual(exc.exception.code, 1)
        self.assertEqual(git.call_args_list, [
            mock.call("diff", "--name-only", "--no-renames", "--diff-filter=AM", "-z", "a", "b"),
            mock.call("rev-parse", "--verify", "b:renamed.ipynb"),
        ])

    def test_retired_receipt_alias_blocks_before_content(self):
        old = b"4c2522d38bae361713cb26f6333b750f9063ae18\n"
        with mock.patch("scripts.check_artifacts.git", side_effect=[b"docs/alias.json\0", old]) as git:
            with mock.patch("sys.argv", ["check_artifacts", "--base", "a", "--head", "b"]):
                with self.assertRaises(SystemExit) as exc:
                    main()
        self.assertEqual(exc.exception.code, 1)
        self.assertEqual(git.call_args_list, [
            mock.call("diff", "--name-only", "--no-renames", "--diff-filter=AM", "-z", "a", "b"),
            mock.call("rev-parse", "--verify", "b:docs/alias.json"),
        ])

    def test_export_ignore_with_synthetic_placeholder_paths(self):
        # Never construct an archive from the real uncleared repository.
        attributes = (Path(__file__).resolve().parents[1] / ".gitattributes").read_bytes()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "models").mkdir()
            (root / ".gitattributes").write_bytes(attributes)
            (root / "README.md").write_text("ordinary source\n")
            (root / "16. Gender Detection from face.ipynb").write_text("synthetic placeholder")
            (root / "models/cats_and_dogs_small.h5").write_text("synthetic placeholder")
            def git(*args):
                return subprocess.check_output(["git", "-C", tmp, *args], stderr=subprocess.DEVNULL)
            git("init")
            git("add", ".")
            git("-c", "user.name=Test", "-c", "user.email=test@example.invalid",
                "commit", "-m", "synthetic fixture")
            with tarfile.open(fileobj=io.BytesIO(git("archive", "--format=tar", "HEAD"))) as arc:
                members = set(arc.getnames())
        self.assertIn("README.md", members)
        self.assertNotIn("16. Gender Detection from face.ipynb", members)
        self.assertNotIn("models/cats_and_dogs_small.h5", members)
