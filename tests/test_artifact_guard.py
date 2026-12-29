import json
import unittest
from unittest import mock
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
