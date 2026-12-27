import json
import unittest
from scripts.check_artifacts import check_changed_blob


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
