"""Discovery must never open the excluded notebook or an unknown candidate."""
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import nbformat
from scripts.run_notebooks import (
    CURATED, MAX_NOTEBOOK_BYTES, read_curated_notebook, select_notebooks,
)


class CuratedNotebookSelectionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        for name in CURATED:
            # Path selection tests deliberately avoid even fake notebook parsing.
            (self.root / name).write_text("synthetic placeholder")
        self.blocked = self.root / "16. Gender Detection from face.ipynb"
        self.blocked.write_text("synthetic placeholder; never open")
        self.unknown = self.root / "unreviewed.ipynb"
        self.unknown.write_text("synthetic placeholder; never open")

    def test_group_discovery_is_curated_path_only_no_notebook_reads(self):
        with mock.patch("scripts.run_notebooks.nbformat.read") as reader:
            for group in ("core", "neural"):
                selected = select_notebooks(group, None, root=self.root)
                expected = sorted(self.root / name for name, assigned in CURATED.items()
                                  if assigned == group)
                self.assertEqual(selected, expected)
                self.assertNotIn(self.blocked, selected)
                self.assertNotIn(self.unknown, selected)
            reader.assert_not_called()

    def test_explicit_excluded_and_unknown_refused_without_opening(self):
        with mock.patch("scripts.run_notebooks.nbformat.read") as reader:
            for path in (self.blocked, self.unknown):
                with self.subTest(path=path.name):
                    with self.assertRaises(ValueError):
                        select_notebooks(None, [path], root=self.root)
                    with self.assertRaises(ValueError):
                        read_curated_notebook(path, root=self.root)
            reader.assert_not_called()

    def test_missing_oversize_or_symlink_curated_path_refused_without_opening(self):
        candidate = self.root / sorted(CURATED)[0]
        with mock.patch("scripts.run_notebooks.nbformat.read") as reader:
            candidate.unlink()
            with self.assertRaises(ValueError):
                read_curated_notebook(candidate, root=self.root)
            candidate.symlink_to(self.blocked)
            with self.assertRaises(ValueError):
                read_curated_notebook(candidate, root=self.root)
            candidate.unlink()
            with candidate.open("wb") as stream:
                stream.truncate(MAX_NOTEBOOK_BYTES + 1)
            with self.assertRaises(ValueError):
                read_curated_notebook(candidate, root=self.root)
            reader.assert_not_called()

    def test_assignment_metadata_is_checked_only_after_path_selection(self):
        name = sorted(CURATED)[0]
        good = nbformat.v4.new_notebook(metadata={"ml_case_studies": {"smoke": CURATED[name]}})
        other = "neural" if CURATED[name] == "core" else "core"
        bad = nbformat.v4.new_notebook(metadata={"ml_case_studies": {"smoke": other}})
        with mock.patch("scripts.run_notebooks.nbformat.read", return_value=good) as reader:
            self.assertIs(read_curated_notebook(self.root / name, root=self.root), good)
            reader.assert_called_once_with(self.root / name, as_version=4)
        with mock.patch("scripts.run_notebooks.nbformat.read", return_value=bad):
            with self.assertRaises(ValueError):
                read_curated_notebook(self.root / name, root=self.root)
