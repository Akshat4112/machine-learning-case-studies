"""Offline tests: synthetic archive bytes only; no data or framework access."""
import hashlib
import importlib.metadata
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from scripts import preflight_imdb_recurrent as preflight

PINS = {"tensorflow-cpu": "2.17.1", "keras": "3.6.0", "numpy": "1.26.4",
        "scikit-learn": "1.5.2", "scipy": "1.17.1"}


class PreflightTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.archive = self.root / "private-imdb.npz"
        self.archive.write_bytes(b"synthetic fixture only")
        self.lock = self.root / "lock.txt"
        self.lock.write_text("".join(f"{key}=={value} \\\n    --hash=sha256:unused\n"
                                     for key, value in PINS.items()))
        self.kwargs = {"version": PINS.__getitem__, "system": lambda: "Linux",
                       "machine": lambda: "x86_64", "python_version": lambda: ("3", "12", "16"),
                       "implementation": lambda: "CPython"}

    def check(self, **overrides):
        with patch.object(preflight, "ARCHIVE_SHA256", hashlib.sha256(b"synthetic fixture only").hexdigest()):
            return preflight.check(self.archive, self.lock, **{**self.kwargs, **overrides})

    def test_exact_prerequisites_match(self):
        report = self.check()
        self.assertEqual(report["status"], "prerequisites_match")
        self.assertEqual(report["archive"], "match")
        self.assertNotIn(str(self.root), json.dumps(report))

    def test_wrong_platform_and_pin_and_archive_fail(self):
        self.archive.write_bytes(b"wrong fixture")
        report = self.check(machine=lambda: "aarch64",
                            version=lambda name: "0" if name == "keras" else PINS[name])
        self.assertEqual(report["status"], "blocked")
        self.assertFalse(report["platform_match"])
        self.assertEqual(report["mismatched_packages"], ["keras"])
        self.assertEqual(report["archive"], "mismatch")

    def test_absence_is_fail_closed(self):
        self.archive.unlink()
        def missing(name):
            if name == "tensorflow-cpu":
                raise importlib.metadata.PackageNotFoundError(name)
            return PINS[name]
        report = self.check(version=missing)
        self.assertEqual(report["missing_packages"], ["tensorflow-cpu"])
        self.assertEqual(report["archive"], "missing_or_unreadable")
        self.assertEqual(report["status"], "blocked")

    def test_duplicate_or_unrecognized_pin_rejected(self):
        for extra in ("keras==3.6.0\n", "keras>=3.6.0\n"):
            with self.subTest(extra=extra), self.assertRaises(ValueError):
                preflight.read_pins(self.lock.read_text() + extra)

    def test_actual_lock_cli_missing_archive_returns_nonzero(self):
        path = self.root / "missing-cache.npz"
        script = Path(preflight.__file__)
        result = subprocess.run([sys.executable, str(script), "--archive", str(path)],
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 2)
        report = json.loads(result.stdout)
        self.assertEqual(report["status"], "blocked")
        self.assertEqual(report["archive"], "missing_or_unreadable")
        self.assertGreater(report["lock_package_count"], 5)
        self.assertNotIn(str(path), result.stdout)


if __name__ == "__main__":
    unittest.main()
