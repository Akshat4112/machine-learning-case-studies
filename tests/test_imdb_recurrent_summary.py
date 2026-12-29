"""Original synthetic receipt tests; no dataset or model execution."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from scripts.summarize_imdb_recurrent import (
    ARCHITECTURES, expected_config, file_sha256, summarize,
)

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "summarize_imdb_recurrent.py"


def write(path, obj):
    path.write_text(json.dumps(obj), encoding="utf-8")


class AggregateReceiptTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        digest = "a" * 64
        counts = {"train": {"0": 8, "1": 8}, "validation": {"0": 2, "1": 2},
                  "test": {"0": 2, "1": 2}}
        paths = ["scripts/run_imdb_recurrent.py", "ml_case_studies/imdb_benchmark.py",
                 "ml_case_studies/text.py", "ml_case_studies/evaluation.py",
                 "requirements/neural-py312-linux.txt"]
        self.plan = {"mode": "synthetic", "config": expected_config("synthetic"),
                     "split": {"synthetic": True, "split_seed": 42, "counts": counts,
                               "sha256": {k: digest for k in counts}},
                     "source": {"use": "ORIGINAL PRIVATE SENTINEL"},
                     "source_sha256": {k: digest for k in paths},
                     "vocabulary_sha256": digest, "python": "3.12.16",
                     "packages": {k: "1.2.3" for k in (
                        "numpy", "scikit-learn", "scipy", "keras", "tensorflow-cpu")}}
        write(self.root / "protocol.json", self.plan)
        self.protocol_sha = file_sha256(self.root / "protocol.json")
        for model in ARCHITECTURES:
            directory = self.root / model
            directory.mkdir()
            (directory / "selected.weights.h5").write_bytes(model.encode())
            write(directory / "training.json", {
                "architecture": model, "protocol_sha256": self.protocol_sha,
                "selected_epoch": 2, "parameter_count": 123,
                "fit_seconds": .2,
                "weights_sha256": file_sha256(directory / "selected.weights.h5"),
                "history": {"accuracy": [.25, .75], "val_accuracy": [.5, .75],
                            "loss": [1., .8], "val_loss": [1.1, .9]},
                "arbitrary_metadata": "ORIGINAL PRIVATE SENTINEL"})
        self.gate_path = self.root / "heldout-gate.json"
        write(self.gate_path, {"protocol_sha256": self.protocol_sha,
              "training_receipts_sha256": {model: file_sha256(self.root / model / "training.json")
                                           for model in ARCHITECTURES}})
        for model in ARCHITECTURES:
            write(self.root / model / "test.json", {
                "architecture": model, "heldout_gate_sha256": file_sha256(self.gate_path),
                "evaluation_seconds": .01,
                "held_out": {"n": 4, "support": {"0": 2, "1": 2},
                             "accuracy": .75, "macro_f1": (2/3 + 4/5)/2,
                             "weighted_f1": (2/3 + 4/5)/2,
                             "confusion_matrix": [[1, 1], [0, 2]],
                             "example_errors": [{"id": "ORIGINAL PRIVATE SENTINEL"}]}})

    def test_complete_report_recomputes_metrics_and_never_exports_ids(self):
        report = summarize(self.root, "synthetic")
        self.assertEqual(report["kind"], "synthetic_fixture")
        self.assertEqual(set(report["models"]), set(ARCHITECTURES))
        for model in ARCHITECTURES:
            self.assertEqual(report["models"][model]["held_out"]["accuracy"], .75)
            self.assertAlmostEqual(report["models"][model]["held_out"]["macro_f1"], 11/15)
        result = subprocess.run([sys.executable, str(SCRIPT), "--root", str(self.root),
                                 "--mode", "synthetic"], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0)
        self.assertEqual(json.loads(result.stdout), report)
        self.assertNotIn("ORIGINAL PRIVATE SENTINEL", result.stdout)
        self.assertNotIn(str(self.root), result.stdout)

    def test_missing_second_test_receipt_fails_closed(self):
        (self.root / "LSTM" / "test.json").unlink()
        result = subprocess.run([sys.executable, str(SCRIPT), "--root", str(self.root),
                                 "--mode", "synthetic"], capture_output=True, text=True)
        self.assertEqual(result.returncode, 2)
        self.assertEqual(result.stdout, "")
        self.assertNotIn(str(self.root), result.stderr)

    def test_weight_changes_rejected(self):
        (self.root / "SimpleRNN" / "selected.weights.h5").write_bytes(b"tampered")
        with self.assertRaisesRegex(ValueError, "checkpoint bytes"):
            summarize(self.root, "synthetic")

    def test_wrong_reported_metric_rejected(self):
        path = self.root / "LSTM" / "test.json"
        receipt = json.loads(path.read_text())
        receipt["held_out"]["macro_f1"] = .9
        write(path, receipt)
        with self.assertRaisesRegex(ValueError, "macro_f1 mismatch"):
            summarize(self.root, "synthetic")

    def test_gate_rejects_modified_training_receipt(self):
        path = self.root / "SimpleRNN" / "training.json"
        receipt = json.loads(path.read_text())
        receipt["fit_seconds"] += 1
        write(path, receipt)
        with self.assertRaisesRegex(ValueError, "gate mismatch"):
            summarize(self.root, "synthetic")

    def test_mode_cannot_relabel_synthetic_as_real(self):
        with self.assertRaisesRegex(ValueError, "mode or frozen config"):
            summarize(self.root, "keras")

    def test_no_hidden_source_fields_exported(self):
        path = self.root / "protocol.json"
        plan = json.loads(path.read_text())
        plan["source_sha256"]["PRIVATE PATH"] = "b" * 64
        write(path, plan)
        with self.assertRaisesRegex(ValueError, "invalid source receipt"):
            summarize(self.root, "synthetic")


if __name__ == "__main__":
    unittest.main()
