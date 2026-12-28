import json
import tempfile
import unittest
from pathlib import Path

from scripts.run_imdb_recurrent import config, freeze_plan, validate_all_training, write_once
from ml_case_studies.evaluation import sha256_file


class RecurrentResumeTests(unittest.TestCase):
    def test_exact_frozen_config_and_gate_rejects_partial_or_tampered(self):
        self.assertEqual(config("keras")["epochs"], 5)
        self.assertEqual(config("keras")["max_length"], 300)
        self.assertEqual(config("keras")["batch_size"], 16)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            plan = {"config": config("synthetic")}
            fingerprint = freeze_plan(root, plan)
            self.assertEqual(fingerprint, freeze_plan(root, plan))
            with self.assertRaisesRegex(ValueError, "protocol differs"):
                freeze_plan(root, {"config": config("keras")})
            with self.assertRaisesRegex(ValueError, "both architectures"):
                validate_all_training(root, plan, fingerprint)
            for name in ("SimpleRNN", "LSTM"):
                directory = root / name
                directory.mkdir()
                weight = directory / "selected.weights.h5"
                weight.write_bytes(name.encode())
                write_once(directory / "training.json", {"architecture": name,
                    "protocol_sha256": fingerprint, "selected_epoch": 2, "parameter_count": 100,
                    "weights_sha256": sha256_file(weight), "history": {"accuracy": [.1,.2],
                    "val_accuracy": [.3,.4], "loss": [1.,.9], "val_loss": [1.,.8]}})
            self.assertEqual(set(validate_all_training(root, plan, fingerprint)), {"SimpleRNN", "LSTM"})
            with self.assertRaises(FileExistsError):
                write_once(root / "protocol.json", plan)
            (root / "LSTM" / "selected.weights.h5").write_bytes(b"corrupt")
            with self.assertRaisesRegex(ValueError, "checkpoint bytes mismatch"):
                validate_all_training(root, plan, fingerprint)
