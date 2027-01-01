import importlib.metadata
import unittest

from ml_case_studies.release_core_receipt import core_experiments, parse_pins, verify_pins


class ReleaseCoreReceiptTests(unittest.TestCase):
    def test_numeric_receipt(self):
        cases = core_experiments()
        rnn = cases["numpy_rnn"]
        self.assertEqual(rnn["state_shape"], [2, 4, 2])
        self.assertEqual(rnn["final_state_shape"], [2, 2])
        self.assertLessEqual(rnn["max_absolute_state_error"], 1e-12)
        self.assertLessEqual(rnn["max_absolute_final_error"], 1e-12)
        regression = cases["synthetic_regression"]
        self.assertEqual(regression["sample_counts"], {"development": 640, "heldout": 160})
        self.assertIn("not a housing", regression["mode"])
        self.assertLess(regression["heldout_metrics"]["ridge"]["mae"],
                        regression["heldout_metrics"]["median_baseline"]["mae"])
        self.assertNotEqual(regression["development_ids_sha256"], regression["heldout_ids_sha256"])

    def test_pin_check_fail_closed(self):
        text = "\n".join(f"{name}==1.0" for name in
                         ("numpy", "scipy", "scikit-learn", "joblib", "threadpoolctl"))
        pins = parse_pins(text)
        verify_pins(pins, version=lambda name: "1.0")
        with self.assertRaisesRegex(ValueError, "mismatch"):
            verify_pins(pins, version=lambda name: "2.0")

        def missing(name):
            raise importlib.metadata.PackageNotFoundError(name)

        with self.assertRaisesRegex(ValueError, "missing"):
            verify_pins(pins, version=missing)
        for malformed in (text + "\nnumpy==1.0", "numpy==1.0", text + "\nscipy>=2"):
            with self.subTest(malformed=malformed), self.assertRaises(ValueError):
                parse_pins(malformed)


if __name__ == "__main__":
    unittest.main()
