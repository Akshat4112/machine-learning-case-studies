"""CPU/offline regressions for the regression and image-classification cases."""
import importlib.util
import os
import unittest
from unittest.mock import patch

import numpy as np
from sklearn.model_selection import KFold, cross_validate

from ml_case_studies.regression_study import regression_pipeline, run_regression, synthetic_dataset
from ml_case_studies.vision_studies import (build_minivggnet, build_mnist_cnn,
    labels_1d, load_vision_data, normalize_images, prepare_split, run_vision, synthetic_images)


class RegressionTests(unittest.TestCase):
    def test_scaler_is_fitted_only_within_each_training_fold(self):
        x, y = synthetic_dataset()
        x, y = x[:100].copy(), y[:100]
        # Distinguish each fold's statistic from the global mean, making the
        # old whole-dataset prescaling bug observable.
        x[:, 0] += np.arange(len(x)) * 100
        splits = list(KFold(5).split(x))
        estimators = cross_validate(regression_pipeline(), x, y, cv=splits,
                                    return_estimator=True)["estimator"]
        for (train, validation), model in zip(splits, estimators):
            fitted_mean = model.named_steps["scale"].mean_
            np.testing.assert_allclose(fitted_mean, x[train].mean(axis=0))
            self.assertFalse(np.allclose(fitted_mean, x.mean(axis=0)))
            self.assertFalse(set(train) & set(validation))

    def test_synthetic_experiment_reports_reproducible_heldout_metrics(self):
        result = run_regression()
        second = run_regression()
        self.assertEqual(result.manifest, second.manifest)
        self.assertEqual(result.manifest["sample_counts"], {"development": 640, "heldout": 160})
        self.assertIn("not a housing", result.manifest["mode"])
        self.assertLess(result.manifest["heldout_metrics"]["ridge"]["mae"],
                        result.manifest["heldout_metrics"]["median_baseline"]["mae"])
        self.assertTrue(np.all(np.isfinite(result.prediction)))
        self.assertEqual(result.learning_curve[1].shape, (4, 5))


class VisionSplitTests(unittest.TestCase):
    def test_split_is_deterministic_and_leaves_test_order_unchanged(self):
        for case in ["mnist", "cifar10"]:
            with self.subTest(case=case):
                train = synthetic_images(case, seed=10)
                test = synthetic_images(case, seed=20, per_class=4)
                data = prepare_split(case, train, test)
                repeat = prepare_split(case, train, test)
                self.assertEqual(set(data.train_ids) | set(data.validation_ids), set(range(len(train[1]))))
                self.assertFalse(set(data.train_ids) & set(data.validation_ids))
                np.testing.assert_array_equal(data.train_ids, repeat.train_ids)
                np.testing.assert_array_equal(data.validation_ids, repeat.validation_ids)
                np.testing.assert_array_equal(data.y_test, test[1])
                np.testing.assert_array_equal(data.x_test, normalize_images(test[0], case))
                self.assertEqual(data.x_train.dtype, np.float32)
                self.assertGreaterEqual(float(data.x_train.min()), 0.0)
                self.assertLessEqual(float(data.x_train.max()), 1.0)
                self.assertEqual(data.x_train.shape[0], len(data.y_train))
                self.assertEqual(set(data.y_validation), set(range(10)))
                self.assertNotEqual(data.source_sha256, data.test_sha256)

    def test_invalid_images_labels_and_mode_rejected(self):
        with self.assertRaises(ValueError):
            normalize_images(np.zeros((2, 28, 28), dtype=np.float32), 'mnist')
        with self.assertRaises(ValueError):
            labels_1d([0, 10])
        with self.assertRaises(ValueError):
            load_vision_data('mnist', 'unexpected')
        np.testing.assert_array_equal(labels_1d(np.array([[0], [9]])), [0, 9])

    def test_synthetic_full_mode_injection_rejected(self):
        with self.assertRaises(ValueError):
            run_vision('mnist', mode='full', data=load_vision_data('mnist'))


@unittest.skipUnless(importlib.util.find_spec("tensorflow"), "Optional TensorFlow/Keras environment not installed")
class VisionModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        os.environ.setdefault("KERAS_BACKEND", "tensorflow")
        os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
        import keras
        cls.keras = keras

    def test_shapes_parameters_and_probabilities(self):
        for case, builder, dim, param_count in [("mnist", build_mnist_cnn, (28, 28, 1), 105866),
                                                ("cifar10", build_minivggnet, (32, 32, 3), 2170474)]:
            with self.subTest(case=case):
                self.keras.backend.clear_session()
                self.keras.utils.set_random_seed(42)
                model = builder()
                self.assertEqual(model.input_shape, (None, *dim))
                self.assertEqual(model.output_shape, (None, 10))
                self.assertEqual(model.count_params(), param_count)
                scores = np.asarray(model(np.zeros((2, *dim), dtype=np.float32), training=False))
                self.assertTrue(np.all(np.isfinite(scores)))
                np.testing.assert_allclose(scores.sum(axis=1), 1.0, atol=1e-6)
                if case == "cifar10":
                    self.assertEqual(sum(isinstance(layer, self.keras.layers.BatchNormalization) for layer in model.layers), 5)

    def test_full_cifar_requires_explicit_review(self):
        with patch.dict(os.environ, {"ML_CASE_CIFAR10_TERMS_ACK": "no"}):
            with self.assertRaisesRegex(ValueError, "Review CIFAR-10"):
                load_vision_data('cifar10', 'full')

    def test_train_validation_history_and_small_synthetic_heldout(self):
        for case in ["mnist", "cifar10"]:
            with self.subTest(case=case):
                result = run_vision(case, mode="smoke")
                self.assertEqual(result.manifest["selected_epoch"], 1)
                self.assertEqual(result.manifest["sample_counts"], {"train": 96, "validation": 24, "heldout": 40})
                self.assertEqual(set(result.history), {"accuracy", "loss", "val_accuracy", "val_loss"})
                self.assertEqual(result.confusion.sum(), 40)
                self.assertIn("synthetic smoke", result.manifest["evidence"])
                self.assertTrue(all(np.isfinite(value) for value in result.manifest["heldout_metrics"].values()))


if __name__ == '__main__':
    unittest.main()
