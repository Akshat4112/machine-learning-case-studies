import unittest
import numpy as np
from ml_case_studies.rnn import forward


class RNNTests(unittest.TestCase):
    def test_independent_scalar_oracle(self):
        rng = np.random.default_rng(42)
        x = rng.normal(size=(2, 4, 3))
        w, u, b = rng.normal(size=(2, 3)), rng.normal(size=(2, 2)), rng.normal(size=(2,))
        h0 = rng.normal(size=(2, 2))
        expected = np.empty((2, 4, 2))
        for sample in range(2):
            h = h0[sample].copy()
            for t in range(4):
                h = np.array([np.tanh(sum(w[i, j] * x[sample, t, j] for j in range(3)) + sum(u[i, j] * h[j] for j in range(2)) + b[i]) for i in range(2)])
                expected[sample, t] = h
        actual, final = forward(x, w, u, b, h0)
        self.assertEqual(actual.shape, (2, 4, 2))
        np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=1e-12)
        np.testing.assert_allclose(final, expected[:, -1], atol=1e-12, rtol=1e-12)

    def test_default_and_empty_state(self):
        x = np.zeros((2, 0, 3))
        w = np.zeros((4, 3))
        u = np.eye(4)
        b = np.ones(4)
        outputs, last = forward(x, w, u, b)
        self.assertEqual(outputs.shape, (2, 0, 4))
        np.testing.assert_array_equal(last, np.zeros((2, 4)))
        h0 = np.ones((2, 4))
        _, last = forward(x, w, u, b, h0)
        np.testing.assert_array_equal(last, h0)

    def test_bad_shape_and_nonfinite_rejected(self):
        with self.assertRaises(ValueError):
            forward(np.zeros((1, 2, 3)), np.zeros((4, 2)), np.eye(4), np.zeros(4))
        with self.assertRaises(ValueError):
            forward(np.full((1, 2, 3), np.nan), np.zeros((4, 3)), np.eye(4), np.zeros(4))


if __name__ == "__main__":
    unittest.main()
