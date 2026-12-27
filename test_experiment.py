import unittest

import numpy as np

from experiment import augment, predict, shift, split_data


class ShiftTests(unittest.TestCase):
    def test_directions_and_no_wrap(self):
        x = np.zeros((1, 64))
        x[0, 27] = 1
        for d, pos in {"left":26, "right":28, "up":19, "down":35}.items():
            self.assertEqual(np.flatnonzero(shift(x, d)).tolist(), [pos])
        for d, pos in {"left":0, "up":0, "right":63, "down":63}.items():
            self.assertFalse(shift(np.eye(64)[[pos]], d).any())

    def test_label_alignment(self):
        (X, y), (v, _), (t, _) = split_data()
        self.assertEqual([len(X), len(v), len(t)], [1077, 360, 360])
        a, b = augment(X, y)
        self.assertEqual(len(a), 5385)
        np.testing.assert_array_equal(a[len(X):2*len(X)], shift(X, "left"))
        np.testing.assert_array_equal(b[len(X):2*len(X)], y)

    def test_matches_direct_distance(self):
        (X, y), (v, _), _ = split_data()
        expected = []
        for sample in v[:70]:
            idx = np.argsort(((X-sample)**2).sum(axis=1), kind="stable")[:3]
            expected.append(np.bincount(y[idx]).argmax())
        np.testing.assert_array_equal(predict(X, y, v[:70]), expected)

    def test_invalid_k(self):
        with self.assertRaises(ValueError):
            predict(np.zeros((1, 64)), np.array([0]), np.zeros((1, 64)), 2)


if __name__ == "__main__":
    unittest.main()
