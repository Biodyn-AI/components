import unittest

import numpy as np

from training_sensitivity import resample, refit, summarize


class TrainingSensitivity(unittest.TestCase):
    def test_strata_and_point_estimate(self):
        labels = ['a', 'b', 'a', 'b', 'b']
        weights = resample(labels, 120, np.random.default_rng(42))
        np.testing.assert_array_equal(weights[0], np.ones(5))
        self.assertEqual(weights.shape, (121, 5))
        np.testing.assert_array_equal(weights[:, [0, 2]].sum(axis=1), 2)
        np.testing.assert_array_equal(weights[:, [1, 3, 4]].sum(axis=1), 3)
        self.assertGreater(weights[1:].max(), 1)

    def test_weighted_fit_matches_explicitly_repeated_books(self):
        rng = np.random.default_rng(9)
        books = np.tile([0, 1, 2, 3], 8)
        x = np.column_stack([np.ones(len(books)), rng.normal(size=(len(books), 3))])
        y = rng.normal(size=len(books))
        counts = np.array([[1, 1, 1, 1], [0, 2, 1, 1], [0, 0, 0, 4]])
        beta, stats = refit(x, y, books, counts)
        for actual, w in zip(beta, counts):
            expanded = np.repeat(np.arange(len(books)), w[books])
            expected = np.linalg.lstsq(x[expanded], y[expanded], rcond=None)[0]
            np.testing.assert_allclose(actual, expected, atol=1e-12)
        self.assertEqual(stats['rank_deficient'], 0)

    def test_rank_deficiency_is_visible(self):
        x = np.array([[1., 0.], [1., 1.]])
        beta, stats = refit(x, np.array([4., 7.]), np.arange(2), np.array([[1, 1], [2, 0]]))
        self.assertEqual(stats['rank_deficient'], 1)
        np.testing.assert_allclose(beta, [[4., 3.], [4., 0.]])

    def test_weights_and_direction(self):
        # The control has a 2-fold error on doubles only. Each bootstrap row
        # below represents summed absolute log loss at three edit counts.
        totals = np.array([[28, 8, 1], [28, 8, 1], [28, 8, 1]])
        losses = np.array([[28, 0, 0], [0, 0, 0], [56, 0, 0]]) * np.log(2)
        report = summarize(losses, totals)
        self.assertAlmostEqual(report['control_over_augmented']['point'], 2**(28/37))
        equal = report['equal_size_control_over_augmented']
        self.assertAlmostEqual(equal['point'], 2**(1/3))
        self.assertEqual(equal['valid'], 2)
        np.testing.assert_allclose(equal['ci95'], np.percentile([1, 2**(2/3)], [2.5, 97.5]))
