import unittest

import numpy as np

from tree_check import fit_forests, forecast, compare


class AlternativeRegressor(unittest.TestCase):
    def test_paired_article_factors(self):
        rows = [dict(doc=k, residual=1.) for k in ('a', 'b', 'c')]
        factors = compare(rows, np.log([[1., 1.], [2., 1.], [4., 1.]]))
        self.assertAlmostEqual(factors['control'], 2.)
        self.assertAlmostEqual(factors['balance'], 1.)
        self.assertAlmostEqual(factors['ratio']['point'], 2.)
        self.assertEqual(factors['ratio']['valid'], 2000)

    def test_pairing_guards(self):
        with self.assertRaises(ValueError):
            forecast([dict(actual=2, split='test')], 12, {})
        with self.assertRaises(ValueError):
            fit_forests([([dict(split='test')], 12)])

    def test_balance_is_the_only_signal(self):
        try:
            from sklearn.ensemble import RandomForestRegressor
        except ImportError:
            self.skipTest('Optional random forest environment required')
        def pair(x):
            return dict(kind='head', size=2, first=1, span=2, closest=2,
                        energy=1., strength=1., interaction=x)
        train = [dict(pair(x), split='dev', residual=x)
                 for x in (.1,.4) for _ in range(32)]
        fits = fit_forests([(train, 12)])
        predicted = forecast([dict(pair(x), split='test') for x in (.4,.1)], 12, fits)
        np.testing.assert_allclose(predicted[:, 1], np.log([.4,.1]), atol=1e-8)
        self.assertEqual(predicted[0, 0], predicted[1, 0])
