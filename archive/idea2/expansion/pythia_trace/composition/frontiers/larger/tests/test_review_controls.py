import unittest

import numpy as np

from review_controls import predict, summarize, sensitivity


class ConditionalComparison(unittest.TestCase):
    def test_scale_and_floor(self):
        rows = [dict(residual=y, noop=.1, scale={'power': 2., 'interaction': 4.}) for y in (1., 4.)]
        stats = sensitivity(rows, dict(control=np.array([1., 8.])))
        self.assertEqual(stats['excluded'], 1)
        self.assertEqual(stats['raw']['frozen']['mae'], 1.5)
        self.assertAlmostEqual(stats['raw']['control']['rmse'], np.sqrt(8.))
        self.assertEqual(stats['above_floor_factors']['frozen'], 1.)
        self.assertEqual(stats['above_floor_factors']['power'], 2.)

    def test_known_signal_and_relative_depth(self):
        # The target has twice as many layer intervals. Different kinds and counts
        # have different intercepts. Only 'head' needs the concentration feature.
        dev, target, truth = [], [], []
        rng = np.random.default_rng(42)
        for size in (2, 4):
            for kind in ('head', 'layer'):
                for split, count, step in [('dev', 40, 1), ('test', 6, 2)]:
                    for _ in range(count):
                        first, span, closest = rng.integers([0, 5, 1], [4, 9, 3])
                        energy, relative, balance = rng.uniform([.2, .5, .05], [2, 1.2, .45])
                        row = dict(model='smol', kind=kind, size=size, split=split, doc=split,
                                   first=step*first, span=step*span, closest=step*(span if size == 2 else closest),
                                   energy=energy, strength=energy*relative, interaction=energy**2*balance)
                        residual = size*energy**2*relative*np.exp((first-span+row['closest']/step)/12)
                        if kind == 'head':
                            residual *= balance
                        if split == 'dev':
                            dev.append(dict(row, residual=residual))
                        else:
                            target.append(row)
                            truth.append(residual)
        y = predict(dev, target, (13, 25))
        np.testing.assert_allclose(y['augmented'], truth)
        layer = np.array([r['kind']=='layer' for r in target])
        np.testing.assert_allclose(y['control'][layer], np.asarray(truth)[layer])
        self.assertFalse(np.allclose(y['control'], truth))

    def test_reject_leakage(self):
        dev = dict(doc='a', split='dev', model='smol', residual=1.)
        test = dict(doc='b', split='test', model='smol')
        for train, held in [(dict(dev, split='test'), test), (dev, dict(test, doc='a')),
                            (dev, dict(test, residual=1.)), (dev, dict(test, model='qwen'))]:
            with self.assertRaises(ValueError):
                predict([train], [held], (32, 24))

    def test_ratio_direction_and_book_pairing(self):
        rows = [dict(kind='head', size=2, doc=str(i), genre='a', residual=1.,
                     scale={'interaction': .5}) for i in range(3) for _ in range(2)]
        stats = summarize(rows, dict(control=np.full(6, 6.), augmented=np.full(6, 2.)))
        self.assertAlmostEqual(stats['factors']['frozen'], 2.)
        self.assertAlmostEqual(stats['control_over_augmented']['point'], 3.)
        np.testing.assert_allclose(stats['control_over_augmented']['ci95'], [3., 3.])
