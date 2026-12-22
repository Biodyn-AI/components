from itertools import combinations
import unittest

import numpy as np

from replicate_fit import alternatives, predict


def example(model='new'):
    edits = list(combinations(range(8), 2)) + list(combinations(range(8), 4))[:8] + [tuple(range(8))]
    rows, expected = [], []
    for kind in ('head', 'group', 'layer', 'neuron'):
        s = np.arange(1., 9.)**(2 if model == 'new' else 1) / 100
        for arm in edits:
            sizes = s[list(arm)]
            energy = np.linalg.norm(sizes)
            product = np.linalg.norm([x*y for x, y in combinations(sizes, 2)])
            rows.append(dict(model=model, id='prompt', kind=kind, first=arm[0], span=arm[-1]-arm[0],
                             closest=min(np.diff(arm)), arm=list(arm), size=len(arm),
                             strength=energy, energy=energy, interaction=product))
            expected.append([np.log(np.sqrt(1-(sizes.max()/energy)**2)), np.log(sizes.sum()/energy)])
    return rows, np.array(expected)


class Replication(unittest.TestCase):
    def test_scales_across_models_with_same_text(self):
        a, b = example(), example('other')
        rows, expected = a[0]+b[0], np.vstack([a[1], b[1]])
        np.testing.assert_allclose(alternatives(rows[::-1]), expected[::-1], atol=1e-11)

    def test_archive_inconsistency(self):
        rows, _ = example()
        with self.assertRaises(ValueError):
            alternatives(rows[1:])
        rows[-1]['interaction'] *= 1.1
        with self.assertRaises(ValueError):
            alternatives(rows)

    def test_blind_predictions(self):
        rows, _ = example()
        first = predict(rows, 20)
        self.assertEqual(set(first), {'control', 'augmented', 'tail', 'sum'})
        rev = predict(rows[::-1], 20)
        for k, values in first.items():
            self.assertEqual(values.shape, (148,))
            self.assertTrue(np.all(np.isfinite(values) & (values > 0)))
            np.testing.assert_allclose(values, rev[k][::-1])
        rows[0]['residual'] = 1.
        with self.assertRaises(ValueError):
            predict(rows, 20)
