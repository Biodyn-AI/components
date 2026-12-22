from types import SimpleNamespace
import unittest
import numpy as np
from design import atoms, combinations_for, add_shifts, readout, classify, text_forecasts


class DesignTest(unittest.TestCase):
    def test_matched_order_and_draw(self):
        cfg = SimpleNamespace(num_hidden_layers=28, num_attention_heads=16, intermediate_size=3072)
        for kind, width in [('head', 2), ('group', 384), ('layer', 0), ('neuron', 1)]:
            plan = atoms('smol', 'item', kind, cfg, list(range(28)))
            self.assertEqual(len(set(x[1] for x in plan)), 8)
            self.assertEqual(plan, atoms('smol', 'item', kind, cfg, list(range(28))))
            for _, block, indices in plan:
                self.assertEqual(len(set(indices)), width)
                if kind == 'neuron':
                    self.assertEqual(indices, [block])
        for item in ['a', 'b']:
            arms = combinations_for('smol', item)
            self.assertEqual([len(a) for a in arms], [2]*28 + [4]*8 + [8])
            self.assertEqual(len(set(arms)), 37)

    def test_combined_threshold_and_readout(self):
        clean = np.array([4., 3., 1., 0.])
        single = np.array([[4., 3.75, 0., 0.], [4., 3.5, 0., 0.]])
        pred = add_shifts(clean, single, [(0, 1)])
        np.testing.assert_array_equal(pred, [[4., 4.25, -1., 0.]])
        ab, outside = readout(pred, [1, 2])
        np.testing.assert_array_equal(ab, [[4.25, -1.]])
        np.testing.assert_array_equal(outside, [4.])
        self.assertEqual(classify(pred), ([1], [0.25]))
        ex = dict(id='x', doc='y', split='test')
        plan = [('head', 0, [0, 1]), ('head', 5, [1, 2])]
        row, = text_forecasts(ex, 'qwen', 'head', plan, [(0, 1)], clean, single)
        self.assertEqual((row['pred'], row['clean'], row['copy'], row['closest']), (1, 0, 0, 5))
        self.assertAlmostEqual(row['interaction'], np.std(single[0]-clean)*np.std(single[1]-clean))
        self.assertNotIn('actual', row)
