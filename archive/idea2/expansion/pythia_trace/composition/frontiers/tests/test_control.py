import json
import math
import unittest

import numpy as np

if __package__ and '.' in __package__:
    from .. import behavior, control
else:
    import behavior
    import control


def fixture(n_items, n_arms):
    rows = behavior.records()[:2*n_items]
    scores = np.zeros((len(rows), n_arms, 2))
    outside = np.full((len(rows), n_arms), -10.)
    return rows, scores, outside


def set_margins(inputs, item, arm, margins):
    """Set each order's correct-minus-incorrect gap, even if labels swap."""
    rows, scores, _ = inputs
    for order, margin in enumerate(margins):
        idx = 2*item + order
        label = 'AB'.index(rows[idx]['correct'])
        scores[idx, arm, label] = margin / 2
        scores[idx, arm, 1-label] = -margin / 2


class ControlTests(unittest.TestCase):
    def test_selects_one_arm_for_both_orders_against_strongest_rival(self):
        forecast = fixture(3, 28)
        for item in range(3):
            for arm, margins in enumerate([(30, 1), (4, 4), (3, 3), (-5, -2), (-4, -4)]):
                set_margins(forecast, item, arm, margins)
        forecast[2][::2, 1] = 3
        forecast[2][1::2, 4] = 3
        picks = control.choose(*forecast)
        for row in forecast[0][::2]:
            self.assertEqual(picks[row['item']], {'ab': {'correct': 1, 'foil': 4},
                                                  'full': {'correct': 2, 'foil': 3}})
        self.assertEqual(picks, json.loads(json.dumps(picks, allow_nan=False)))

    def test_clean_strata_outside_and_exact_budget(self):
        forecast = fixture(4, 28)
        # With all forecast margins tied, choose arm zero.
        picks = control.choose(*forecast)
        actual = fixture(4, 37)
        for item, clean in enumerate([(-1, -1), (1, 1), (1, -1), (1, 1)]):
            set_margins(actual, item, 0, clean)
        for item, after in enumerate([(1, 1), (-1, -1), (-1, -1), (1, 1)]):
            set_margins(actual, item, 9, after)
        set_margins(actual, 0, 8, (1, 1))   # last single
        set_margins(actual, 0, 10, (1, 1))  # arm 1
        set_margins(actual, 2, 36, (1, 1))  # last double
        actual[2][0, 9] = .5                # tie with an outside token
        scored = control.score(*actual, picks)
        metrics = scored['overall']['ab']['correct']
        expected = dict(n=4, eligible=2, reachable=2, successes=1, preserved=1,
                        all_hits=2, lost=1, clean_correct=2, post_correct=2,
                        fixes=1, harms=1, wrong_to_right=1, right_to_wrong=1,
                        net_accuracy_pp=0, clean_correct_orders=5, post_correct_orders=4,
                        net_order_accuracy_pp=-12.5, best_single=1)
        for key, value in expected.items():
            self.assertEqual(metrics[key], value, key)
        self.assertAlmostEqual(metrics['random1'], 3/28)
        expected9 = 1 - math.comb(26, 9)/math.comb(28, 9) + 9/28
        self.assertAlmostEqual(metrics['random9'], expected9)
        self.assertAlmostEqual(metrics['delta_vs_random9_pp'], 50*(1 - expected9))
        self.assertEqual(scored['overall']['full']['correct']['successes'], 0)
        self.assertEqual(scored['overall']['ab']['foil']['successes'], 2)
        self.assertEqual(scored['overall'], scored['by_family']['fact'])
        self.assertEqual(len(scored['items']), 4)
        self.assertEqual(scored, json.loads(json.dumps(scored, allow_nan=False)))

    def test_held_out_search_does_not_peek(self):
        actual = fixture(3, 37)
        for item, arm in enumerate([27, 26, 26]):
            set_margins(actual, item, 9+arm, (1, 1))
        scored = control.score(*actual, control.choose(*fixture(3, 28)))
        self.assertEqual(scored['overall']['ab']['correct']['greedy9'], 2)
        self.assertEqual(scored['overall']['ab']['correct']['reachable'], 3)
        interval = scored['overall']['ab']['correct']['delta_vs_random9_ci95_pp']
        np.testing.assert_allclose(interval, [-900/28, -900/28])

    def test_eligibility_and_invalid_inputs(self):
        actual = fixture(1, 37)
        set_margins(actual, 0, 0, (1, 1))
        picks = control.choose(*fixture(1, 28))
        metrics = control.score(*actual, picks)['overall']['ab']['correct']
        self.assertEqual(metrics['eligible'], 0)
        self.assertIsNone(metrics['delta_vs_random9_ci95_pp'])
        with self.assertRaises(ValueError):
            control.choose(*actual)
        actual[1][0, 9, 0] = np.nan
        with self.assertRaises(ValueError):
            control.score(*actual, picks)
        invalid = fixture(1, 28)
        invalid[0][1]['item'] = 'mismatched'
        with self.assertRaises(ValueError):
            control.choose(*invalid)
