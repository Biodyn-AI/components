import math
import unittest

import numpy as np

from review_pairs import matched_strength, paired_report


def trial(doc, kind, before, after, hit=False, corrected=True):
    return dict(doc=doc, genre=doc[0], kind=kind, size=8, arm=list(range(8)), energy=1.,
                residual=before, higher=after, pair_sum=abs(before-after),
                clean=0, actual=1, pred=int(hit), corrected=int(corrected))


class PairSensitivity(unittest.TestCase):
    def test_larger_error_can_still_point_in_the_right_direction(self):
        # R = 1. Adding 3R overshoots, adding -R points away from the target.
        rows = [dict(trial('a', 'layer', 1, 2), pair_sum=3), trial('b', 'layer', 1, 2)]
        rows += [trial(d, 'head', 1, .2) for d in ('a', 'b')]
        layer = paired_report(rows, draws=20)[8]['layer']
        self.assertAlmostEqual(layer['projection'], .2)
        self.assertEqual(layer['worse'], 2)
        self.assertEqual(layer['worse_positive_projection'], 1)
        half = layer['half']
        self.assertAlmostEqual(half['pooled'], math.sqrt(1.25))
        self.assertAlmostEqual(half['vs_full'], math.sqrt(1.25)/2)
        self.assertEqual(half['improved'], 1)
        self.assertEqual(half['improved_vs_full'], 2)
        np.testing.assert_allclose(half['pooled_ci95'], math.sqrt(1.25))
        np.testing.assert_allclose(half['vs_full_ci95'], math.sqrt(1.25)/2)

    def test_matching_excludes_extrapolation_and_reuse(self):
        heads = [dict(trial(d, 'head', 1, .2), energy=e)
                 for d, e in zip('abcde', [1., 1.1, 1.15, 5., 8.])]
        blocks = [dict(trial(d, 'layer', 1, 2), energy=e)
                  for d, e in zip('abcde', [1.05, 2., 4., 5., 12.])]
        stats = matched_strength(heads, blocks)
        # First head and last block are outside mutual support [1.05, 8].
        self.assertEqual(stats['within_10pct_same_book_arm'], 2)
        self.assertEqual(stats['matched_pairs'], 2)
        self.assertAlmostEqual(stats['head_pooled'], .2)
        self.assertAlmostEqual(stats['layer_pooled'], 2.)
        self.assertEqual(matched_strength(heads[-1:], blocks[-1:])['matched_pairs'], 0)

    def test_outlier_can_reverse_pooled_result(self):
        rows = [trial(doc, 'layer', 2, 1) for doc in ('a1', 'a2', 'b1')]
        rows.append(trial('b2', 'layer', 2, 6, True, False))
        rows += [trial(r['doc'], 'head', 4, 1) for r in rows]
        metrics = paired_report(rows, draws=100)[8]
        block = metrics['layer']
        self.assertAlmostEqual(block['pooled'], math.sqrt(39/16))
        self.assertEqual(block['median'], .5)
        self.assertEqual(block['improved'], 3)
        self.assertEqual(block['leave_one_out']['min'], .5)
        self.assertEqual(block['leave_one_out']['below_one'], 1)
        self.assertEqual(block['leave_one_out']['min_omits'], 'b2')
        self.assertEqual((block['rescued'], block['spoiled']), (3, 1))
        self.assertEqual(metrics['head']['pooled_ci95'], [.25, .25])
        self.assertAlmostEqual(metrics['layer_minus_head']['point'], block['pooled']-.25)

    def test_resample_books_together_and_keep_genres(self):
        rows = [dict(trial(doc, kind, 2, y), arm=[arm]) for doc in ('a1', 'a2', 'b1')
                for kind in ('head', 'layer')
                for arm, y in enumerate((1, 1) if doc == 'b1' else (1, 3))]
        first = paired_report(rows, draws=100)[8]
        # All draws have two books from genre a and one from genre b.
        np.testing.assert_allclose(first['head']['pooled_ci95'], math.sqrt(22/24))
        self.assertEqual(first['layer_minus_head']['ci95'], [0., 0.])
        for r in rows:
            if r['doc'] == 'a1':
                r['higher'] *= 2
                r['pair_sum'] = abs(r['residual']-r['higher'])
        second = paired_report(rows, draws=100)[8]
        self.assertEqual(second['layer_minus_head']['ci95'], [0., 0.])
        self.assertGreater(np.ptp(second['head']['pooled_ci95']), 0.)
