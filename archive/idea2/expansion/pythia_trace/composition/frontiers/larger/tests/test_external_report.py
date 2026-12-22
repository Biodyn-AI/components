import unittest

import numpy as np

from external_report import magnitude, budget, switches, correction


class ExternalReport(unittest.TestCase):
    def test_scale_and_paired_article_bootstrap(self):
        rows = [dict(doc=str(i), residual=1., scale=dict(control=4., augmented=.5,
                     tail=8., sum=1., frozen=.25)) for i in range(3) for _ in range(2)]
        stats = magnitude(rows)
        self.assertAlmostEqual(stats['factors']['augmented'], 2.)
        self.assertAlmostEqual(stats['rmse']['control'], 3.)
        self.assertAlmostEqual(stats['ratio_to_augmented']['control']['point'], 2.)
        self.assertAlmostEqual(stats['pct_log_reduction']['control']['point'], 50.)
        np.testing.assert_allclose(stats['ratio_to_augmented']['tail']['ci95'], [4., 4.])

    def test_quarter_per_cell_with_tied_control(self):
        # The two books have different scales but identical within-book shares.
        rows = [dict(doc=str(d), size=4, kind='layer', residual=x*d, tv=(5-x)/10,
                     pred=0, actual=int(x==4), scale=dict(control=1., augmented=x*d))
                for d in (1, 100) for x in range(1, 5)]
        stats = budget(rows)
        self.assertEqual(stats['verified'], 2)
        self.assertEqual(stats['control'], stats['random'])
        self.assertAlmostEqual(stats['augmented']['rms_share'], .4)
        self.assertAlmostEqual(stats['augmented']['tv_share'], .1)
        self.assertEqual(stats['augmented']['errors_found'], 2)
        np.testing.assert_allclose(stats['augmented_minus_control']['tv_share']['ci95'], [-.15, -.15])

    def test_predicted_changes_reranked_and_conditional(self):
        rows = [dict(doc='a', size=2, kind=k, clean=0, pred=1, actual=i, gap=1.,
                     energy=b+i, interaction=b+1-i)
                for k, b in [('head', 1.), ('layer', 10.)] for i in (0, 1)]
        rows += [dict(rows[0], pred=0, actual=2)]
        stats = switches(rows)
        self.assertEqual((stats['true_switches'], stats['recovered'], stats['false_calls']), (3, 2, 2))
        self.assertEqual(stats['predicted_switches'], 4)
        self.assertEqual(stats['half_precision'], dict(product=1., square=0.))
        self.assertEqual(stats['product_minus_square']['ci95'], [1., 1.])

    def test_pooled_rms_not_average_of_ratios(self):
        rows = [dict(doc=str(i), actual=1, clean=0, pred=0, half_choice=1, corrected=i,
                     residual=2., half_norm=1., higher=3.*i) for i in (0, 1)]
        stats = correction(rows)
        self.assertAlmostEqual(stats['rms']['full'], 3/np.sqrt(2))
        change = stats['half_vs_full']
        self.assertAlmostEqual(change['rms_ratio']['point'], np.sqrt(2)/3)
        self.assertEqual(change['accuracy_gain']['point'], .5)
        self.assertEqual((change['changed'], change['fixed'], change['broke']), (1, 1, 0))
