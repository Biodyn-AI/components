import unittest

from decision_checks import check_budget, energy_match, switch_counts


class DecisionChecks(unittest.TestCase):
    def test_budget_gap_ordering_and_ties(self):
        # The smallest gap is a tie. The control favors a correct choice.
        # The augmented ratio finds the error even though a larger scale exists.
        rows = [dict(doc=str(doc), kind='head', size=2, pred=0, actual=int(i==1),
                     residual=1., tv=.1, gap=g, scale=dict(control=c, augmented=a))
                for doc in (1, 2)
                for i, (g, c, a) in enumerate([(1., 3., 1.), (1., 2., 2.),
                                                (4., 1., 4.), (9., 1., 6.)])]
        stats = check_budget(rows+[dict(size=8)])
        self.assertEqual(stats['verified'], 2)
        self.assertEqual(stats['found'], dict(gap=1., control=0., augmented=2.))
        self.assertEqual(stats['augmented_minus_gap']['ci95'], [1., 1.])
        self.assertEqual(stats['augmented_minus_control']['ci95'], [2., 2.])

    def test_exact_destinations_and_false_calls(self):
        rows = [dict(clean=0, actual=actual, pred=p, copy=c, single_winners=[0,c])
                for actual, p, c in [(0,0,1), (2,2,0), (3,1,3), (2,2,3)]]
        stats = switch_counts(rows)
        self.assertEqual(stats['true_switches'], 3)
        self.assertEqual(stats['copy_recovered'], 1)
        self.assertEqual(stats['copy_false_calls'], 1)
        self.assertEqual(stats['recovered'], 2)
        self.assertEqual((stats['joint_only'], stats['joint_recovered']), (1, 1))

    def test_symmetric_match_and_required_pairing(self):
        rows = [dict(doc=str(i), arm=list(range(8)), size=8, kind=k, energy=e if k=='layer' else 1.)
                for k in ('head', 'layer') for i,e in enumerate([.5, 1.05, 2.])]
        stats = energy_match(rows)
        self.assertAlmostEqual(stats['median_block_over_head'], 1.05)
        self.assertEqual(stats['within_1_1x'], 1)
        with self.assertRaises(ValueError):
            energy_match(rows[:-1])
