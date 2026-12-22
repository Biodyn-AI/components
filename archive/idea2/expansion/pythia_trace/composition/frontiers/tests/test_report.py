import unittest
from report import summary, reliability


class Counting(unittest.TestCase):
    def test_denominators(self):
        def row(actual, pred, copy, winners):
            return dict(clean=1, actual=actual, pred=pred, copy=copy, single_winners=winners,
                        change=.25, residual=.1, actual_gap=.12, doc='d')
        rows = [row(3,3,1,[1,1]), row(2,3,2,[2,2]), row(1,1,3,[3,1]), row(1,2,2,[2,2])]
        m = summary(rows, {'d':'fiction'})
        self.assertEqual((m['n'], m['changes'], m['recovered'], m['false_calls']), (4,2,1,1))
        self.assertEqual((m['joint_only'], m['joint_recovered']), (1,1))
        self.assertEqual(m['gain_pp'], 25.)
        self.assertAlmostEqual(m['variance_explained'], .84)
        self.assertEqual(reliability(rows, [.05,.4,.06,.09])['errors'], 1)
