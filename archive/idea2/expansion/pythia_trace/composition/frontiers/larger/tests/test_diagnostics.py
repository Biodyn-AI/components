import unittest
from itertools import combinations
import numpy as np
from diagnostics import response, strength_metrics, interaction_metrics


class ResidualTest(unittest.TestCase):
    def test_quadratic_cubic_and_mixing(self):
        # Orthogonal, zero-mean vectors of unit RMS.
        v = np.array([1.,-1.,1.,-1.])
        w = np.array([1.,1.,-1.,-1.])
        def trial(t):
            singles = np.array([t*v]*4)
            doubles = np.array([2*t*v+t*t*v]*6)
            total = 4*t*v + 6*t*t*v + 4*t**3*w
            return np.vstack([singles,doubles,total])
        info = strength_metrics(np.zeros(4),trial(.5))
        self.assertAlmostEqual(info['pair_sum'],1.5)
        self.assertAlmostEqual(info['higher'],.5)
        self.assertAlmostEqual(info['residual'],np.sqrt(2.5))
        result = interaction_metrics(np.zeros(4),v+w,v)
        self.assertAlmostEqual(result['changing_write'],1)
        self.assertAlmostEqual(result['curvature'],1)
        self.assertAlmostEqual(result['cross'],0)
        x = trial(1)
        arms = list(combinations(range(4),2)) + [tuple(range(4))]
        records = response(np.zeros(4), x[:4], x[4:], arms)
        self.assertAlmostEqual(records[-1]['higher'],4)
        self.assertAlmostEqual(records[-1]['quadrature'],np.sqrt(6))
        self.assertEqual(records[-1]['actual'],0)

    def test_cancellation(self):
        a = np.array([0.,0.])
        d = interaction_metrics(a,a,np.array([1.,-1.]))
        self.assertAlmostEqual(d['cross'],-2.)
