import unittest
from increment import magnitude_interval


class Comparison(unittest.TestCase):
    def test_paired_factors(self):
        rows = [dict(doc=str(i), genre='a' if i%2 else 'b', residual=1.,
                     scale=dict(interaction=2.,power=3.,square=6.)) for i in range(8)]
        r = magnitude_interval(rows)
        self.assertAlmostEqual(r['power']['ratio'], 1.5)
        self.assertAlmostEqual(r['square']['ci95'][0],3.)
