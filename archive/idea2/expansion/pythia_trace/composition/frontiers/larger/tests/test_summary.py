import unittest
from summarize import slopes, pair_checks, path_checks


class PoolingTests(unittest.TestCase):
    def test_orders_and_floor(self):
        def example(noop):
            return dict(noop=noop,endpoint=0,fractions=[
                dict(t=t, residual=t**2, pair_sum=t**2, higher=t**3) for t in [.125,.25,.5,1]])
        reports = slopes([example(.01),example(0.)])
        self.assertEqual(reports[0]['residual']['resolved'],1)
        self.assertEqual(reports[0]['residual']['median'],2.)
        self.assertEqual(reports[1]['higher']['median'],3.)
        self.assertEqual(reports[2]['higher']['resolved'],2)

    def test_energy_ratios(self):
        r = dict(pair_sum=4.,quadrature=2.,residual=5.,higher=1.,
                 clean=0,pred=1,corrected=0,actual=0,interaction=1.)
        s = pair_checks([r,dict(r,residual=1.,higher=5.)])
        self.assertEqual(s['alignment'],2.)
        self.assertEqual(s['relative_higher'],1.)
        self.assertEqual(s['net'],2)
        r = dict(changing_write=1.,curvature=1.,cross=-1.,residual=1.)
        self.assertEqual(path_checks([r])['cosine'],-.5)
