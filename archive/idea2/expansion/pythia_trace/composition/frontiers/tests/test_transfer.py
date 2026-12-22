import unittest
from transfer import cross_fit, quota_errors
from test_risk import example


class CrossModelTest(unittest.TestCase):
    def test_opposite_model_only(self):
        dev = [dict(example(i), pred=6, actual=(5 if i % 2 else 6)) for i in range(32)]
        test = [dict(r, split='test', doc='fresh') for r in dev[:2]]
        for r in test:
            del r['actual']
        cross = cross_fit(dev, test)
        self.assertGreater(cross['scores'][0], .9)
        self.assertLess(cross['scores'][1], .1)

    def test_quota_in_each_group(self):
        rows = [dict(example(i), actual=5, size=2) for i in range(8)]
        self.assertEqual(quota_errors(rows, [0, 5]*4), 2)
