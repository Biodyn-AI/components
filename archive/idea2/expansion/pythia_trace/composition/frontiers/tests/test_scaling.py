import unittest
from scaling import fit_scale, evaluate_scale, extrapolate


class ScalingTest(unittest.TestCase):
    def test_scale_and_larger_sets(self):
        rows = [dict(split='dev', size=2, interaction=x*x, residual=3*x*x, energy=x) for x in [1, 2, 3]]
        rows.append(dict(rows[0], size=4, residual=50))
        constants = fit_scale(rows)
        self.assertAlmostEqual(constants['interaction'], 3.)
        future = [dict(split='test', size=8, interaction=25, energy=5)]
        prediction = extrapolate(constants, future)
        self.assertAlmostEqual(prediction['interaction'][0], 75)
        future[0]['residual'] = 75
        metrics = evaluate_scale(future, prediction)
        self.assertAlmostEqual(metrics['interaction']['factor'], 1.)
        self.assertGreater(metrics['energy']['factor'], 1.)
        with self.assertRaises(ValueError):
            fit_scale(future)
