import unittest
import numpy as np
from study import response_errors, schedule


class StudyTest(unittest.TestCase):
    def test_blind_schedule(self):
        plan = list(range(8))
        self.assertEqual(schedule(plan, [(0, 3)], False), [[i] for i in plan])
        self.assertEqual(schedule(plan, [(0, 3)], True)[8:], [[0, 3]])

    def test_centered_error(self):
        expected = np.array([[1., 5., 4.], [1., 2., 3.]])
        actual = np.array([[1., 5., 4.], [3., 1., 2.]]) + 3.
        observed = response_errors(expected, actual, np.array([1., 2., 3.]))
        self.assertEqual(observed[0]['residual'], 0.)
        self.assertAlmostEqual(observed[1]['residual'], np.sqrt(2))
        self.assertEqual(observed[1]['actual'], 0)


class Optimizations(unittest.TestCase):
    def test_exact_top_two(self):
        from design import classify
        rng = np.random.default_rng(4331)
        for shape in [(34,), (3, 10), (6, 121)]:
            x = rng.integers(-2, 10, shape).astype('float32')
            original = x.copy()
            top = np.partition(x, -2, axis=-1)[..., -2:]
            winners, gaps = classify(x)
            np.testing.assert_array_equal(gaps, top[..., 1] - top[..., 0])
            np.testing.assert_array_equal(winners, original.argmax(-1))
            np.testing.assert_array_equal(original, x)

    def test_reduced_letters(self):
        from study import letter_scores
        from design import readout
        import torch
        x = torch.randn(4, 37, 101)
        expected = readout(x.numpy().copy(), [10, 22])
        ab, outside = letter_scores(x, [10, 22])
        np.testing.assert_array_equal(ab, expected[0])
        np.testing.assert_array_equal(outside, expected[1])
