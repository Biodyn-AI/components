import unittest

import numpy as np

from measure_small_batches import restrict_batch


class BatchPlan(unittest.TestCase):
    def test_exact_row_order_and_unchanged_singles(self):
        calls = []
        def evaluate(model, ids, arms, cached=False):
            calls.append((len(arms), cached))
            return np.array(arms)[:, None]
        run = restrict_batch(evaluate)
        for size in (1, 33, 148):
            rows = list(range(size))
            self.assertEqual(run(None, None, rows, cached=size>1).ravel().tolist(), rows)
        self.assertEqual(calls, [(1, False), (33, True)]+[(37, True)]*4)
