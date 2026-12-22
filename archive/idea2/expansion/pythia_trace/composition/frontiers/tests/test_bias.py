import unittest
import numpy as np
from bias import explain


class PairedMargins(unittest.TestCase):
    def test_exact_rescue(self):
        # Fixes driven respectively by bias alone, content alone, both required or either.
        before = np.array([[6,-4],[0,-4],[7,-5],[6,-4]])
        after = np.array([[2,2],[5,1],[5,1],[7,7]])
        counts = explain(before, after)
        self.assertEqual(counts['n'], 4)
        self.assertEqual([counts[key] for key in ('bias_only','content_only','both_needed','either')], [1]*4)
