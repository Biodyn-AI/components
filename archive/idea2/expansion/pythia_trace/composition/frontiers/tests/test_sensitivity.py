import unittest
from sensitivity import audit_ranking


class SelectionTest(unittest.TestCase):
    def test_composition_of_selected_subset(self):
        rows = [dict(model='x', kind='head', size=2, pred=1, actual=1 if i < 2 else 2,
                     clean=1 if i == 0 else 2) for i in range(4)]
        self.assertEqual(audit_ranking(rows, [0,1,2,3]),
                         dict(alarms_in_safe_half=1, balanced_alarm_errors=.5))
