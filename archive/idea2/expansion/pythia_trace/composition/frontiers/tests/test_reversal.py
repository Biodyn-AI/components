import unittest
from test_control import fixture, set_margins
from reversal import first_order, evaluate


class UnseenOrder(unittest.TestCase):
    def test_blind_second_order(self):
        forecast = fixture(2, 28)
        set_margins(forecast, 0, 0, (1, 200))
        set_margins(forecast, 0, 1, (4, -10))
        arms = first_order(*forecast)
        self.assertEqual(arms['ab']['correct'], [1, 0])
        actual = fixture(2, 37)
        set_margins(actual, 0, 0, (-1, 1))
        set_margins(actual, 0, 10, (5, -4))
        set_margins(actual, 1, 0, (-1, -3))
        set_margins(actual, 1, 9, (1, 2))
        m = evaluate(*actual, arms)['ab']['correct']
        self.assertEqual((m['seen'], m['unseen'], m['both']), (2,1,1))
        self.assertEqual((m['unseen_fixes'], m['unseen_losses']), (1,1))
