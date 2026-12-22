from collections import Counter, defaultdict
import re
import unittest

if __package__ and '.' in __package__:
    from .. import behavior
else:
    import behavior


def question(row):
    """Read the actual test prompt independently of its generator."""
    stem, a, b, suffix = row['prompt'].splitlines()[-4:]
    assert a.startswith('A. ') and b.startswith('B. ') and suffix == 'Answer:'
    return stem, {'A': a[3:], 'B': b[3:]}


class BehaviorTests(unittest.TestCase):
    def test_size_and_balance(self):
        rows = behavior.records()
        self.assertEqual(rows, behavior.records())
        self.assertEqual(len({r['id'] for r in rows}), 192)
        self.assertEqual(len({r['prompt'] for r in rows}), 192)
        counts = Counter((r['family'], r['order'], r['correct']) for r in rows)
        self.assertEqual(counts, {(family, order, label): 16
                                  for family in ('fact', 'reasoning', 'semantic')
                                  for order in (0, 1) for label in 'AB'})

    def test_only_answers_swap(self):
        items = defaultdict(list)
        for row in behavior.records():
            self.assertTrue(row['prompt'].endswith('\nAnswer:'))
            items[row['item']].append(row)
        self.assertEqual(len(items), 96)
        for first, second in items.values():
            self.assertEqual((first['order'], second['order']), (0, 1))
            self.assertEqual(first['family'], second['family'])
            self.assertEqual(first['prompt'].splitlines()[:-3], second['prompt'].splitlines()[:-3])
            _, before = question(first)
            _, after = question(second)
            self.assertNotEqual(before['A'], before['B'])
            self.assertEqual(before, {'A': after['B'], 'B': after['A']})
            self.assertEqual(before[first['correct']], after[second['correct']])

    def test_arithmetic_answers(self):
        for row in behavior.records():
            if row['family'] != 'reasoning':
                continue
            stem, answers = question(row)
            a, op, b = re.fullmatch(r'What is (\d+) ([+-]) (\d+)\?', stem).groups()
            expected = int(a) + int(b) if op == '+' else int(a) - int(b)
            self.assertEqual(int(answers[row['correct']]), expected)
