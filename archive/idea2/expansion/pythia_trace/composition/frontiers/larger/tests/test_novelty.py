import math
import unittest
from novelty_checks import aggregate, factor_ratios, switch_comparison


class NoveltyChecks(unittest.TestCase):
    def test_paired_log_errors_by_book(self):
        rows = [dict(doc=str(i), genre='a' if i < 2 else 'b', residual=1.)
                for i in range(4) for _ in range(2)]
        forecasts = dict(rss=[2.]*8, alternative=[.25]*8)
        ratio = factor_ratios(rows, forecasts)['alternative']
        self.assertAlmostEqual(ratio['point'], 2.)
        for endpoint in ratio['ci95']:
            self.assertAlmostEqual(endpoint, 2.)

    def test_pair_forecasts_only(self):
        # Six identical pair forecasts of 2. A distractor belongs to another text.
        pairs = {('a', 'head', i, j): 2. for i in range(4) for j in range(i+1, 4)}
        pairs['b', 'head', 0, 1] = 90.
        row = dict(id='a', kind='head', arm=[0, 1, 2, 3])
        forecasts = aggregate(row, pairs)
        self.assertAlmostEqual(forecasts['rss'], math.sqrt(24))
        self.assertEqual(forecasts['sum'], 12)
        self.assertEqual(forecasts['max'], 2)
        row['arm'] = [0, 1]
        self.assertEqual(set(aggregate(row, pairs).values()), {2.})

    def test_competing_rankings_exclude_stable_forecasts(self):
        # Equal gap. Squared energy prefers the mistake, product prefers the hit.
        rows = [dict(model='smol', kind='head', size=2, clean=0, pred=1, actual=i,
                     doc=str(i), genre='a', energy=2+i, gap=1.,
                     scores=dict(interaction=1.5-i, margin=-1.)) for i in (0, 1)]
        rows.append(dict(rows[0], pred=0, energy=.1))
        report = switch_comparison(rows, draws=15)
        self.assertEqual(report['n'], 2)
        self.assertEqual(report['matched_accuracy'], dict(margin=.5, square=0., product=1.))
        self.assertEqual(report['product_minus_square']['matched']['point'], 1.)
