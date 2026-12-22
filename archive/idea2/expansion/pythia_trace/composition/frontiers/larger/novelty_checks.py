"""Post hoc controls for the literature review. Reads verified archives only."""
from itertools import combinations
import json
from math import hypot

import numpy as np

from analysis_large import _paired, quota_errors
from scaling import evaluate_scale
from summarize import HERE, cases


def aggregate(row, pairs):
    # All three rules agree on doubles and use the same frozen multiplier.
    values = [pairs[row['id'], row['kind'], i, j] for i, j in combinations(row['arm'], 2)]
    return dict(rss=hypot(*values), sum=sum(values), max=max(values))


def switch_comparison(rows, draws=2000):
    idx = np.array([i for i, r in enumerate(rows) if r['pred'] != r['clean']])
    switches = [rows[i] for i in idx]
    scores = dict(margin=np.array([r['scores']['margin'] for r in switches]),
                  square=np.array([r['energy']**2 / (r['gap'] + 1e-6) for r in switches]),
                  product=np.array([r['scores']['interaction'] for r in switches]))
    matched = {name: 1 - 2*quota_errors(switches, s)/len(idx) for name, s in scores.items()}
    report = dict(n=len(idx), matched_accuracy=matched)
    # The existing bootstrap calls its two arguments 'full' and 'margin'.
    for baseline in ('square', 'margin'):
        contrast = dict(full=scores['product'], margin=scores[baseline])
        report['product_minus_' + baseline] = _paired(rows, idx, contrast, draws)
    return report


def factor_ratios(rows, forecasts):
    """Alternative error factor divided by RSS error factor, paired by book."""
    observed = np.array([r['residual'] for r in rows])
    loss = {k: np.abs(np.log(values / observed)) for k, values in forecasts.items()}
    docs, groups = np.unique([r['doc'] for r in rows], return_inverse=True)
    genres = {r['doc']: r['genre'] for r in rows}
    rng = np.random.default_rng(59128)
    counts = np.zeros((2000, len(docs)), dtype=int)
    for genre in sorted(set(genres.values())):
        ix = [i for i, d in enumerate(docs) if genres[d] == genre]
        counts[:, ix] = rng.multinomial(len(ix), np.full(len(ix), 1/len(ix)), len(counts))
    ratios = {}
    for key, errors in loss.items():
        if key == 'rss':
            continue
        delta = errors - loss['rss']
        samples = (counts @ np.bincount(groups, delta)) / (counts @ np.bincount(groups))
        ratios[key] = dict(point=float(np.exp(delta.mean())),
                           ci95=np.exp(np.quantile(samples, [.025, .975])).tolist())
    return ratios


def compare(rows):
    # Use predicted scales for constituent pairs. No measured pair outcomes enter.
    pairs = {(r['id'], r['kind'], *r['arm']): r['scale']['interaction']
             for r in rows if r['size'] == 2}
    scales = {}
    for size in (2, 4, 8):
        sample = [r for r in rows if r['size'] == size]
        predictions = [aggregate(r, pairs) for r in sample]
        forecasts = {k: [p[k] for p in predictions] for k in ('rss', 'sum', 'max')}
        np.testing.assert_allclose(forecasts['rss'], [r['scale']['interaction'] for r in sample],
                                   rtol=1e-12, atol=0)
        forecasts['power'] = [r['scale']['power'] for r in sample]
        metrics = evaluate_scale(sample, forecasts)
        scales[size] = dict(n=len(sample), factors={k: v['factor'] for k, v in metrics.items()},
                            ratios_to_rss=factor_ratios(sample, forecasts))
    return dict(magnitude=scales, switches=switch_comparison(rows))


if __name__ == '__main__':
    print(json.dumps({tag: compare(cases(HERE/'results'/tag))
                      for tag in ('smol_large', 'qwen_large')}, indent=2, allow_nan=False))
