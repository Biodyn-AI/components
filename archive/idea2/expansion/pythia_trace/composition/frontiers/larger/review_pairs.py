"""Exploratory sensitivity of adding measured pair interactions to the forecast."""
import json
from math import hypot
import numpy as np

from summarize import HERE, cases


def interval(samples):
    return np.percentile(samples, [2.5, 97.5]).tolist()


def matched_strength(heads, blocks):
    """Compare same-arm support, then match by E across books as a sensitivity check."""
    layer = {(r['doc'], tuple(r['arm'])): r['energy'] for r in blocks}
    relative = np.array([layer[r['doc'], tuple(r['arm'])]/r['energy'] for r in heads])
    report = dict(within_10pct_same_book_arm=int((np.maximum(relative, 1/relative) <= 1.1).sum()),
                  layer_over_head_median=np.median(relative))
    lo = max(min(r['energy'] for r in cell) for cell in (heads, blocks))
    hi = min(max(r['energy'] for r in cell) for cell in (heads, blocks))
    # Sort inside common support. Greedily pair the first feasible rows, no reuse.
    h, b = [sorted((r for r in cell if lo <= r['energy'] <= hi), key=lambda r: r['energy'])
            for cell in (heads, blocks)]
    matched = []
    i = j = 0
    while i < len(h) and j < len(b):
        x, y = h[i]['energy'], b[j]['energy']
        if y > 1.1*x:
            i += 1
        elif x > 1.1*y:
            j += 1
        else:
            matched.append((h[i], b[j]))
            i += 1
            j += 1
    report.update(matched_pairs=len(matched), head_overlap=len(h), layer_overlap=len(b))
    for kind, cell in zip(('head','layer'), zip(*matched)):
        report[kind+'_books'] = len({r['doc'] for r in cell})
        report[kind+'_pooled'] = (hypot(*(r['higher'] for r in cell)) /
                                  hypot(*(r['residual'] for r in cell)))
        report[kind+'_median'] = np.median([r['higher']/r['residual'] for r in cell])
    return report


def summarize(rows, docs, boot):
    # The design has the same number of trials in each book for a given cell.
    groups = {doc: [] for doc in docs}
    for r in rows:
        groups[r['doc']].append(r)
    if len(set(map(len, groups.values()))) != 1:
        raise ValueError('Expected balanced observations per book')
    def matrix(key):
        return np.array([[r[key] for r in group] for group in groups.values()], float)
    before, after = matrix('residual'), matrix('higher')
    if np.any(before <= 0):
        raise ValueError('Relative error requires positive initial residuals')
    x, y = (before**2).sum(axis=1), (after**2).sum(axis=1)
    # If T = R - B, then 2<R,B> = ||R||^2 + ||B||^2 - ||T||^2.
    # Projecting R onto B describes the direction of the correction after observing R.
    pair_sq = matrix('pair_sum')**2
    inner = (before**2 + pair_sq - after**2)/2
    projection_samples = inner.sum(axis=1)[boot].sum(axis=1)/pair_sq.sum(axis=1)[boot].sum(axis=1)
    pooled = np.sqrt(y.sum()/x.sum())
    samples = np.sqrt(y[boot].sum(axis=1)/x[boot].sum(axis=1))
    leave_out = np.sqrt((y.sum()-y)/(x.sum()-x))
    ratios = after/before
    correct = np.array([r['pred']==r['actual'] for r in rows])
    fixed = np.array([r['corrected']==r['actual'] for r in rows])
    changed = np.array([r['clean']!=r['actual'] for r in rows])
    stats = dict(n=len(rows), books=len(docs), pooled=pooled, pooled_ci95=interval(samples),
                 median=np.median(ratios), median_ci95=interval(np.median(ratios[boot], axis=(1,2))),
                 improved=int((after < before).sum()),
                 projection=inner.sum()/pair_sq.sum(), projection_ci95=interval(projection_samples),
                 worse=int((after > before).sum()),
                 worse_positive_projection=int(((after > before) & (inner > 0)).sum()),
                 improved_fraction_ci95=interval((ratios[boot] < 1).mean(axis=(1,2))),
                 leave_one_out=dict(min=leave_out.min(), max=leave_out.max(),
                                    min_omits=docs[leave_out.argmin()],
                                    below_one=int((leave_out < 1).sum())),
                 before_hits=int(correct.sum()), after_hits=int(fixed.sum()),
                 rescued=int((~correct & fixed).sum()), spoiled=int((correct & ~fixed).sum()),
                 switches=int(changed.sum()), before_switch_hits=int(correct[changed].sum()),
                 after_switch_hits=int(fixed[changed].sum()))
    if rows[0]['size'] == 8 and rows[0]['kind'] in ('head', 'layer'):
        # A fixed half step. Archived norms suffice for midpoint length, not token rank.
        half_sq = (before**2 + after**2)/2 - pair_sq/4
        h = half_sq.sum(axis=1)
        half_samples = np.sqrt(h[boot].sum(axis=1)/x[boot].sum(axis=1))
        stats['half'] = dict(pooled=np.sqrt(h.sum()/x.sum()), pooled_ci95=interval(half_samples),
                             vs_full=np.sqrt(h.sum()/y.sum()), vs_full_ci95=interval(half_samples/samples),
                             median=np.median(np.sqrt(half_sq)/before),
                             improved=int((half_sq < before**2).sum()),
                             improved_vs_full=int((half_sq < after**2).sum()))
    return stats, samples


def paired_report(rows, draws=2000):
    # Use the same stratified book draws for each edit kind and edit count.
    genres = {r['doc']: r['genre'] for r in rows}
    docs = sorted(genres)
    rng = np.random.default_rng(59128)
    boot = np.empty((draws, len(docs)), dtype=int)
    for genre in sorted(set(genres.values())):
        indices = [i for i, d in enumerate(docs) if genres[d] == genre]
        boot[:, indices] = rng.choice(indices, (draws, len(indices)))
    report = {}
    for size in sorted({r['size'] for r in rows if r['size'] > 2}):
        stats, samples = {}, {}
        cells = {kind: [r for r in rows if r['size'] == size and r['kind'] == kind]
                 for kind in sorted({r['kind'] for r in rows})}
        for kind, cell in cells.items():
            stats[kind], samples[kind] = summarize(cell, docs, boot)
        stats['strength_match'] = matched_strength(cells['head'], cells['layer'])
        stats['layer_minus_head'] = dict(point=stats['layer']['pooled']-stats['head']['pooled'],
                                         ci95=interval(samples['layer']-samples['head']))
        report[size] = stats
    return report


if __name__ == '__main__':
    tags = ('smol_small', 'smol_large', 'qwen_small', 'qwen_large')
    print(json.dumps({tag: paired_report(cases(HERE/'results'/tag)) for tag in tags},
                     indent=2, allow_nan=False))
