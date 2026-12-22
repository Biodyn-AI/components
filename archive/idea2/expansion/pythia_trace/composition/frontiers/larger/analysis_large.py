"""Held-out transfer metrics. No refitting or use of joint scores for selection."""
from collections import defaultdict
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import risk
import scaling
from transfer import quota_errors


def _groups(rows):
    groups = defaultdict(list)
    for i, r in enumerate(rows):
        groups[f"{r['kind']}_{r['size']}"].append(i)
    return groups


def _counts(rows):
    changed = [r for r in rows if r['actual'] != r['clean']]
    joint = [r for r in changed if all(w == r['clean'] for w in r['single_winners'])]
    def hits(subset, method='pred'):
        return sum(r[method] == r['actual'] for r in subset)
    def false(method):
        return sum(r['actual'] == r['clean'] != r[method] for r in rows)
    return dict(n=len(rows), changes=len(changed), recovered=hits(changed),
                copy_recovered=hits(changed, 'copy'), false_calls=false('pred'),
                copy_false_calls=false('copy'), joint_only=len(joint), joint_recovered=hits(joint))


def _calibration(p, errors):
    def describe(mask):
        n = int(mask.sum())
        return dict(n=n, coverage=n/len(p), errors=int(errors[mask].sum()),
                    error_rate=float(errors[mask].mean()) if n else None,
                    expected=float(p[mask].sum()), mean_predicted=float(p[mask].mean()) if n else None)
    if not ((0 <= p) & (p <= 1)).all():
        raise ValueError('Expected probabilities in [0,1]')
    upper = [.01, .05, .1, .25, .5, 1.]
    groups = np.searchsorted(upper, p)
    bins = [dict(upper=t, **describe(groups == i)) for i,t in enumerate(upper)]
    return dict(brier=float(np.mean((p-errors)**2)), at_10=describe(p <= .1), bins=bins,
                ece=sum(abs(b['expected'] - b['errors']) for b in bins)/len(p))


def _evaluate(rows, scores):
    errors = risk._errors(rows)
    methods = {}
    if rows:
        for name, values in scores.items():
            m = risk._ranking(risk._ranks(values), errors, np.ones(len(rows)))
            m['matched_errors'] = quota_errors(rows, values)
            m['matched_accuracy'] = 1 - 2*m['matched_errors']/len(rows)
            if name in ('calibrated_margin', 'full', 'stratum'):
                m.update(_calibration(values, errors))
            methods[name] = m
    return dict(n=len(rows), errors=int(errors.sum()), methods=methods)


def _paired(rows, indices, scores, draws=2000):
    # Draw all books, including books without a forecast change, then rerank.
    docs = {r['doc']: r['genre'] for r in rows}
    keys = sorted(docs)
    rng = np.random.default_rng(59128)
    counts = np.zeros((draws, len(keys)), dtype=int)
    for genre in sorted(set(docs.values())):
        cols = [i for i,d in enumerate(keys) if docs[d] == genre]
        counts[:, cols] = rng.multinomial(len(cols), np.full(len(cols), 1/len(cols)), draws)

    switches = [rows[i] for i in indices]
    doc_id = np.asarray([keys.index(r['doc']) for r in switches], dtype=int)
    errors = risk._errors(switches)
    # The ranks are fixed, but each replicate gets its own half-coverage cutoff.
    groups = [np.arange(len(indices)), *_groups(switches).values()]
    ranks = [(ix, risk._ranks(scores['margin'][ix]), risk._ranks(scores['full'][ix]))
             for ix in groups]

    def compare(weights):
        gains = np.zeros(2)
        for j,(ix, base, full) in enumerate(ranks):
            w = weights[ix]
            if w.any():
                y = errors[ix]
                gains[min(j, 1)] += (risk._ranking(base,y,w)['kept_errors']
                                     - risk._ranking(full,y,w)['kept_errors'])
        return gains / (.5*weights.sum())

    boot = [compare(w[doc_id]) for w in counts if w[doc_id].any()]
    result = dict(draws=draws, valid_draws=len(boot), n_docs=len(docs))
    if boot:
        point = compare(np.ones(len(indices)))
        interval = np.quantile(boot, [.025,.975], axis=0)
    for i,name in enumerate(('pooled','matched')):
        result[name] = dict(point=float(point[i]) if boot else None,
                            ci95=interval[:,i].tolist() if boot else None)
    return result


def analyze(rows):
    """Analyze a single checkpoint. Each row has frozen scores and scale forecasts."""
    if len({r['model'] for r in rows}) != 1:
        raise ValueError('Expected non-empty input for one checkpoint')
    scores = {k:np.asarray([r['scores'][k] for r in rows], dtype=float)
              for k in ('margin','calibrated_margin','interaction','full')}
    if any(not np.isfinite(v).all() for v in scores.values()):
        raise ValueError('Nonfinite risk score')
    scores['stratum'] = np.empty(len(rows))
    counts = {'all': _counts(rows)}
    for key, ix in _groups(rows).items():
        # This control sees only type and size, tying every row in the same stratum.
        scores['stratum'][ix] = scores['full'][ix].mean()
        counts[key] = _counts([rows[i] for i in ix])

    idx = np.flatnonzero([r['pred'] != r['clean'] for r in rows])
    selected = {k:v[idx] for k,v in scores.items()}
    ranking = dict(overall=_evaluate(rows, scores),
                   predicted_switches=_evaluate([rows[i] for i in idx], selected))
    # Multiplicative errors have no finite definition for a zero effect.
    valid = [r for r in rows if r['residual'] > 0 and min(r['scale'].values()) > 0]
    forecasts = {k:[r['scale'][k] for r in valid] for k in ('constant','energy','interaction')}
    return dict(counts=counts, risk=ranking, paired=_paired(rows, idx, selected),
                scale=scaling.breakdown(valid, forecasts) if valid else {},
                scale_excluded=len(rows)-len(valid))
