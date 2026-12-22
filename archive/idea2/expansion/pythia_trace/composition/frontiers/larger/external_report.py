"""Recount the external study from archives. No weights or Wikipedia download needed."""
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np


HERE = Path(__file__).resolve().parent
OUT = HERE/'external'
KINDS = ('head', 'neuron', 'group', 'layer')


class Articles:
    """Row zero gives the original sample. Remaining rows resample intact articles."""
    def __init__(self, rows):
        docs, self.index = np.unique([r['doc'] for r in rows], return_inverse=True)
        n = len(docs)
        draws = np.random.default_rng(59128).multinomial(n, np.full(n, 1/n), 2000)
        self.counts = np.vstack((np.ones(n), draws))

    def total(self, values):
        return self.counts @ np.bincount(self.index, weights=values)


def ratio(num, den):
    return np.divide(num, den, out=np.full_like(den, np.nan, dtype=float), where=den > 0)


def interval(values):
    draws = values[1:][np.isfinite(values[1:])]
    return dict(point=float(values[0]) if np.isfinite(values[0]) else None,
                ci95=np.quantile(draws, [.025, .975]).tolist() if draws.size else None,
                valid=len(draws))


def magnitude(rows):
    sample = Articles(rows)
    observed = np.array([r['residual'] for r in rows])
    positive = observed > 0
    count = sample.total(positive)
    losses, rmse = {}, {}
    for method in ('control', 'augmented', 'tail', 'sum', 'frozen'):
        pred = np.array([r['scale'][method] for r in rows])
        if not (np.isfinite(pred) & (pred > 0)).all():
            raise ValueError('Nonpositive or invalid scale')
        loss = np.zeros(len(rows))
        loss[positive] = np.abs(np.log(pred[positive]/observed[positive]))
        losses[method] = ratio(sample.total(loss), count)
        rmse[method] = float(np.sqrt(np.mean((pred-observed)**2)))
    factors = {k: float(np.exp(v[0])) for k, v in losses.items()}
    new = losses.pop('augmented')
    return dict(n=len(rows), excluded=int((~positive).sum()), factors=factors, rmse=rmse,
                ratio_to_augmented={k: interval(np.exp(v-new)) for k, v in losses.items()},
                pct_log_reduction={k: interval(100*(1-ratio(new, v))) for k, v in losses.items()})


def budget(rows):
    sample = Articles(rows)
    groups = defaultdict(list)
    for i, r in enumerate(rows):
        groups[r['doc'], r['kind'], r['size']].append(i)
    rms = np.array([r['residual'] for r in rows])
    tv = np.array([r['tv'] for r in rows])
    wrong = np.array([r['actual'] != r['pred'] for r in rows])
    stats = dict(n=len(rows), verified=len(rows)//4, errors=int(wrong.sum()))
    captures = {}
    for method in ('control', 'augmented', 'random'):
        keep = np.full(len(rows), .25)
        if method != 'random':
            for ix in groups.values():
                if len(ix) % 4:
                    raise ValueError('Expected an integer verification budget')
                scores = np.array([rows[i]['scale'][method] for i in ix])
                cutoff = np.sort(scores)[-len(ix)//4]
                above, tied = scores > cutoff, scores == cutoff
                keep[ix] = above + tied*((len(ix)//4 - above.sum())/tied.sum())
        captures[method] = dict(rms_share=ratio(sample.total(keep*rms), sample.total(rms)),
                                tv_share=ratio(sample.total(keep*tv), sample.total(tv)),
                                errors_found=sample.total(keep*wrong))
        stats[method] = {k: float(v[0]) for k, v in captures[method].items()}
    for base in ('control', 'random'):
        stats['augmented_minus_'+base] = {
            k: interval(v-captures[base][k]) for k, v in captures['augmented'].items()}
    return stats


def switches(rows):
    sample = Articles(rows)
    changed = np.array([r['actual'] != r['clean'] for r in rows])
    predicted = np.array([r['pred'] != r['clean'] for r in rows])
    correct = np.array([r['pred'] == r['actual'] for r in rows])
    groups = defaultdict(list)
    for i in np.flatnonzero(predicted):
        groups[rows[i]['kind'], rows[i]['size']].append(i)
    half = .5*sample.total(predicted)
    precision = {}
    for method in ('product', 'square'):
        hits = np.zeros_like(half)
        for ix in groups.values():
            score = [(r['interaction'] if method == 'product' else r['energy']**2)/(r['gap']+1e-6)
                     for r in (rows[i] for i in ix)]
            order = np.argsort(score)
            ranks = np.unique(np.array(score)[order], return_index=True)[1]
            indices = np.array(ix)[order]
            weights = sample.counts[:, sample.index[indices]]
            # Every resample gets its own quota. Uniform inclusion within cutoff ties.
            n = np.add.reduceat(weights, ranks, axis=1)
            ok = np.add.reduceat(weights*correct[indices], ranks, axis=1)
            left = .5*n.sum(axis=1, keepdims=True)-n.cumsum(axis=1)+n
            fraction = np.clip(left/np.maximum(n, 1), 0, 1)
            hits += (fraction*ok).sum(axis=1)
        precision[method] = ratio(hits, half)
    recovered = sample.total(predicted & correct)
    return dict(n=len(rows), true_switches=int(changed.sum()), recovered=int(recovered[0]),
                predicted_switches=int(predicted.sum()), kept=float(half[0]),
                false_calls=int((predicted & ~changed).sum()), missed=int((changed & ~predicted).sum()),
                wrong_destination=int((predicted & changed & ~correct).sum()),
                recall=interval(ratio(recovered, sample.total(changed))),
                precision=interval(ratio(recovered, 2*half)),
                half_precision={k: interval(v)['point'] for k, v in precision.items()},
                product_minus_square=interval(precision['product']-precision['square']))


def correction(rows):
    sample = Articles(rows)
    actual = np.array([r['actual'] for r in rows])
    changed = np.array([r['clean'] for r in rows]) != actual
    rms, choices, hit = {}, {}, {}
    count = sample.total(np.ones(len(rows)))
    for k, norm, token in [('none', 'residual', 'pred'), ('half', 'half_norm', 'half_choice'),
                           ('full', 'higher', 'corrected')]:
        rms[k] = np.sqrt(sample.total([r[norm]**2 for r in rows])/count)
        choices[k] = np.array([r[token] for r in rows])
        hit[k] = choices[k] == actual
    stats = dict(n=len(rows), true_switches=int(changed.sum()),
                 rms={k: float(v[0]) for k, v in rms.items()},
                 correct={k: int(v.sum()) for k, v in hit.items()},
                 recovered={k: int((v & changed).sum()) for k, v in hit.items()})
    for a, b in [('half', 'full'), ('half', 'none'), ('full', 'none')]:
        stats[a+'_vs_'+b] = dict(rms_ratio=interval(ratio(rms[a], rms[b])),
            accuracy_gain=interval((sample.total(hit[a])-sample.total(hit[b]))/count),
            changed=int((choices[a] != choices[b]).sum()), fixed=int((hit[a] & ~hit[b]).sum()),
            broke=int((~hit[a] & hit[b]).sum()))
    return stats


def report(tag):
    predictions = json.loads((OUT/f'{tag}_predictions.json').read_bytes())
    observed = json.loads((OUT/f'{tag}_observations.json').read_bytes())
    rows = [dict(**p, **r) for p, r in zip(predictions, observed['rows'], strict=True)]
    docs = {r['doc'] for r in rows}
    keys = {(r['doc'], r['kind'], tuple(r['arm'])) for r in rows}
    if (len(docs) != 64 or len(keys) != 9472 or len(rows) != len(keys) or
            any(r['pred'] != r['replay'] or r['model'] != tag for r in rows)):
        raise ValueError('Unexpected trial grid or prediction mismatch')
    sizes = {k: [r for r in rows if r['size']==k] for k in (2, 4, 8)}
    audit = observed['audit']
    return dict(audit=dict(n=len(audit), agree=sum(r['agree'] for r in audit),
                           max_diff=max(r['max_diff'] for r in audit)),
                magnitude={'all': magnitude(rows), **{str(k): magnitude(v) for k, v in sizes.items()}},
                budget={'all': budget(sizes[2]+sizes[4]), **{str(k): budget(sizes[k]) for k in (2,4)}},
                switches=switches(rows),
                correction={k: correction([r for r in sizes[8] if k in ('all', r['kind'])])
                            for k in ('all', *KINDS)})


if __name__ == '__main__':
    for name, digest in json.loads((OUT/'commitment.json').read_bytes()).items():
        if sha256((HERE.parent/name).read_bytes()).hexdigest() != digest:
            raise ValueError(f'Changed commitment input {name}')
    tags = sys.argv[1:] or ('gpt2', 'pythia', 'smol', 'qwen')
    print(json.dumps({tag: report(tag) for tag in tags}, allow_nan=False, indent=2))
