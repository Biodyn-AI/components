"""Post hoc test of edit balance beyond strength and the positions of ablated sites."""
from hashlib import sha256
import json

import numpy as np

from novelty_checks import factor_ratios
from scaling import evaluate_scale
from summarize import HERE, cases, read


# Decoder block counts for the archived development and transfer checkpoints.
DEPTHS = {'smol': (32, 24), 'qwen': (28, 36)}


def design(rows, depth):
    energy, total, product, first, span, closest = np.array([
        [r['energy'], r['strength'], r['interaction'], r['first'], r['span'], r['closest']]
        for r in rows]).T
    # Relative positions allow depth to differ between training and evaluation.
    locations = [first, span] if rows[0]['size'] == 2 else [first, span, closest]
    return np.column_stack([np.ones(len(rows)), np.log(energy), np.log(energy)**2,
                            np.log(total/energy), *(x/(depth-1) for x in locations),
                            np.log(product/energy**2)])


def predict(dev, test, depths):
    """Fit separate log-error regressions per family, type and edit count."""
    if (any(r['split'] != 'dev' for r in dev) or
            any(r['split'] != 'test' or 'residual' in r for r in test) or
            {r['doc'] for r in dev} & {r['doc'] for r in test} or
            len({r['model'] for r in dev + test}) != 1):
        raise ValueError('Require disjoint development and forecast books from one family')
    outputs = {key: np.empty(len(test)) for key in ('control', 'augmented')}
    for kind, size in sorted({(r['kind'], r['size']) for r in test}):
        train = [r for r in dev if r['kind'] == kind and r['size'] == size]
        idx = [i for i, r in enumerate(test) if r['kind'] == kind and r['size'] == size]
        x = design(train, depths[0])
        z = design([test[i] for i in idx], depths[1])
        y = np.log([r['residual'] for r in train])
        for key, stop in [('control', -1), ('augmented', None)]:
            beta = np.linalg.lstsq(x[:, :stop], y, rcond=None)[0]
            outputs[key][idx] = np.exp(z[:, :stop] @ beta)
    return outputs


def summarize(rows, predictions):
    frozen = np.array([r['scale']['interaction'] for r in rows])
    metrics = evaluate_scale(rows, dict(frozen=frozen, **predictions))
    # The original bootstrap calls its denominator 'rss'. Reuse the same resamples.
    control = predictions['control']
    augmented = predictions['augmented']
    return dict(n=len(rows), factors={k: v['factor'] for k, v in metrics.items()},
                control_over_augmented=factor_ratios(rows, dict(rss=augmented, c=control))['c'],
                control_over_frozen=factor_ratios(rows, dict(rss=frozen, c=control))['c'])


def sensitivity(rows, predictions):
    """Raw-unit errors on all examples and log factors above the strength-test floor."""
    observed = np.array([r['residual'] for r in rows])
    resolved = observed > [10*max(2e-6, r['noop']) for r in rows]
    forecasts = dict(predictions, frozen=np.array([r['scale']['interaction'] for r in rows]),
                     power=np.array([r['scale']['power'] for r in rows]))
    raw, factors = {}, {}
    for key, values in forecasts.items():
        delta = values - observed
        raw[key] = dict(mae=float(np.abs(delta).mean()), rmse=float(np.sqrt((delta**2).mean())))
        factors[key] = float(np.exp(np.abs(np.log(values[resolved]/observed[resolved])).mean()))
    return dict(raw=raw, above_floor_factors=factors, excluded=int((~resolved).sum()))


def report(family):
    training = HERE.parent/'results'/f'{family}_dev_train.json'
    hashes = read(training.parent/'commitment.json')
    if sha256(training.read_bytes()).hexdigest() != hashes['results/'+training.name]:
        raise ValueError('Development archive changed')
    dev = [r for group in read(training)['records'].values() for r in group]
    folder = HERE/'results'/f'{family}_large'
    predictions = predict(dev, read(folder/'predictions.json'), DEPTHS[family])
    rows = cases(folder)
    scores = {'all': summarize(rows, predictions)}
    for size in (2, 4, 8):
        for kind in ('all', 'head', 'neuron', 'group', 'layer'):
            ix = [i for i, r in enumerate(rows) if r['size'] == size and kind in ('all', r['kind'])]
            scores[f'{kind}_{size}'] = summarize([rows[i] for i in ix],
                                                  {k: v[ix] for k, v in predictions.items()})
    return dict(development_rows=len(dev), development_books=len({r['doc'] for r in dev}),
                evaluation_books=len({r['doc'] for r in rows}), scores=scores,
                sensitivity=sensitivity(rows, predictions))


if __name__ == '__main__':
    print(json.dumps({f: report(f) for f in DEPTHS}, indent=2, allow_nan=False))
