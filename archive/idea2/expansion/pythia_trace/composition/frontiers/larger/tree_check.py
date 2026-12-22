"""Exploratory test of balance with nonlinear regressions under the same split."""
from collections import defaultdict
from hashlib import sha256
import json
import sys

import numpy as np

from external_report import Articles, OUT, interval
from review_controls import DEPTHS, design
from summarize import HERE, read


def groups(rows):
    indices = defaultdict(list)
    for i, row in enumerate(rows):
        indices[row['kind'], row['size']].append(i)
    return indices


def fit_forests(panels):
    training = defaultdict(list)
    for rows, depth in panels:
        if any(r['split'] != 'dev' for r in rows):
            raise ValueError('Only development books can be used for training')
        for key, ix in groups(rows).items():
            subset = [rows[i] for i in ix]
            training[key].append(np.column_stack([
                design(subset, depth), np.log([r['residual'] for r in subset])]))
    from sklearn.ensemble import RandomForestRegressor

    forests = {}
    for key, blocks in training.items():
        table = np.vstack(blocks)
        # Exclude the intercept. The last feature before the response is log balance.
        forests[key] = [RandomForestRegressor(n_estimators=100, min_samples_leaf=5,
                          random_state=1105, n_jobs=1).fit(table[:, 1:end], table[:, -1])
                        for end in (-2, -1)]
    return forests


def forecast(rows, depth, forests):
    if any(r['split'] != 'test' or 'residual' in r or 'actual' in r for r in rows):
        raise ValueError('Only unscored predictions are allowed')
    estimates = np.empty((len(rows), 2))
    for key, ix in groups(rows).items():
        x = design([rows[i] for i in ix], depth)
        for j, model in enumerate(forests[key]):
            estimates[ix, j] = model.predict(x[:, 1:1+model.n_features_in_])
    return estimates


def compare(rows, estimates):
    truth = np.log([r['residual'] for r in rows])
    losses = np.abs(estimates - truth[:, None])
    sample = Articles(rows)
    means = sample.total(losses[:, 0]-losses[:, 1])/sample.total(np.ones(len(rows)))
    a, b = np.exp(losses.mean(axis=0))
    return dict(control=a, balance=b, ratio=interval(np.exp(means)))


if __name__ == '__main__':
    source = HERE.parent/'results'
    for folder in (source, OUT):
        for name, digest in read(folder/'commitment.json').items():
            if sha256((HERE.parent/name).read_bytes()).hexdigest() != digest:
                raise ValueError('Unexpected input '+name)
    panels = []
    for family, (depth, _) in DEPTHS.items():
        dev = read(source/(family+'_dev_train.json'))['records']
        panels.append(([r for cell in dev.values() for r in cell], depth))
    fits = fit_forests(panels)
    depths = {'gpt2':12, 'pythia':24, 'smol':32, 'qwen':28}
    summary = {}
    for tag in sys.argv[1:] or depths:
        rows = read(OUT/(tag+'_predictions.json'))
        log_predictions = forecast(rows, depths[tag], fits)
        outcomes = read(OUT/(tag+'_observations.json'))['rows']
        if len(outcomes) != len(rows) or any(r['pred'] != o['replay'] for r,o in zip(rows,outcomes)):
            raise ValueError('Prediction replay mismatch')
        summary[tag] = compare([dict(o, doc=r['doc']) for r,o in zip(rows,outcomes)], log_predictions)
    print(json.dumps(summary, indent=2, allow_nan=False))
