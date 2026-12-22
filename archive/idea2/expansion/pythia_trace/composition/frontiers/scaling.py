"""Predict the size of the joint score residual, irrespective of token identity."""
import numpy as np


def signals(rows):
    return {'constant': np.ones(len(rows)),
            **{name: np.array([r[name] for r in rows]) for name in ('energy','interaction')}}


def fit_scale(dev):
    if any(r['split'] != 'dev' for r in dev):
        raise ValueError('Development books only')
    pairs = [r for r in dev if r['size'] == 2]
    error = np.array([r['residual'] for r in pairs])
    return {key: float(np.exp(np.mean(np.log(error / values))))
            for key, values in signals(pairs).items()}


def extrapolate(constants, test):
    assert all('residual' not in r for r in test)
    return {key: (constants[key]*values).tolist() for key, values in signals(test).items()}


def evaluate_scale(rows, forecasts):
    observed = np.array([r['residual'] for r in rows])
    metrics = {}
    for key, values in forecasts.items():
        log_ratio = np.log(observed / values)
        metrics[key] = dict(factor=float(np.exp(np.abs(log_ratio).mean())),
                            within_two=float(np.mean(np.abs(log_ratio) <= np.log(2))),
                            bias=float(np.exp(log_ratio.mean())))
    return metrics


def breakdown(rows, forecasts):
    result = {'all': evaluate_scale(rows, forecasts)}
    for group in ('model', 'kind', 'size'):
        for label in sorted({r[group] for r in rows}):
            indices = [i for i, r in enumerate(rows) if r[group] == label]
            result[str(label)] = evaluate_scale([rows[i] for i in indices],
                {k: np.array(v)[indices] for k, v in forecasts.items()})
    return result
