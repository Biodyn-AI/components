"""Estimate joint winner errors using information available before joint edits."""
import numpy as np


FEATURES = ['log_gap', 'log_clean_gap', 'log_strength', 'log_energy', 'log_interaction',
            'log_size', 'switch', 'span', 'closest', 'first', 'qwen', 'group', 'neuron', 'layer']


def _features(rows):
    x = np.array([[r['gap'], r['clean_gap'], r['strength'], r['energy'], r['interaction'],
                   r['size'], r['clean'] != r['pred'], r['span'], r['closest'], r['first'],
                   r['model'] == 'qwen', r['kind'] == 'group', r['kind'] == 'neuron',
                   r['kind'] == 'layer'] for r in rows], dtype=float)
    x[:, :6] = np.log(x[:, :6] + 1e-6)
    return x


def _errors(rows):
    return np.array([r['actual'] != r['pred'] for r in rows], dtype=float)


def _sigmoid(z):
    return np.exp(-np.logaddexp(0, -z))


def _logistic(x, y):
    """Ridge logistic regression by Newton steps with loss backtracking."""
    # A half-error and a half-success at mean features keep the intercept finite.
    x = np.column_stack([np.ones(len(y) + 1), np.vstack([x, np.zeros(x.shape[1])])])
    y = np.append(y, .5)
    penalty = np.eye(x.shape[1])
    penalty[0, 0] = 0

    def loss(b):
        z = x @ b
        return np.sum(np.logaddexp(0, z) - y * z) + .5 * (b @ penalty @ b)

    b = np.zeros(x.shape[1])
    for _ in range(60):
        p = _sigmoid(x @ b)
        grad = x.T @ (p - y) + penalty @ b
        hessian = (x.T * (p * (1 - p))) @ x + penalty
        step = np.linalg.solve(hessian, grad)
        if np.max(np.abs(step)) < 1e-8:
            return b.tolist()
        current = loss(b)
        while loss(b - step) > current + 1e-10:
            step *= .5
        b -= step
    raise RuntimeError('Risk model did not converge')


def fit(dev_rows):
    if not dev_rows or any(r['split'] != 'dev' for r in dev_rows):
        raise ValueError('Fit requires development examples only')
    x = _features(dev_rows)
    y = _errors(dev_rows)
    center, scale = x.mean(axis=0), x.std(axis=0)
    scale[scale < 1e-10] = 1
    x = (x - center) / scale
    return dict(features=FEATURES, center=center.tolist(), scale=scale.tolist(),
                calibrated_margin=_logistic(x[:, :1], y), full=_logistic(x, y))


def predict(model, rows):
    """High scores indicate high risk. No joint outcomes enter this calculation."""
    x = (_features(rows) - model['center']) / model['scale']
    scores = dict(margin=[-float(r['gap']) for r in rows],
                  interaction=[float(r['interaction'] / (r['gap'] + 1e-6)) for r in rows])
    for name in ('calibrated_margin', 'full'):
        b = model[name]
        z = b[0] + np.sum(x[:, :len(b) - 1] * b[1:], axis=1)
        scores[name] = _sigmoid(z).tolist()
    return scores


def _ranks(scores):
    return np.unique(scores, return_inverse=True)[1]


def _ranking(rank, y, weights):
    """Compute tie-aware AUROC and expected errors at exactly half coverage."""
    counts = np.bincount(rank, weights)
    errors = np.bincount(rank, weights * y)
    correct = counts - errors
    pairs = errors.sum() * correct.sum()
    wins = (errors * (correct.cumsum() - .5 * correct)).sum()
    cumulative = counts.cumsum()
    half = .5 * cumulative[-1]
    k = cumulative.searchsorted(half)
    # Select uniformly from ties at the cutoff, even under document resampling.
    excluded_fraction = (cumulative[k] - half) / counts[k]
    kept_errors = errors[:k].sum() + (1 - excluded_fraction) * errors[k]
    return dict(auroc=float(wins / pairs) if pairs else None,
                kept_errors=float(kept_errors), kept_accuracy=float(1 - kept_errors / half))


def _paired(rows, scores, y, draws=2000):
    docs, groups = np.unique([r['doc'] for r in rows], return_inverse=True)
    full, margin = _ranks(scores['full']), _ranks(scores['margin'])
    reduction = (scores['calibrated_margin'] - y)**2 - (scores['full'] - y)**2

    def compare(weights):
        a = _ranking(full, y, weights)
        b = _ranking(margin, y, weights)
        return a['kept_accuracy'] - b['kept_accuracy'], np.average(reduction, weights=weights)

    point = compare(np.ones(len(y)))
    rng = np.random.default_rng(59128)
    counts = rng.multinomial(len(docs), np.full(len(docs), 1 / len(docs)), draws)
    intervals = np.quantile([compare(w[groups]) for w in counts], [.025, .975], axis=0)
    paired = dict(n_docs=len(docs), draws=draws)
    for i, name in enumerate(('accuracy_gain', 'brier_reduction')):
        paired[name] = dict(point=float(point[i]), ci95=intervals[:, i].tolist())
    return paired


def evaluate(rows, scores):
    y = _errors(rows)
    scores = {name: np.asarray(values, dtype=float) for name, values in scores.items()}
    if not rows or any(s.shape != y.shape or not np.isfinite(s).all() for s in scores.values()):
        raise ValueError('Expected one finite risk score per method per row')

    def summarize(mask):
        errors = y[mask]
        methods = {}
        if len(errors):
            for name, values in scores.items():
                s = values[mask]
                metrics = _ranking(_ranks(s), errors, np.ones(len(errors)))
                if name in ('full', 'calibrated_margin'):
                    metrics['brier'] = float(np.mean((s - errors)**2))
                methods[name] = metrics
        return dict(n=len(errors), errors=int(errors.sum()), methods=methods)

    groups = {}
    for key in ('model', 'kind', 'size'):
        values = np.array([r[key] for r in rows])
        groups['by_' + key] = {str(v): summarize(values == v) for v in np.unique(values)}
    switched = np.array([r['pred'] != r['clean'] for r in rows])
    return dict(overall=summarize(slice(None)), predicted_switches=summarize(switched),
                paired=_paired(rows, scores, y), **groups)
