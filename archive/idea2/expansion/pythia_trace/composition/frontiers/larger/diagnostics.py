"""Finite-difference diagnostics. None of these joint observations enter forecasts."""
from itertools import combinations
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from design import add_shifts, classify

STRENGTHS = (.125,.25,.5,1.)
SUBSETS = [(i,) for i in range(4)] + list(combinations(range(4),2)) + [tuple(range(4))]


def rms(x):
    return float(np.std(x, dtype=np.float64))


def response(clean, singles, observed, arms):
    predicted = add_shifts(clean, singles, arms)
    winners, gaps = classify(observed)
    errors = observed - predicted
    norms = np.std(errors,axis=1).tolist()
    pair_index = {arm:i for i,arm in enumerate(arms) if len(arm)==2}
    rows = []
    for i, arm in enumerate(arms):
        row = dict(actual=winners[i], actual_gap=gaps[i], residual=norms[i],
                   replay=int(predicted[i].argmax()))
        if len(arm) > 2:
            pairs = [pair_index[p] for p in combinations(arm,2)]
            correction = errors[pairs].sum(axis=0, dtype=np.float64)
            row.update(pair_sum=rms(correction),
                       quadrature=sum(norms[j]**2 for j in pairs)**.5,
                       higher=rms(errors[i]-correction),
                       corrected=int((predicted[i]+correction).argmax()))
        rows.append(row)
    return rows


def strength_metrics(clean, logits):
    # Accumulate finite differences in double precision even for a float32 model.
    delta = logits.astype(np.float64) - clean
    residual = delta[-1] - delta[:4].sum(axis=0)
    # Across the six pairs each of the four singleton effects occurs three times.
    pair_sum = delta[4:10].sum(axis=0) - 3*delta[:4].sum(axis=0)
    return dict(residual=rms(residual),pair_sum=rms(pair_sum),higher=rms(residual-pair_sum))


def interaction_metrics(prediction, actual, anchored):
    # If e = (actual - anchored) + (anchored - prediction), its squared norm
    # includes a signed cross term. The two pathways need not be orthogonal.
    curvature = rms(anchored-prediction)
    write = rms(actual-anchored)
    total = rms(actual-prediction)
    return dict(curvature=curvature,changing_write=write,
                cross=total**2 - curvature**2 - write**2)
