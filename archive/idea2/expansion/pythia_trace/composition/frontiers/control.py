"""Select one shared intervention for both answer orders, then score held-out outcomes."""
import math

import numpy as np


MODES = ('ab', 'full')
TARGETS = ('correct', 'foil')


def _margins(rows, logits, outside, n_arms):
    """Return each target's lead, arranged as item x arm x order."""
    logits = np.asarray(logits, dtype=float)
    outside = np.asarray(outside, dtype=float)
    shape = (len(rows), n_arms)
    if (logits.shape != shape + (2,) or outside.shape != shape or
            not np.isfinite(logits).all() or not np.isfinite(outside).all()):
        raise ValueError(f'Expected finite letter scores {shape + (2,)} and outside scores {shape}')
    if not rows or len(set(r['item'] for r in rows)) * 2 != len(rows):
        raise ValueError('Expected two rows per item')
    for first, second in zip(rows[::2], rows[1::2]):
        if (first['item'] != second['item'] or first['family'] != second['family'] or
                (first['order'], second['order']) != (0, 1) or
                {first['correct'], second['correct']} != {'A', 'B'}):
            raise ValueError('Each item requires adjacent rows with reversed answers')
    correct = np.array(['AB'.index(r['correct']) for r in rows])
    margins = {mode: {} for mode in MODES}
    for target, label in zip(TARGETS, (correct, 1 - correct)):
        wanted = logits[np.arange(len(rows)), :, label]
        other = logits[np.arange(len(rows)), :, 1 - label]
        for mode, rival in [('ab', other), ('full', np.maximum(other, outside))]:
            margins[mode][target] = (wanted - rival).reshape(-1, 2, n_arms).transpose(0, 2, 1)
    return margins


def choose(rows, pred, pred_outside):
    """Pick a zero-based double by its worse predicted margin over the two orders."""
    margins = _margins(rows, pred, pred_outside, 28)
    return {
        row['item']: {mode: {target: int(margins[mode][target][i].min(axis=1).argmax())
                             for target in TARGETS} for mode in MODES}
        for i, row in enumerate(rows[::2])
    }


def _held_out_list(wins, eligible, held_out):
    """Greedily cover other eligible items, breaking ties by smallest unused index."""
    pending = eligible.copy()
    pending[held_out] = False
    arms = []
    for _ in range(9):
        counts = wins[pending].sum(axis=0)
        counts[arms] = -1
        arm = int(counts.argmax())
        arms.append(arm)
        pending &= ~wins[:, arm]
    return arms


def _trials(rows, margins, choices):
    items = [dict(item=r['item'], family=r['family'], ab={}, full={}) for r in rows[::2]]
    for mode in MODES:
        # A tie (including an outsider matching A or B) qualifies for neither target.
        outcomes = np.where(margins[mode]['correct'] > 0, 'correct',
                            np.where(margins[mode]['foil'] > 0, 'foil', 'other'))
        for target in TARGETS:
            wins = (outcomes == target).all(axis=2)
            eligible = ~wins[:, 0]
            for i, item in enumerate(items):
                arm = choices[item['item']][mode][target]
                if type(arm) is not int or not 0 <= arm < 28:
                    raise ValueError('Invalid preselected arm')
                successes = np.flatnonzero(wins[i, 9:]).tolist()
                item[mode][target] = dict(
                    arm=arm, clean=outcomes[i, 0].tolist(), post=outcomes[i, 9+arm].tolist(),
                    singles=np.flatnonzero(wins[i, 1:9]).tolist(), doubles=successes,
                    greedy=_held_out_list(wins[:, 9:], eligible, i),
                    random1=len(successes)/28,
                    random9=1 - math.comb(28-len(successes), 9)/math.comb(28, 9))
    return items


def _metrics(items, mode, target):
    trials = [item[mode][target] for item in items]
    eligible = [t for t in trials if t['clean'] != [target, target]]
    deltas = [int(t['arm'] in t['doubles']) - t['random9'] for t in eligible]
    estimate = interval = None
    if eligible:
        # Resample the paired differences, keeping both answer orders in one unit.
        rng = np.random.default_rng(5017)
        draws = rng.choice(deltas, size=(10000, len(eligible)))
        estimate = float(100*np.mean(deltas))
        interval = np.percentile(100*draws.mean(axis=1), [2.5, 97.5]).tolist()

    n = len(trials)
    hits = sum(t['post'] == [target, target] for t in trials)
    successes = sum(t['arm'] in t['doubles'] for t in eligible)
    before = np.array([t['clean'].count('correct') for t in trials])
    after = np.array([t['post'].count('correct') for t in trials])
    clean = before == 2
    edited = after == 2
    return dict(
        n=n, eligible=len(eligible), clean_target=n-len(eligible),
        reachable=sum(bool(t['doubles']) for t in eligible),
        successes=successes, all_hits=hits, preserved=hits-successes,
        lost=n-len(eligible)-(hits-successes),
        random1=sum(t['random1'] for t in eligible), random9=sum(t['random9'] for t in eligible),
        best_single=sum(bool(t['singles']) for t in eligible),
        greedy9=sum(bool(set(t['greedy']).intersection(t['doubles'])) for t in eligible),
        delta_vs_random9_pp=estimate, delta_vs_random9_ci95_pp=interval,
        clean_correct=int(clean.sum()), post_correct=int(edited.sum()),
        fixes=int((~clean & edited).sum()), harms=int((clean & ~edited).sum()),
        wrong_to_right=sum(t['clean'] == ['foil']*2 and t['post'] == ['correct']*2 for t in trials),
        right_to_wrong=sum(t['clean'] == ['correct']*2 and t['post'] == ['foil']*2 for t in trials),
        net_accuracy_pp=float(100*(edited.sum()-clean.sum())/n),
        clean_correct_orders=int(before.sum()), post_correct_orders=int(after.sum()),
        net_order_accuracy_pp=float(100*(after.sum()-before.sum())/(2*n)))


def score(rows, actual, outside, choices):
    """Use clean, eight single edits, then 28 doubles to evaluate frozen choices."""
    if set(choices) != {r['item'] for r in rows}:
        raise ValueError('Choice IDs disagree with stimulus IDs')
    items = _trials(rows, _margins(rows, actual, outside, 37), choices)

    def summary(subset):
        return {mode: {target: _metrics(subset, mode, target) for target in TARGETS}
                for mode in MODES}

    families = sorted({item['family'] for item in items})
    by_family = {f: summary([item for item in items if item['family'] == f]) for f in families}
    return dict(overall=summary(items), by_family=by_family, items=items)
