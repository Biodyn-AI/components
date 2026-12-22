"""Recount the committed predictions and pair them with the physical interventions."""
from collections import Counter
from pathlib import Path
import numpy as np

import behavior
import control
import risk
import reversal
import scaling
import transfer
from study import MODELS, OUT, digest, predictions_path, read, save, text_rows, unpack, verify


def interval(rows, genres):
    # All comparisons share the same draws of books, keeping models and arms together.
    n, gains = Counter(), Counter()
    for r in rows:
        n[r['doc']] += 1
        gains[r['doc']] += int(r['actual'] == r['pred']) - int(r['actual'] == r['copy'])
    rng = np.random.default_rng(8151)
    draws = np.zeros((10000, 2))
    for genre in sorted(set(genres.values())):
        docs = sorted(d for d in n if genres[d] == genre)
        if docs:
            counts = rng.multinomial(len(docs), np.full(len(docs), 1 / len(docs)), len(draws))
            draws += counts @ np.array([[gains[d], n[d]] for d in docs])
    return np.percentile(100 * draws[:, 0] / draws[:, 1], [2.5, 97.5]).tolist()


def summary(rows, genres):
    changed = [r for r in rows if r['actual'] != r['clean']]
    joint = [r for r in changed if all(w == r['clean'] for w in r['single_winners'])]
    new = [r for r in changed if r['actual'] not in r['single_winners']]
    def hits(subset, method='pred'):
        return sum(r['actual'] == r[method] for r in subset)
    def false_calls(method):
        return sum(r['actual'] == r['clean'] != r[method] for r in rows)
    away = [r for r in rows if r['actual_gap'] >= .01]
    return dict(n=len(rows), changes=len(changed), recovered=hits(changed), false_calls=false_calls('pred'),
                copy_recovered=hits(changed, 'copy'), copy_false_calls=false_calls('copy'),
                gain_pp=100*(hits(rows)-hits(rows, 'copy'))/len(rows), gain_ci95=interval(rows, genres),
                joint_only=len(joint), joint_recovered=hits(joint),
                new_winner=len(new), new_recovered=hits(new),
                variance_explained=1-sum(r['residual']**2 for r in rows)/sum(r['change']**2 for r in rows),
                median_residual=float(np.median([r['residual'] for r in rows])),
                away_n=len(away), away_gain=hits(away)-hits(away,'copy'))


def reliability(rows, scores):
    indices = [i for i, p in enumerate(scores) if p <= .1]
    return dict(n=len(indices), errors=sum(rows[i]['pred'] != rows[i]['actual'] for i in indices),
                expected=sum(scores[i] for i in indices))


def natural(rows):
    genres = {r['doc']: r['genre'] for r in read(Path('passages.json')) if r['split'] == 'test'}
    assert len(rows) == 18944 and set(genres) == {r['doc'] for r in rows}
    assert len(set((r['id'],r['model'],r['kind'],tuple(r['arm'])) for r in rows)) == len(rows)
    counts = {}
    for model in ['both'] + MODELS:
        for kind in ('head', 'neuron', 'group', 'layer'):
            for size in (2,4,8):
                selected = [r for r in rows if (model == 'both' or model == r['model'])
                            and kind == r['kind'] and size == r['size']]
                counts[f'{model}_{kind}_{size}'] = summary(selected, genres)
    counts['all'] = summary(rows, genres)
    counts['replay_disagreements'] = sum(r['replay'] != r['pred'] for r in rows)
    return counts


def evaluate_risk(rows):
    scores = read(OUT/'risk_predictions.json')['scores']
    scores['cross'] = read(OUT/'cross_predictions.json')['scores']
    metrics = risk.evaluate(rows, scores)
    metrics['quota_errors'] = {name: transfer.quota_errors(rows, v) for name, v in scores.items()}
    metrics['absolute'] = {name: reliability(rows, scores[name]) for name in ['full','cross']}
    return metrics


def evaluate_control():
    reports = {}
    first_order = read(OUT/'first_order.json')
    questions = behavior.records()
    for name in MODELS:
        forecast = read(predictions_path(name, 'questions', 'forecast'))
        actual = read(predictions_path(name, 'questions', 'score'))
        assert actual['masks'] == forecast['masks']
        for kind, choices in forecast['choices'].items():
            assert choices == control.choose(questions, *unpack(forecast['records'][kind]))
            masks = actual['masks'][kind]
            assert masks[::2] == masks[1::2]
            key = f'{name}_{kind}'
            observed = unpack(actual['records'][kind])
            reports[key] = control.score(questions, *observed, choices)
            reports[key]['reversal'] = reversal.evaluate(questions, *observed, first_order[key])
    return reports


def scored_rows():
    for model in MODELS:
        a, b = [read(predictions_path(model,'test',p)) for p in ['forecast','score']]
        assert a['masks'] == b['masks']
        assert list(a['records']) == list(b['records'])
    forecasts = text_rows('test','forecast')
    observations = text_rows('test','score')
    return [dict(**f, **o) for f,o in zip(forecasts,observations,strict=True)]


if __name__ == '__main__':
    verify()
    for path, checksum in read(OUT/'cross_commitment.json').items():
        assert digest(Path(path)) == checksum
    rows = scored_rows()
    save(OUT/'generalization.json', natural(rows))
    save(OUT/'risk_results.json', evaluate_risk(rows))
    save(OUT/'control_results.json', evaluate_control())
    save(OUT/'scale_results.json', scaling.breakdown(rows, read(OUT/'scale_predictions.json')['scores']))
