"""Test whether a rule trained on the other model can transfer to new books."""
from collections import defaultdict
from pathlib import Path
import numpy as np
import risk


def cross_fit(dev, test):
    targets = {r['model'] for r in test}
    assert len(targets) == 2 and all('actual' not in r for r in test)
    assert not {r['doc'] for r in dev} & {r['doc'] for r in test}
    fits = {}
    scores = np.empty(len(test))
    for target in sorted(targets):
        training = [r for r in dev if r['model'] != target]
        fit = risk.fit(training)
        indices = [i for i, r in enumerate(test) if r['model'] == target]
        scores[indices] = risk.predict(fit, [test[i] for i in indices])['full']
        fits[target] = fit
    return dict(models_by_target=fits, scores=scores.tolist())


def quota_errors(rows, scores):
    # Prevent an advantage simply from selecting the easier interventions or model.
    strata = defaultdict(list)
    for i, r in enumerate(rows):
        strata[r['model'], r['kind'], r['size']].append(i)
    errors = 0.
    for indices in strata.values():
        rank = risk._ranks(np.asarray(scores)[indices])
        wrong = risk._errors([rows[i] for i in indices])
        errors += risk._ranking(rank, wrong, np.ones(len(indices)))['kept_errors']
    return errors


if __name__ == '__main__':
    from study import OUT, verify, digest, text_rows, save
    verify()
    if any(OUT.glob('*_score.json')):
        raise RuntimeError('Cross-model predictions must precede scoring')
    target = OUT / 'cross_predictions.json'
    save(target, cross_fit(text_rows('dev', 'train'), text_rows('test', 'forecast')))
    save(OUT/'cross_commitment.json', {str(path): digest(path) for path in
         (target, OUT/'commitment.json', Path('transfer.py'))})
