"""Replay a fixed subset of held-out interventions with native CPU decoder hooks."""
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

import backend
import behavior
from design import KINDS, DOUBLES, atoms, combinations_for
import reference
import study


def ordinary(model, ids):
    """Measure all active channels directly in the native full-context run."""
    active = []

    def observe(module, args):
        active.append(int(args[0][0, -1].abs().argmax()))

    with ExitStack() as stack:
        for layer in model.model.layers:
            stack.enter_context(layer.mlp.down_proj.register_forward_pre_hook(observe))
        clean = reference.logits(model, ids, [])[0].double().numpy()
    return clean, active


def mask_hash(plan):
    return hashlib.sha256(json.dumps(plan).encode()).hexdigest()


def same_mask(plan, kind, i, forecast, score):
    return mask_hash(plan) == forecast['masks'][kind][i] == score['masks'][kind][i]


def compare_token(scores, winner, gap=None):
    token = int(scores.argmax())
    native_gap = float(scores[token] - np.partition(scores, -2)[-2])
    return dict(native=token, saved=winner, native_gap=native_gap, saved_gap=gap,
                gap_error=None if gap is None else abs(native_gap - gap),
                match=token == winner, near_tie=min(native_gap, gap if gap is not None else np.inf) < .01)


def compare_letters(scores, letters, record, index):
    # The archive has the best outside score but no outside token identity.
    other = float(np.delete(scores, letters).max())
    native = [float(scores[j]) for j in letters] + [other]
    saved = record['ab'][index] + [record['outside'][index]]

    def decision(a, b, outsider):
        ab = 'A' if a > b else 'B' if b > a else 'other'
        return ab, ab if max(a, b) > outsider else 'other', min(abs(a-b), abs(max(a, b)-outsider))

    a, f, gap = decision(*native)
    b, g, old_gap = decision(*saved)
    return dict(native=native, saved=saved, max_error=max(abs(u-v) for u, v in zip(native, saved)),
                ab_match=a == b, full_match=f == g, match=a == b and f == g, near_tie=min(gap, old_gap) < .01)


def audit_case(name, model, ids, letters, row, i, forecast, score):
    question = 'item' in row
    key = row.get('item', row['id'])
    arms = DOUBLES if question else combinations_for(name, key)
    clean, active = ordinary(model, ids)
    details = dict(model=name, id=row['id'], panel='questions' if question else 'test')
    first = forecast['records']['head'][i * len(arms)] if not question else None
    if question:
        baseline = compare_letters(clean, letters, score['records']['head'][i], 0)
    else:
        baseline = compare_token(clean, first['clean'], first['clean_gap'])
    checks = [dict(**details, stage='clean', mask_match=True, **baseline)]
    for kind in (KINDS[:3] if question else KINDS):
        plan = atoms(name, key, kind, model.config, active)
        matches = same_mask(plan, kind, i, forecast, score)
        info = dict(**details, kind=kind, mask_match=matches)
        if not matches:
            # Preserve the independently generated IDs, never substitute a close answer.
            info.update(native_plan=plan, saved_hash=forecast['masks'][kind][i],
                        scored_hash=score['masks'][kind][i])

        def run(parts):
            return reference.logits(model, ids, [plan[j] for j in parts])[0].double().numpy()

        if question:
            chosen = forecast['choices'][kind][key]
            indices = list(dict.fromkeys(chosen[m]['correct'] for m in ('ab', 'full')))
            observed = score['records'][kind][i]
            expected = forecast['records'][kind][i]
        else:
            indices = [7, 29, 36]
            offset = i * len(arms)
            expected = forecast['records'][kind][offset + indices[0]]

        # Reconstruct the first selected double using two independent native forwards.
        double = indices[0]
        predicted = clean.copy()
        for k, j in enumerate(arms[double]):
            single = run([j])
            predicted += single - clean
            check = (compare_letters(single, letters, observed, 1 + j) if question else
                     compare_token(single, expected['single_winners'][k]))
            checks.append(dict(**info, stage='single', component=j, **check))
        check = (compare_letters(predicted, letters, expected, double) if question else
                 compare_token(predicted, expected['pred'], expected['gap']))
        checks.append(dict(**info, stage='forecast', arm=double, **check))
        for j in indices:
            actual = run(arms[j])
            if question:
                # The score file begins with the clean run and eight singles.
                check = compare_letters(actual, letters, observed, 9 + j)
                check['modes'] = [m for m in ('ab', 'full') if chosen[m]['correct'] == j]
            else:
                saved = forecast['records'][kind][offset + j]
                if saved['id'] != row['id'] or saved['arm'] != list(arms[j]):
                    raise ValueError('Forecast order does not match the sampled passage and arm')
                measured = score['records'][kind][offset + j]
                check = compare_token(actual, measured['actual'], measured['actual_gap'])
            checks.append(dict(**info, stage='joint', arm=j, **check))
    return checks


def summarize(checks):
    summary = {}
    for panel, stage in sorted({(r['panel'], r['stage']) for r in checks}):
        rows = [r for r in checks if (r['panel'], r['stage']) == (panel, stage)]
        usable = [r for r in rows if r['mask_match']]
        field = 'gap_error' if panel == 'test' else 'max_error'
        errors = [r[field] for r in usable if r[field] is not None]
        stats = dict(n=len(rows), comparable=len(usable), matched=sum(r['match'] for r in usable),
                     near_tie_misses=sum(r['near_tie'] and not r['match'] for r in usable))
        if errors:
            stats['max_gap_error' if panel == 'test' else 'max_score_error'] = max(errors)
        summary.setdefault(panel, {})[stage] = stats
    return summary


def main():
    study.verify()
    torch.set_num_threads(4)
    texts = [r for r in study.read(Path('passages.json')) if r['split'] == 'test']
    indices = [next(i for i, r in enumerate(texts) if r['genre'] == g)
               for g in ('fiction', 'nonfiction')]
    checks = []
    for name in study.MODELS:
        model, tokenizer = backend.load(name, 'cpu')
        for panel, rows, selected in [('test', texts, indices), ('questions', behavior.records(), [0, 1])]:
            forecast, score = [study.read(study.predictions_path(name, panel, phase))
                               for phase in ('forecast', 'score')]
            for i in selected:
                row = rows[i]
                sequences, letters = study.tokenize(tokenizer, [row['prompt']])
                checks.extend(audit_case(name, model, torch.tensor(sequences), letters,
                                         row, i, forecast, score))
                print(name, row['id'], flush=True)
        del model
    report = dict(forwards=sum(r['stage'] != 'forecast' for r in checks),
                  summary=summarize(checks), checks=checks)
    study.save(study.OUT / 'native_audit.json', report)
    print(report['forwards'], report['summary'])


if __name__ == '__main__':
    main()
