"""Run from this directory. The held-out joint calls require sealed predictions."""
import argparse
import hashlib
import json
from pathlib import Path
import time
import numpy as np
import torch

import backend
import behavior
import control
from design import KINDS, DOUBLES, atoms, combinations_for, add_shifts, classify, readout, text_forecasts

OUT = Path('results')
MODELS = list(backend.WEIGHTS)


def save(path, records):
    payload = json.dumps(records, allow_nan=False, separators=(',', ':'))
    tmp = path.with_suffix('.tmp')
    tmp.write_text(payload)
    tmp.replace(path)


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def schedule(plan, arms, joint):
    singles = [[e] for e in plan]
    return singles + [[plan[j] for j in arm] for arm in arms] if joint else singles


def response_errors(expected, actual, clean):
    winners, gaps = classify(actual)
    rms = np.std(actual - clean, axis=-1).tolist()
    residual = np.std(actual - expected, axis=-1).tolist()
    return [dict(actual=w, actual_gap=g, change=c, residual=e)
            for w, g, c, e in zip(winners, gaps, rms, residual)]


def predictions_path(name, panel, phase):
    return OUT / f'{name}_{panel}_{phase}.json'


def tokenize(tokenizer, prompts):
    def ids(s):
        return tokenizer.encode(s, add_special_tokens=False).ids
    letters = [ids(s) for s in (' A', ' B')]
    assert all(len(seq) == 1 for seq in letters)
    for text in prompts:
        if text.endswith('Answer:'):
            assert all(ids(text+s) == ids(text)+seq for s, seq in zip((' A',' B'), letters))
    return [ids(p) for p in prompts], [seq[0] for seq in letters]


@torch.inference_mode()
def letter_scores(logits, letters):
    # The held-out control needs just three scores per arm. Reduce before copying.
    ab = logits[..., letters].cpu().numpy()
    for letter in letters:
        logits[..., letter] = -torch.inf
    return ab, logits.amax(dim=-1).cpu().numpy()


def run_panel(model, tokenizer, name, panel, phase, batch_size):
    questions = panel == 'questions'
    kinds = KINDS[:3] if questions else KINDS
    rows = (behavior.records() if questions else
            [r for r in read(Path('passages.json')) if r['split'] == panel])
    joint = phase != 'forecast'
    storage = {k: [] for k in kinds}
    identity = {k: [] for k in kinds}
    start = time.monotonic()
    for offset in range(0, len(rows), batch_size):
        batch = rows[offset:offset+batch_size]
        sequences, letters = tokenize(tokenizer, [r['prompt'] for r in batch])
        state = backend.prepare(model, sequences)
        clean = state.clean.cpu().numpy()
        keys = [r.get('item', r['id']) for r in batch]
        arms = [DOUBLES if questions else combinations_for(name, key) for key in keys]
        for kind in kinds:
            plans = [atoms(name, key, kind, model.config, active) for key, active in zip(keys, state.active)]
            schedules = [schedule(p, a, joint) for p, a in zip(plans, arms)]
            raw = backend.run_edits(model, state, schedules)
            if questions and joint:
                target, others = letter_scores(raw, letters)
            else:
                scores = raw.cpu().numpy()
                if not np.isfinite(scores).all():
                    raise ArithmeticError('Nonfinite token scores')
            del raw
            for i, row in enumerate(batch):
                # Hash the actual masks to ensure test combinations use the same draws.
                identity[kind].append(hashlib.sha256(json.dumps(plans[i]).encode()).hexdigest())
                if questions and joint:
                    base, other = readout(clean[i], letters)
                    storage[kind].append(dict(ab=np.vstack([base, target[i]]).tolist(),
                                              outside=[float(other)] + others[i].tolist()))
                    continue
                singles = scores[i, :8]
                if questions:
                    ab, outside = readout(add_shifts(clean[i], singles, DOUBLES), letters)
                    storage[kind].append(dict(ab=ab.tolist(), outside=outside.tolist()))
                    continue
                if phase != 'score':
                    forecasts = list(text_forecasts(row, name, kind, plans[i], arms[i], clean[i], singles))
                if joint:
                    predicted = add_shifts(clean[i], singles, arms[i])
                    observed = response_errors(predicted, scores[i, 8:], clean[i])
                    if phase == 'score':
                        # Check the winner from the repeated singles against the sealed forecasts.
                        for record, winner in zip(observed, predicted.argmax(axis=-1).tolist()):
                            record['replay'] = winner
                    else:
                        observed = [dict(**f, **o) for f, o in zip(forecasts, observed)]
                storage[kind].extend(observed if joint else forecasts)
        print(name, panel, phase, offset + len(batch), round(time.monotonic()-start, 1), flush=True)
    artifact = dict(masks=identity, records=storage)
    if questions and not joint:
        artifact['choices'] = {k: control.choose(rows, *unpack(storage[k])) for k in kinds}
    if phase == 'score':
        previous = read(predictions_path(name, panel, 'forecast'))
        if identity != previous['masks']:
            raise ValueError('Different elementary masks')
    save(predictions_path(name, panel, phase), artifact)


def unpack(records):
    return tuple(np.asarray([r[key] for r in records]) for key in ('ab', 'outside'))


def text_rows(panel, phase):
    return [r for name in MODELS for series in read(predictions_path(name, panel, phase))['records'].values()
            for r in series]


def lock():
    import risk
    import reversal
    import scaling
    alternate = {}
    for name in MODELS:
        questions = read(predictions_path(name, 'questions', 'forecast'))
        for kind, records in questions['records'].items():
            alternate[f'{name}_{kind}'] = reversal.first_order(behavior.records(), *unpack(records))
    save(OUT/'first_order.json', alternate)
    dev = text_rows('dev', 'train')
    test = text_rows('test', 'forecast')
    assert set(r['doc'] for r in dev).isdisjoint(r['doc'] for r in test)
    assert all('actual' not in row for row in test)
    constants = scaling.fit_scale(dev)
    save(OUT/'scale_predictions.json', dict(constants=constants, scores=scaling.extrapolate(constants, test)))
    fitted = risk.fit(dev)
    save(OUT/'risk_predictions.json', dict(model=fitted, scores=risk.predict(fitted, test)))
    files = [Path(p) for p in ('study.py', 'backend.py', 'behavior.py', 'design.py', 'control.py',
                               'risk.py', 'passages.json', 'protocol.md', 'risk_protocol.md',
                               'control_protocol.md', 'checkpoints.json', 'report.py', 'reversal.py', 'scaling.py')]
    files += [OUT/'risk_predictions.json', OUT/'first_order.json', OUT/'scale_predictions.json']
    for name in MODELS:
        files += [predictions_path(name, panel, 'forecast') for panel in ('test', 'questions')]
        files.append(predictions_path(name, 'dev', 'train'))
    save(OUT/'commitment.json', {str(path): digest(path) for path in files})


def verify(record='commitment.json'):
    for path, checksum in read(OUT/record).items():
        if digest(Path(path)) != checksum:
            raise ValueError(f'Changed committed input: {path}')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=['prepare', 'lock', 'score'])
    parser.add_argument('--models', nargs='+', choices=MODELS, default=MODELS)
    parser.add_argument('--batch', type=int, default=8)
    parser.add_argument('--device', default='mps')
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    if args.stage in ('prepare', 'lock') and (OUT/'commitment.json').exists():
        raise FileExistsError('Refusing to overwrite commitments')
    if args.stage == 'lock':
        lock()
        return
    if args.stage == 'score':
        verify()
        verify('cross_commitment.json')
    torch.set_num_threads(4)
    for name in args.models:
        model, tokenizer = backend.load(name, args.device)
        if args.stage == 'prepare':
            run_panel(model, tokenizer, name, 'dev', 'train', args.batch)
        for panel in ['test', 'questions']:
            phase = 'forecast' if args.stage == 'prepare' else 'score'
            run_panel(model, tokenizer, name, panel, phase, args.batch)
        del model


if __name__ == '__main__':
    main()
