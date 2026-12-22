"""Exploratory decision-level checks on the archived Wikipedia test."""
from hashlib import sha256
import json
import sys

import numpy as np

from external_report import HERE, OUT, budget


def check_budget(rows):
    # Reuse the original top-quarter quotas, cutoff ties and article resampling.
    checks = {}
    for baseline in ('gap', 'control'):
        candidates = []
        for r in rows:
            if r['size'] not in (2, 4):
                continue
            denom = r['gap'] + 1e-6
            score = -r['gap'] if baseline == 'gap' else r['scale']['control']/denom
            scales = dict(control=score, augmented=r['scale']['augmented']/denom)
            candidates.append(dict(r, scale=scales))
        checks[baseline] = budget(candidates)
    stats = checks['control']
    found = {k: v['control']['errors_found'] for k, v in checks.items()}
    found['augmented'] = stats['augmented']['errors_found']
    return dict(n=stats['n'], verified=stats['verified'], errors=stats['errors'], found=found,
                augmented_minus_gap=checks['gap']['augmented_minus_control']['errors_found'],
                augmented_minus_control=stats['augmented_minus_control']['errors_found'])


def switch_counts(rows):
    changed = [r for r in rows if r['actual'] != r['clean']]
    joint = [r for r in changed if all(w == r['clean'] for w in r['single_winners'])]

    def false_calls(key):
        return sum(r['actual'] == r['clean'] != r[key] for r in rows)

    return dict(n=len(rows), true_switches=len(changed), joint_only=len(joint),
                joint_recovered=sum(r['pred']==r['actual'] for r in joint),
                recovered=sum(r['pred']==r['actual'] for r in changed),
                copy_recovered=sum(r['copy']==r['actual'] for r in changed),
                false_calls=false_calls('pred'), copy_false_calls=false_calls('copy'))


def energy_match(rows):
    def by_site(kind):
        return {(r['doc'], tuple(r['arm'])): r['energy'] for r in rows
                if r['kind'] == kind and r['size'] == 8}

    head, block = by_site('head'), by_site('layer')
    if not head or head.keys() != block.keys():
        raise ValueError('Expected paired head and block edits at identical sites')
    ratios = np.array([block[k]/head[k] for k in head])
    return dict(n=len(head), median_block_over_head=float(np.median(ratios)),
                within_1_1x=int(((ratios >= 1/1.1) & (ratios <= 1.1)).sum()))


def report(tag):
    forecasts = json.loads((OUT/f'{tag}_predictions.json').read_bytes())
    outcomes = json.loads((OUT/f'{tag}_observations.json').read_bytes())['rows']
    rows = [dict(**f, **o) for f, o in zip(forecasts, outcomes, strict=True)]
    if len(rows) != 9472 or any(r['pred'] != r['replay'] or r['model'] != tag for r in rows):
        raise ValueError('Unexpected trial grid or prediction mismatch')
    return dict(budget=check_budget(rows), switches=switch_counts(rows), energy=energy_match(rows))


if __name__ == '__main__':
    for name, digest in json.loads((OUT/'commitment.json').read_bytes()).items():
        if sha256((HERE.parent/name).read_bytes()).hexdigest() != digest:
            raise ValueError(f'Changed commitment input {name}')
    tags = sys.argv[1:] or ('gpt2', 'pythia', 'smol', 'qwen')
    print(json.dumps({tag: report(tag) for tag in tags}, allow_nan=False, indent=2))
