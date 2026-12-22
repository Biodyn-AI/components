"""Descriptive checks on how the selective forecasts mix easy and difficult edits."""
import json
from pathlib import Path
import numpy as np
import risk
from transfer import quota_errors


def audit_ranking(rows, values):
    alarm = np.array([r['clean'] != r['pred'] for r in rows])
    safe = np.argsort(values, kind='stable')[:len(rows)//2]
    selected = [r for r in rows if r['clean'] != r['pred']]
    return dict(alarms_in_safe_half=int(alarm[safe].sum()),
                balanced_alarm_errors=quota_errors(selected, np.array(values)[alarm]))


if __name__ == '__main__':
    from report import scored_rows
    from study import verify
    verify()
    verify('cross_commitment.json')
    rows = scored_rows()
    root = Path('results')
    scores = json.loads((root/'risk_predictions.json').read_bytes())['scores']
    scores['cross'] = json.loads((root/'cross_predictions.json').read_bytes())['scores']
    checks = {k:audit_ranking(rows, v) for k,v in scores.items()}
    alarms = np.array([r['clean'] != r['pred'] for r in rows])
    switch = risk.evaluate([r for r in rows if r['clean']!=r['pred']],
                           {k:np.array(v)[alarms] for k,v in scores.items()})
    (root/'sensitivity.json').write_text(json.dumps(dict(checks=checks, switch=switch),indent=2))
