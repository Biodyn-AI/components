"""Recount decisions from sealed predictions and held-out joint observations."""
from hashlib import sha256
import json
from math import log2, sqrt
from pathlib import Path
import sys
import numpy as np
from analysis_large import analyze
from scaling import breakdown

HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_bytes())


def cases(folder):
    for name,digest in read(folder/'commitment.json')['files'].items():
        if sha256((HERE.parent/name).read_bytes()).hexdigest() != digest:
            raise ValueError(f'Changed commitment input {name}')
    preds = read(folder/'predictions.json')
    observed = read(folder/'observations.json')
    rows = [dict(**f,**r) for f,r in zip(preds,observed,strict=True)]
    assert len({(r['id'],r['kind'],tuple(r['arm'])) for r in rows})==len(rows)==4736
    assert all(r['pred']==r['replay'] for r in rows)
    return rows


def slopes(traces):
    result = []
    for i in range(3):
        row = dict(t=traces[0]['fractions'][i]['t'])
        for key in ('residual','pair_sum','higher'):
            raw,measurable = [],[]
            for trace in traces:
                a,b = [r[key] for r in trace['fractions'][i:i+2]]
                if min(a,b) > 0:
                    raw.append(log2(b/a))
                    if min(a,b) > 10 * max(trace['noop'],.000002):
                        measurable.append(raw[-1])
            row[key] = dict(n=len(raw),raw=float(np.median(raw)) if raw else None,
                            resolved=len(measurable),
                            median=float(np.median(measurable)) if measurable else None,
                            quartiles=np.percentile(measurable,[25,75]).tolist() if measurable else None)
        result.append(row)
    return result


def norm(rows,key):
    return sqrt(sum(r[key]**2 for r in rows))


def ratio(x,y):
    return x/y if y else None


def pair_checks(rows):
    changed = [r for r in rows if r['actual']!=r['clean']]
    hits = lambda key: sum(r[key]==r['actual'] for r in rows)
    return dict(n=len(rows),alignment=ratio(norm(rows,'pair_sum'),norm(rows,'quadrature')),
                relative_higher=ratio(norm(rows,'higher'),norm(rows,'residual')),
                pair_scale=ratio(norm(rows,'quadrature'),norm(rows,'interaction')),
                error_reduced=sum(r['higher']<r['residual'] for r in rows),
                changes=len(changed),initial=sum(r['actual']==r['pred'] for r in changed),
                corrected=sum(r['actual']==r['corrected'] for r in changed),
                net=hits('corrected')-hits('pred'))


def path_checks(rows):
    write,curve,total = [norm(rows,k) for k in ('changing_write','curvature','residual')]
    return dict(n=len(rows),write_over_total=ratio(write,total),curvature_over_total=ratio(curve,total),
                cosine=ratio(sum(r['cross'] for r in rows),2*write*curve),
                larger_write=sum(r['changing_write']>r['curvature'] for r in rows))


def report(folder):
    rows = cases(folder)
    traces = read(folder/'strength.json')
    assert len(traces)==32
    metrics = analyze(rows)
    valid = [r for r in rows if r['residual']>0 and min(r['scale'].values())>0]
    metrics['scale'] = breakdown(valid,{k:[r['scale'][k] for r in valid] for k in valid[0]['scale']})
    metrics['numerics'] = dict(max_noop=max(r['noop'] for r in rows),
                               max_endpoint=max(r['endpoint'] for r in traces),
                               near_tie=sum(r['actual_gap']<.01 for r in rows))
    metrics['diagnostics'] = {}
    for kind in ('all','head','neuron','group','layer'):
        sample = [r for r in rows if kind=='all' or r['kind']==kind]
        soft = [r for r in traces if kind=='all' or r['kind']==kind]
        metrics['diagnostics'][kind] = dict(
            slope=slopes(soft),path=path_checks([r for r in sample if 'cross' in r]),
            pairs={str(n):pair_checks([r for r in sample if r['size']==n]) for n in (4,8)})
    (folder/'summary.json').write_text(json.dumps(metrics,indent=2,allow_nan=False))
    return metrics


if __name__ == '__main__':
    for name in sys.argv[1:]:
        metrics = report(HERE/'results'/name)
        print(name,metrics['counts']['all'],metrics['paired'])
