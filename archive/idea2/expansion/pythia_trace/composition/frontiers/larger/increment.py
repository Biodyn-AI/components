"""Exploratory paired comparisons against stronger controls on the same books."""
from collections import defaultdict
import json
from pathlib import Path
import numpy as np
from analysis_large import _paired
from summarize import cases


def magnitude_interval(rows):
    by_doc = defaultdict(list)
    for r in rows:
        s = r['scale']
        if r['residual']>0 and min(s.values())>0:
            ratios = np.array([s[k] for k in ('power','square','interaction')])/r['residual']
            loss = np.abs(np.log(ratios))
            by_doc[r['genre'],r['doc']].append(loss[:2]-loss[2])
    keys = sorted(by_doc)
    rng = np.random.default_rng(59128)
    reps = np.zeros((2000,len(keys)))
    for genre in sorted({k[0] for k in keys}):
        indices = [i for i,k in enumerate(keys) if k[0]==genre]
        reps[:,indices] = rng.multinomial(len(indices),np.ones(len(indices))/len(indices),len(reps))
    totals = np.array([np.sum(by_doc[k],axis=0) for k in keys])
    counts = np.array([len(by_doc[k]) for k in keys])
    estimate = np.exp(totals.sum(axis=0)/counts.sum())
    rep = np.exp((reps @ totals)/(reps @ counts)[:,None])
    return {k:dict(ratio=float(estimate[j]),ci95=np.percentile(rep[:,j],[2.5,97.5]).tolist())
            for j,k in enumerate(('power','square'))}


if __name__ == '__main__':
    for folder in sorted((Path(__file__).parent/'results').glob('*_large')):
        rows = cases(folder)
        idx = np.array([i for i,r in enumerate(rows) if r['clean']!=r['pred']])
        # Reuse the paired book bootstrap, replacing its reference score.
        scores = {name:np.array([rows[i]['scores'][key] for i in idx])
                  for name,key in [('margin','interaction'),('full','full')]}
        stats = dict(error_factor_ratios=magnitude_interval(rows),
                     learned_vs_product=_paired(rows,idx,scores))
        (folder/'increment.json').write_text(json.dumps(stats,indent=2))
