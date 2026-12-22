"""One checkpoint at a time. Lock all singleton forecasts before any joint run."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import tempfile
import time
import numpy as np
import torch

from engine import HERE, PARENT, backend, load, run_fractional
from design import KINDS, DOUBLES, atoms, combinations_for, add_shifts, text_forecasts
from diagnostics import response, strength_metrics, interaction_metrics, STRENGTHS, SUBSETS, rms
import risk
import scaling

ARCHIVE = PARENT/'results'
OUT = HERE/'results'


def read(path):
    return json.loads(path.read_bytes())


def save(path, data):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, allow_nan=False, separators=(',',':')))
    tmp.replace(path)


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def projections(rows):
    if any('actual' in row for row in rows):
        raise ValueError('Pre-intervention forecasts only')
    original = read(ARCHIVE/'commitment.json')
    for f in ('risk_predictions.json','scale_predictions.json','smol_dev_train.json','qwen_dev_train.json'):
        if original['results/'+f] != sha(ARCHIVE/f):
            raise ValueError(f'Original artifact changed: {f}')
    model = read(ARCHIVE/'risk_predictions.json')['model']
    constants = read(ARCHIVE/'scale_predictions.json')['constants']
    scores = risk.predict(model,rows)
    scales = scaling.extrapolate(constants,rows)
    # Stronger energy controls, calibrated once on exactly the old development doubles.
    pairs = [r for f in ('smol','qwen') for group in read(ARCHIVE/f'{f}_dev_train.json')['records'].values()
             for r in group if r['size']==2]
    x,y = np.log([[r['energy'],r['residual']] for r in pairs]).T
    beta,intercept = np.polyfit(x,y,1)
    e = np.array([r['energy'] for r in rows])
    scales['square'] = e**2 * np.exp(np.mean(y-2*x))
    scales['power'] = np.exp(intercept)*e**beta
    for i,r in enumerate(rows):
        r['scores'] = {k:float(v[i]) for k,v in scores.items()}
        r['scale'] = {k:float(v[i]) for k,v in scales.items()}


def plans_for(batch,family,cfg,active):
    return [[atoms(family,r['id'],k,cfg,channels) for k in KINDS]
            for r,channels in zip(batch,active)]


def mask_hash(plan):
    return sha256(json.dumps(plan).encode()).hexdigest()


def raw(model,context,schedules,**kwargs):
    if kwargs:
        result = run_fractional(model,context,schedules,**kwargs)
    else:
        result = backend.run_edits(model,context,schedules)
    scores = result.cpu().numpy()
    if not np.isfinite(scores).all():
        raise ValueError('Nonfinite score')
    return scores


def diagnostics(model,context,plans,arms,kind_ix,base,scores):
    # A full pair intervention in which the later removal subtracts a clean write.
    anchored = raw(model,context,[[[]]+[[p[a],p[b]] for a,b in DOUBLES] for p in plans],
                   strengths=[1.]*29,fixed_later=True)
    treatments = [(t,arm) for t in STRENGTHS for arm in SUBSETS]
    subset = [[p[i] for i in a[28]] for p,a in zip(plans,arms)]
    soft = raw(model,context,[[[]]+[[p[i] for i in arm] for _,arm in treatments] for p in subset],
               strengths=[0.]+[t for t,_ in treatments])
    for i,control in enumerate(base):
        singles = control[1+8*kind_ix:9+8*kind_ix]
        pred = add_shifts(control[0],singles,DOUBLES)
        decomposition = [interaction_metrics(pred[j],scores[i,j],anchored[i,1+j]) for j in range(28)]
        groups = np.split(soft[i,1:],len(STRENGTHS))
        fractions = [dict(t=t,**strength_metrics(soft[i,0],group)) for t,group in zip(STRENGTHS,groups)]
        yield decomposition,dict(arm=list(arms[i][28]),fractions=fractions,
                    noop=rms(soft[i,0]-context.clean[i].cpu().numpy()),
                    endpoint=rms(soft[i,-1]-scores[i,28]))


@torch.inference_mode()
def experiment(model,examples,family,cache,batch_size,seal):
    forecast,observed,traces = [],[],[]
    start = time.monotonic()
    contexts = []
    for pos in range(0,len(examples),batch_size):
        batch = examples[pos:pos+batch_size]
        state = backend.prepare(model,[r['tokens'] for r in batch])
        plans = plans_for(batch,family,model.config,state.active)
        arms = [combinations_for(family,r['id']) for r in batch]
        singles = raw(model,state,[[[]]+[[a] for group in p for a in group] for p in plans])
        np.save(cache/f'{pos}.npy',singles)
        ordinary = state.clean.cpu().numpy()
        for k,kind in enumerate(KINDS):
            for i,r in enumerate(batch):
                control = singles[i,0]
                mask = mask_hash(plans[i][k])
                discrepancy = rms(control-ordinary[i])
                subset = singles[i,1+8*k:9+8*k]
                for f in text_forecasts(r,family,kind,plans[i][k],arms[i],control,subset):
                    forecast.append(dict(**f,genre=r['genre'],mask=mask,noop=discrepancy))
        contexts.append((pos,state,plans,arms))
        print('single',pos+len(batch),round(time.monotonic()-start,1),flush=True)
    projections(forecast)
    seal(forecast)
    for pos,state,plans,arms in contexts:
        batch = examples[pos:pos+batch_size]
        base = np.load(cache/f'{pos}.npy',mmap_mode='r')
        for k,kind in enumerate(KINDS):
            p = [all_kinds[k] for all_kinds in plans]
            schedule = [[[group[ix] for ix in a] for a in choices] for group,choices in zip(p,arms)]
            scores = raw(model,state,schedule)
            extra = list(diagnostics(model,state,p,arms,k,base,scores)) if pos < 8 else []
            for i,r in enumerate(batch):
                outcomes = response(base[i,0],base[i,1+8*k:9+8*k],scores[i],arms[i])
                if extra:
                    pair,trace = extra[i]
                    for measurement,split in zip(outcomes,pair):
                        measurement.update(split)
                    traces.append(dict(id=r['id'],kind=kind,**trace))
                for arm,outcome in zip(arms[i],outcomes):
                    expected = forecast[len(observed)]
                    assert (r['id'],kind,list(arm)) == (expected['id'],expected['kind'],expected['arm'])
                    assert expected['pred'] == outcome['replay']
                    observed.append(outcome)
            del scores
        print('joint',pos+len(batch),round(time.monotonic()-start,1),flush=True)
    return forecast,observed,traces


def lock(folder,rows,tag,batch):
    target = folder/'predictions.json'
    save(target,rows)
    files = [HERE/name for name in ['protocol.md','theory.md','models.json','passages.json',
             'validation.py','diagnostics.py','engine.py','analysis_large.py']]
    files += [PARENT/p for p in ('backend.py','risk.py','scaling.py','design.py','transfer.py',
                                'checkpoints.json','results/commitment.json')]
    inventory = {str(f.relative_to(PARENT)):sha(f) for f in files+[target]}
    save(folder/'commitment.json',dict(tag=tag,batch=batch,files=inventory))
    print('locked',tag,len(rows),sha(folder/'commitment.json'),flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('tag',choices=['smol_small','smol_large','qwen_small','qwen_large'])
    parser.add_argument('--batch',type=int,choices=[2,4,8],default=4)
    parser.add_argument('--device',default='mps')
    args = parser.parse_args()
    folder = OUT/args.tag
    folder.mkdir(exist_ok=True,parents=True)
    if (folder/'commitment.json').exists():
        raise FileExistsError('Retain the sealed run and use a separate output directory')
    torch.set_num_threads(4)
    model,tok = load(args.tag,args.device)
    print(args.tag,model.config.num_hidden_layers,'blocks',flush=True)
    passages = read(HERE/'passages.json')
    assert len({r['doc'] for r in passages}) == len(passages) == 32
    records = [dict(**r,tokens=tok.encode(r['prompt'],add_special_tokens=False).ids) for r in passages]
    with tempfile.TemporaryDirectory() as tmp:
        _,outcomes,traces = experiment(model,records,args.tag.split('_')[0],Path(tmp),args.batch,
                                       lambda rows: lock(folder,rows,args.tag,args.batch))
        save(folder/'observations.json',outcomes)
        save(folder/'strength.json',traces)


if __name__ == '__main__':
    main()
