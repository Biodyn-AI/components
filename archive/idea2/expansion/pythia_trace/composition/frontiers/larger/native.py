"""Full, unpadded CPU checks on the first new passage of each checkpoint."""
from contextlib import ExitStack
import sys
import numpy as np
import torch

from validation import OUT, HERE, load, read, save, mask_hash, atoms, KINDS
from summarize import cases
from audit import ordinary


def decision(scores, target, gap=None):
    winner = int(scores.argmax())
    lead = float(scores[winner] - np.partition(scores,-2)[-2])
    return dict(cpu=winner,saved=target,match=winner==target,near_tie=lead<.01,
                gap_error=None if gap is None else abs(lead-gap))


@torch.inference_mode()
def full_batch(model,ids,arms):
    """Each CPU row reruns every position, with hooks only on the last one."""
    def zero(row,channels,width):
        def replace(m,args):
            x = args[0].clone()
            x[row,-1].unflatten(-1,(-1,width))[channels] = 0
            return (x,)
        return replace

    def skip(row):
        def replace(m,args,out):
            x = out.clone()
            x[row,-1] = args[0][row,-1]
            return x
        return replace

    with ExitStack() as stack:
        for i,edits in enumerate(arms):
            for kind,j,channels in edits:
                b = model.model.layers[j]
                if kind=='head':
                    handle = b.self_attn.o_proj.register_forward_pre_hook(zero(i,channels,b.self_attn.head_dim))
                elif kind=='neuron':
                    handle = b.mlp.down_proj.register_forward_pre_hook(zero(i,channels,1))
                else:
                    assert kind=='layer'
                    handle = b.register_forward_hook(skip(i))
                stack.enter_context(handle)
        out = model(input_ids=ids.repeat(len(arms),1),use_cache=False,logits_to_keep=1)
        return out.logits[:,-1].double().numpy()


@torch.inference_mode()
def check(tag):
    folder = OUT/tag
    rows = cases(folder)
    model,tok = load(tag,'cpu')
    row = read(HERE/'passages.json')[0]
    ids = torch.tensor([tok.encode(row['prompt'],add_special_tokens=False).ids])
    base,active = ordinary(model,ids)
    checks = [dict(stage='ordinary',**decision(base,rows[0]['clean'],rows[0]['clean_gap']))]
    arms,panels = [],[]
    for kind in KINDS:
        actual = [r for r in rows if r['id']==row['id'] and r['kind']==kind]
        plan = atoms(tag.split('_')[0],row['id'],kind,model.config,active)
        assert mask_hash(plan)==actual[0]['mask']
        panels.append((kind,actual))
        arms.extend([[plan[j]] for j in actual[7]['arm']])
        arms.extend([[plan[c] for c in actual[j]['arm']] for j in (7,28,36)])
    replays = iter(full_batch(model,ids,arms))
    for kind,actual in panels:
        double = actual[7]
        predicted = base.copy()
        for i,j in enumerate(double['arm']):
            single = next(replays)
            predicted += single-base
            checks.append(dict(stage='single',kind=kind,arm=j,
                          **decision(single,double['single_winners'][i])))
        checks.append(dict(stage='additive',kind=kind,**decision(predicted,double['pred'],double['gap'])))
        for j in (7,28,36):
            test = actual[j]
            joint = next(replays)
            checks.append(dict(stage='joint',kind=kind,arm=j,
                               **decision(joint,test['actual'],test['actual_gap'])))
        print(tag,kind,flush=True)
    stats = dict(forwards=21, decisions=len(checks), matches=sum(r['match'] for r in checks),
                 max_margin_error=max(r['gap_error'] or 0 for r in checks))
    print(tag,stats,flush=True)
    save(folder/'audit.json',dict(stats=stats,checks=checks))


if __name__ == '__main__':
    torch.set_num_threads(4)
    for model_name in sys.argv[1:]:
        check(model_name)
