"""Fresh test on English Wikipedia with native Transformers forward passes."""
from contextlib import ExitStack
from hashlib import sha256
import json
from pathlib import Path
import random
import sys
from types import SimpleNamespace

import numpy as np
import torch

from engine import HERE, PARENT, backend
from design import atoms, combinations_for, add_shifts, text_forecasts, KINDS
from diagnostics import response
from transformers import AutoModelForCausalLM, DynamicCache
from tokenizers import Tokenizer

OUT = HERE/'external'
WIKI = 'https://huggingface.co/datasets/wikimedia/wikipedia/resolve/b04c8d1ceb2f5cd4588862100d08de323dccfbaa/20231101.en/train-00000-of-00041.parquet'
FILE_HASH = '382e7f6f09e488b24793a7f7cfc659879d5a22da2cf2efec6491665f0c019677'
REPOS = {'gpt2': ('openai-community/gpt2','607a30d783dfa663caf39e06633721c8d4cfcd7e'),
         'pythia': ('EleutherAI/pythia-410m','9879c9b5f8bea9051dcb0e68dff21493d67e9d4f'),
         **backend.WEIGHTS}
FILES = ['config.json','tokenizer.json','model.safetensors']
HASHES = {
    'gpt2': dict(zip(FILES, ['0daed7749b4f02b8f76240d5444551d7b08712dab4d0adb8239c56ba823bb7b4',
                             '8414cab924d8b9b33013f0d221c5862f365ee9be39c5c2bfae8a5a9e970478a6',
                             '248dfc3911869ec493c76e65bf2fcf7f615828b0254c12b473182f0f81d3a707'])),
    'pythia': dict(zip(FILES, ['d4c11e84a59c8af4d88446bba53b718f7aef740daa070ded08fd6a9a3aca4fc6',
                               'c24618a1b3e6a38167beff1c72cffd126c3a66254347304b50547d12c5f25624',
                               '3e09001631bb18ec8a6f4522f8e6ab26a53099e69228f9822adc91bfbe27511b'])),
    **json.loads((PARENT/'checkpoints.json').read_text())}


def digest(path):
    h = sha256()
    with path.open('rb') as stream:
        while chunk := stream.read(4 << 20):
            h.update(chunk)
    return h.hexdigest()


def checkpoint(tag, device):
    repo, rev = REPOS[tag]
    cache = backend.ROOT/'.cache'
    hf = Path.home()/'.cache/huggingface/hub'
    options = [cache/'idea3_scale'/rev, cache/'frontiers'/repo.split('/')[-1],
               hf/('models--'+repo.replace('/','--'))/'snapshots'/rev,
               hf/'models--gpt2'/'snapshots'/rev if tag=='gpt2' else cache/tag]
    path = next((p for p in options if (p/FILES[-1]).is_file()), None)
    if path is None:
        from huggingface_hub import snapshot_download
        path = Path(snapshot_download(repo, revision=rev, allow_patterns=FILES))
    for f in FILES:
        if digest(path/f) != HASHES[tag][f]:
            raise ValueError(f'Checkpoint mismatch for {tag}/{f}')
    model = AutoModelForCausalLM.from_pretrained(path, local_files_only=True,
              dtype=torch.float32, attn_implementation='eager').eval().to(device)
    return model, Tokenizer.from_file(str(path/'tokenizer.json'))


def sample(text):
    words = text.split(None, 100)
    if len(words) >= 100:
        return ' '.join(words[:100])


def panel():
    import pyarrow.parquet as pq
    path = backend.ROOT/'.cache/idea3_corpus/wiki.parquet'
    if digest(path) != FILE_HASH:
        raise ValueError('Wikipedia shard mismatch')
    shard = pq.read_table(path, columns=['id','text'])
    ix = list(range(len(shard)))
    random.Random(92813).shuffle(ix)
    selected = []
    for i in ix:
        text = sample(shard['text'][i].as_py())
        if text:
            doc = 'wiki'+str(shard['id'][i].as_py())
            selected.append(dict(id=doc, doc=doc, split='test', row=i,
                                 sha=sha256(text.encode()).hexdigest(), text=text))
        if len(selected) == 64:
            break
    assert len({r['doc'] for r in selected}) == 64
    return selected


def modules(model):
    if model.config.model_type == 'gpt2':
        return [(b, b.attn.c_proj, b.mlp.c_proj) for b in model.transformer.h]
    if model.config.model_type == 'gpt_neox':
        return [(b, b.attention.dense, b.mlp.dense_4h_to_h) for b in model.gpt_neox.layers]
    return [(b, b.self_attn.o_proj, b.mlp.down_proj) for b in model.model.layers]


@torch.inference_mode()
def active_neurons(model, ids):
    active = []
    def record(module, inputs):
        active.append(inputs[0][0,-1].abs().argmax())
    with ExitStack() as stack:
        for _, _, mlp in modules(model):
            stack.enter_context(mlp.register_forward_pre_hook(record))
        model(ids, use_cache=False)
    return torch.stack(active).tolist()


@torch.inference_mode()
def edit_logits(model, ids, arms, cached=False):
    """Batch independent masks. Only the last token can be edited."""
    n = len(arms)
    past = None
    if cached:
        # All models are causal. Tokens before the last one cannot change.
        prefix = model(ids[:,:-1], use_cache=True).past_key_values
        past = DynamicCache(ddp_cache_data=[(k.expand(n,-1,-1,-1), v.expand(n,-1,-1,-1))
                                            for k,v in prefix.to_legacy_cache()])
        ids = ids[:,-1:]
    sites = modules(model)
    edits = {}
    for i, arm in enumerate(arms):
        for kind, layer, channels in arm:
            edits.setdefault((kind,layer),[]).append((i,channels))

    def remove(module, inputs, mask):
        x = inputs[0].clone()
        x[:,-1] *= mask
        return (x, *inputs[1:])

    def skip(module, inputs, output, indices):
        x = (output[0] if isinstance(output,tuple) else output).clone()
        x[indices,-1] = inputs[0][indices,-1]
        return (x, *output[1:]) if isinstance(output,tuple) else x

    with ExitStack() as stack:
        from functools import partial
        for (kind, layer), selected in edits.items():
            block, attn, mlp = sites[layer]
            if kind == 'layer':
                hook = partial(skip, indices=[i for i,_ in selected])
                stack.enter_context(block.register_forward_hook(hook))
            else:
                proj = attn if kind == 'head' else mlp
                width = proj.weight.shape[0 if model.config.model_type=='gpt2' else 1]
                count = model.config.num_attention_heads if kind=='head' else width
                mask = torch.ones(n,count)
                for i, channels in selected:
                    mask[i,channels] = 0
                expanded = mask.repeat_interleave(width//count,1).to(ids.device)
                stack.enter_context(proj.register_forward_pre_hook(partial(remove,mask=expanded)))
        out = model(ids.expand(n,-1), past_key_values=past, use_cache=cached)
    return out.logits[:,-1].cpu().numpy()


def distribution(a,b):
    def softmax(z):
        exp = np.exp(z.astype(np.float64)-z.max(axis=1,keepdims=True))
        return exp / exp.sum(axis=1,keepdims=True)
    return np.abs(softmax(a)-softmax(b)).sum(axis=1)/2


def save(path, values):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(values, separators=(',',':'), allow_nan=False))
    tmp.replace(path)


def setup(tag, model, tokenizer, row):
    tokens = tokenizer.encode(row['text'],add_special_tokens=False).ids[-96:]
    assert len(tokens)==96
    ids = torch.tensor([tokens], device=model.device)
    cfg = model.config
    config = SimpleNamespace(num_hidden_layers=cfg.num_hidden_layers,
              num_attention_heads=cfg.num_attention_heads,
              intermediate_size=4*cfg.n_embd if tag=='gpt2' else cfg.intermediate_size)
    active = active_neurons(model, ids)
    edits = [atoms(tag,row['id'],k,config,active) for k in KINDS]
    arms = combinations_for(tag,row['id'])
    singles = edit_logits(model,ids,[[]]+[[x] for group in edits for x in group],cached=True)
    return ids, edits, arms, singles


def forecast(tag, model, tokenizer, panel_rows):
    from replicate_fit import predict
    rows = []
    for row in panel_rows:
        _, edits, arms, singles = setup(tag,model,tokenizer,row)
        for k, kind in enumerate(KINDS):
            group = list(text_forecasts(row,tag,kind,edits[k],arms,singles[0],singles[1+k*8:9+k*8]))
            for r in group:
                r['mask'] = sha256(json.dumps(edits[k]).encode()).hexdigest()
            rows.extend(group)
        if len(rows) % (148*16)==0:
            print(tag, 'forecasts', len(rows), flush=True)
    scales = predict(rows,model.config.num_hidden_layers)
    for i, r in enumerate(rows):
        r['scale'] = {k:float(v[i]) for k,v in scales.items()}
        r['scale']['frozen'] = .9481761106355385*r['interaction']
    save(OUT/f'{tag}_predictions.json',rows)


def measure(tag, model, tokenizer, panel_rows):
    predictions = json.loads((OUT/f'{tag}_predictions.json').read_text())
    rows, audit = [], []
    for j,row in enumerate(panel_rows):
        ids, edits, arms, singles = setup(tag,model,tokenizer,row)
        schedules = [[group[i] for i in a] for group in edits for a in arms]
        joint = edit_logits(model,ids,schedules,cached=True)
        for k, kind in enumerate(KINDS):
            observed = joint[37*k:37*(k+1)]
            single = singles[1+k*8:9+k*8]
            z = add_shifts(singles[0],single,arms)
            tv = distribution(z,observed)
            outcomes = response(singles[0],single,observed,arms)
            correction = (observed[:28]-z[:28]).sum(axis=0,dtype=np.float64)
            outcomes[-1]['half_choice'] = int(np.argmax(z[-1]+.5*correction))
            outcomes[-1]['half_norm'] = float(np.std(observed[-1]-z[-1]-.5*correction))
            mask = sha256(json.dumps(edits[k]).encode()).hexdigest()
            for a, distance, outcome in zip(arms,tv,outcomes):
                old = predictions[len(rows)]
                assert (old['id'],old['kind'],old['arm'],old['mask'])==(row['id'],kind,list(a),mask)
                assert outcome['replay']==old['pred']
                rows.append(dict(**outcome,tv=float(distance)))
        if j==0:
            checks = [([],singles[0])]
            for k, group in enumerate(edits):
                checks.append(([group[0]],singles[1+8*k]))
                for i in (0,28,36):
                    checks.append((schedules[k*37+i],joint[k*37+i]))
            for a,z in checks:
                native = edit_logits(model,ids,[a])[0]
                audit.append(dict(agree=bool(z.argmax()==native.argmax()),
                                  max_diff=float(np.abs(native-z).max())))
        if (j+1)%16==0:
            print(tag,'joint',len(rows),flush=True)
    assert len(rows)==len(predictions)
    save(OUT/f'{tag}_observations.json',dict(audit=audit,rows=rows))


def lock():
    files = [HERE/name for name in ('external_protocol.md','external.py','replicate_fit.py',
                                    'review_controls.py','diagnostics.py','engine.py')]
    files += [PARENT/n for n in ('design.py','backend.py','results/commitment.json','checkpoints.json')]
    files += [OUT/'articles.json']+[OUT/f'{tag}_predictions.json' for tag in REPOS]
    return {str(p.relative_to(PARENT)):digest(p) for p in files}


if __name__ == '__main__':
    import gc
    torch.set_num_threads(5)
    device = 'mps' if torch.backends.mps.is_available() else 'cpu'
    OUT.mkdir(exist_ok=True)
    passages = panel()
    index = [{k:v for k,v in p.items() if k!='text'} for p in passages]
    action = sys.argv[1]
    if action=='forecast':
        if (OUT/'commitment.json').exists() or any(OUT.glob('*observations*')):
            raise ValueError('Run in a fresh copy')
        save(OUT/'articles.json', index)
    elif action=='measure':
        assert index==json.loads((OUT/'articles.json').read_text())
        assert lock()==json.loads((OUT/'commitment.json').read_text())
    else:
        raise ValueError(action)
    for name in REPOS:
        if action=='measure' and (OUT/f'{name}_observations.json').exists():
            continue
        print(name, action, device, flush=True)
        net, tok = checkpoint(name,device)
        (forecast if action=='forecast' else measure)(name,net,tok,passages)
        del net
        gc.collect()
        if device=='mps':
            torch.mps.empty_cache()
    if action=='forecast':
        save(OUT/'commitment.json',lock())

