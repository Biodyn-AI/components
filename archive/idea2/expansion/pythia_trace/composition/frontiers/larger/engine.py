"""Float32 removal experiments on full checkpoints and matched smaller controls."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from types import MethodType

import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent
sys.path.insert(0, str(PARENT))
import backend
from tokenizers import Tokenizer
from transformers import AutoModelForCausalLM


def fingerprint(file, info):
    if file.stat().st_size != info['size']:
        raise ValueError(f'Incomplete file {file}')
    if info['sha256']:
        digest = hashlib.sha256()
        with file.open('rb') as f:
            while chunk := f.read(4 << 20):
                digest.update(chunk)
        return digest.hexdigest() == info['sha256']
    return hashlib.sha1(f"blob {info['size']}\0".encode()+file.read_bytes()).hexdigest() == info['git_sha1']


def weights(family):
    spec = json.loads((HERE/'models.json').read_text())[family]
    path = Path(os.environ.get('SCALE_CACHE', backend.ROOT/'.cache'/'frontiers-larger'))/family
    path.mkdir(parents=True, exist_ok=True)
    for name, info in spec['files'].items():
        target = path/name
        if not target.is_file():
            url = f"https://huggingface.co/{spec['repo']}/resolve/{spec['revision']}/{name}"
            tmp = target.with_suffix(target.suffix + '.part')
            subprocess.run(['curl','-fsSL','--retry','4','-C','-','-o',str(tmp),url], check=True)
            tmp.replace(target)
        if not fingerprint(target, info):
            raise ValueError(f'Checkpoint mismatch for {target}')
    return path


def float_projection(module, x):
    return F.linear(x, module.weight.float())


def cast_on_use(model):
    # Store only source-precision weights between calls. Activations and all
    # contractions use float32, including the readout tied to the embedding.
    for module in model.modules():
        if isinstance(module, torch.nn.Linear):
            assert module.bias is None
            module.forward = MethodType(float_projection, module)
        elif isinstance(module, torch.nn.Embedding):
            module.register_forward_hook(lambda m, args, result: result.float())
        elif type(module).__name__.endswith('RMSNorm'):
            module.float()
    assert model.model.rotary_emb.inv_freq.dtype == torch.float32


def load(tag, device):
    family, size = tag.split('_')
    if size == 'small':
        return backend.load(family, device)
    if size != 'large':
        raise ValueError(tag)
    folder = weights(family)
    model = AutoModelForCausalLM.from_pretrained(folder, local_files_only=True,
              dtype=torch.bfloat16, attn_implementation='eager').eval()
    cast_on_use(model)
    return model.to(device), Tokenizer.from_file(str(folder/'tokenizer.json'))


@torch.inference_mode()
def run_fractional(model, context, schedules, strengths, fixed_later=False):
    """Apply a common removal fraction within each independent candidate."""
    fixed = {}
    if fixed_later:
        # Candidate 0 is the ordinary run, shared by every subsequent candidate.
        assert all(not batch[0] for batch in schedules) and all(t == 1 for t in strengths)
        fixed = backend.deletion_masks(model, [[a[1:] for a in b] for b in schedules])
        schedules = [[a[:1] for a in b] for b in schedules]
    masks = backend.deletion_masks(model, schedules)
    t = torch.as_tensor(strengths, dtype=torch.float32, device=model.device)[None, :, None]
    x = context.last.expand(-1, len(strengths), -1)
    for i, block in enumerate(model.model.layers):
        previous = x
        attention = backend.attention(block.self_attn, block.input_layernorm(x),
                                      context.cache[i], context).transpose(1,2)
        if 'head' in fixed:
            attention = attention - attention[:, :1]*fixed['head'][i,...,None]
        if 'head' in masks:
            attention = attention * (1 - masks['head'][i]*t).unsqueeze(-1)
        x = x + block.self_attn.o_proj(attention.flatten(2))
        inputs = block.post_attention_layernorm(x)
        mlp = block.mlp
        products = mlp.act_fn(mlp.gate_proj(inputs)) * mlp.up_proj(inputs)
        if 'neuron' in fixed:
            products = products - products[:, :1]*fixed['neuron'][i]
        if 'neuron' in masks:
            products = products * (1 - masks['neuron'][i]*t)
        x = x + mlp.down_proj(products)
        if 'layer' in fixed:
            x = x - (x[:, :1]-previous[:, :1])*fixed['layer'][i]
        if 'layer' in masks:
            mix = masks['layer'][i]*t
            x = x * (1 - mix) + previous * mix
    return model.lm_head(model.model.norm(x))
