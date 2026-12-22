"""Last-position interventions for SmolLM2 and Qwen3 with a shared causal prefix."""
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path

import hashlib
import os
import json

import numpy as np
import torch
from tokenizers import Tokenizer
from transformers.utils import import_utils

# No training, metrics or scientific Python extensions are needed for inference.
import_utils._sklearn_available = False
import_utils._scipy_available = False
from transformers import AutoModelForCausalLM
from transformers.models.llama.modeling_llama import apply_rotary_pos_emb, repeat_kv


ROOT = Path(__file__).resolve().parents[5]
WEIGHTS = {
    'smol': ('HuggingFaceTB/SmolLM2-360M-Instruct', 'a10cc1512eabd3dde888204e902eca88bddb4951'),
    'qwen': ('Qwen/Qwen3-0.6B', 'c1899de289a04d12100db370d81485cdf75e47ca'),
}


def load(name, device):
    repo, revision = WEIGHTS[name]
    cache = Path(os.environ.get('FRONTIERS_MODELS', ROOT / '.cache' / 'frontiers'))
    folder = cache / repo.split('/')[-1]
    if not folder.exists():
        from huggingface_hub import snapshot_download
        folder = Path(snapshot_download(repo, revision=revision, allow_patterns=[
            'config.json', 'tokenizer.json', 'model.safetensors']))
    manifest = json.loads(Path(__file__).with_name('checkpoints.json').read_text())
    for filename, checksum in manifest[name].items():
        h = hashlib.sha256()
        with (folder / filename).open('rb') as f:
            for chunk in iter(lambda: f.read(2**22), b''):
                h.update(chunk)
        if h.hexdigest() != checksum:
            raise ValueError(f'Unexpected checkpoint file: {folder / filename}')
    tokenizer = Tokenizer.from_file(str(folder / 'tokenizer.json'))
    model = AutoModelForCausalLM.from_pretrained(
        folder, local_files_only=True, attn_implementation='eager', dtype=torch.float32)
    return model.eval().to(device), tokenizer


@dataclass
class State:
    clean: torch.Tensor
    active: np.ndarray
    last: torch.Tensor
    cache: object
    mask: torch.Tensor
    rotary: tuple


@torch.inference_mode()
def prepare(model, sequences):
    if model.training or model.config.model_type not in ('llama', 'qwen3'):
        raise ValueError('Expected an eval-mode SmolLM2 or Qwen3 checkpoint')
    length = max(map(len, sequences))
    pad = [length - len(seq) for seq in sequences]
    ids = torch.tensor([[0] * n + list(seq) for seq, n in zip(sequences, pad)], device=model.device)
    valid = (torch.arange(length)[None] >= torch.tensor(pad)[:, None]).to(model.device)
    # Anchor data-dependent neuron choices once, in the unedited calculation.
    active = []
    def record(module, inputs):
        active.append(inputs[0][:, -1].abs().argmax(dim=-1))
    with ExitStack() as stack:
        for block in model.model.layers:
            stack.enter_context(block.mlp.down_proj.register_forward_pre_hook(record))
        ordinary = model.model(input_ids=ids, attention_mask=valid.long(), use_cache=True)
    last = model.model.embed_tokens(ids[:, -1:])
    rotary = model.model.rotary_emb(last, torch.tensor([[length - 1]], device=model.device))
    return State(model.lm_head(ordinary.last_hidden_state[:, -1]),
                 torch.stack(active, dim=1).cpu().numpy(), last, ordinary.past_key_values,
                 ~valid[:, None, None, :], rotary)


def attention(module, inputs, prefix, state):
    # The second axis indexes independent worlds, never tokens in a sequence.
    def project(projection):
        return projection(inputs).unflatten(-1, (-1, module.head_dim)).transpose(1, 2)
    query, key, value = map(project, (module.q_proj, module.k_proj, module.v_proj))
    if hasattr(module, 'q_norm'):
        query, key = module.q_norm(query), module.k_norm(key)
    query, key = apply_rotary_pos_emb(query, key, *state.rotary)
    groups = module.num_key_value_groups
    past_key, past_value = (repeat_kv(x[:, :, :-1], groups) for x in prefix)
    before = query @ past_key.transpose(-1, -2)
    current = (query * repeat_kv(key, groups)).sum(-1, keepdim=True)
    scores = torch.cat((before, current), dim=-1) * module.scaling
    prob = scores.masked_fill(state.mask, -torch.inf).softmax(-1)
    return prob[..., :-1] @ past_value + prob[..., -1:] * repeat_kv(value, groups)


def deletion_masks(model, schedules):
    cfg = model.config
    shape = (cfg.num_hidden_layers, len(schedules), len(schedules[0]))
    sizes = dict(head=cfg.num_attention_heads, neuron=cfg.intermediate_size, layer=1)
    masks = {}
    for i, arms in enumerate(schedules):
        for j, edits in enumerate(arms):
            for kind, layer, indices in edits:
                if kind not in masks:
                    masks[kind] = np.zeros((*shape, sizes[kind]), dtype=bool)
                masks[kind][layer, i, j, 0 if kind == 'layer' else list(indices)] = True
    return {key: torch.from_numpy(mask).to(model.device) for key, mask in masks.items()}


@torch.inference_mode()
def run_edits(model, state, schedules):
    masks = deletion_masks(model, schedules)
    x = state.last.expand(-1, len(schedules[0]), -1)
    for i, block in enumerate(model.model.layers):
        previous = x
        values = attention(block.self_attn, block.input_layernorm(x), state.cache[i], state)
        values = values.transpose(1, 2)
        if 'head' in masks:
            values = values.masked_fill(masks['head'][i, ..., None], 0.)
        x = x + block.self_attn.o_proj(values.flatten(2))
        inputs = block.post_attention_layernorm(x)
        mlp = block.mlp
        products = mlp.act_fn(mlp.gate_proj(inputs)) * mlp.up_proj(inputs)
        if 'neuron' in masks:
            products = products.masked_fill(masks['neuron'][i], 0.)
        x = x + mlp.down_proj(products)
        if 'layer' in masks:
            x = torch.where(masks['layer'][i], previous, x)
    return model.lm_head(model.model.norm(x))
