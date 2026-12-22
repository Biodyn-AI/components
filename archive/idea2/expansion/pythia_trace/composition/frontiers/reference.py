"""Full-sequence audit using native Transformers 4.57 decoder modules."""
from contextlib import ExitStack

import torch


def _zero_final(indices, width):
    """Treat the projection input as groups of contiguous channels."""
    indices = list(indices)

    def intervene(module, args):
        x = args[0].clone()
        grouped = x.unflatten(-1, (-1, width))
        if any(i < 0 or i >= grouped.size(-2) for i in indices):
            raise IndexError('Head or neuron outside the projection input')
        grouped[:, -1, indices] = 0
        return (x,)

    return intervene


def _skip_final(module, args, output):
    edited = output.clone()
    edited[:, -1] = args[0][:, -1]
    return edited


@torch.inference_mode()
def logits(model, ids, edits):
    """Apply (kind, layer, indices) edits to the last position in every row.

    Supply an eval-mode Llama or Qwen3 causal LM, eager attention for audits,
    and equal-length tokenized inputs without padding. Each hook composes
    with earlier hooks on its module and is removed even if a run fails.
    """
    if model.training:
        raise ValueError('Call model.eval() first')
    layers = model.model.layers
    with ExitStack() as stack:
        for kind, i, indices in edits:
            if not 0 <= i < len(layers):
                raise IndexError('Decoder layer outside the model')
            block = layers[i]
            if kind == 'head':
                attn = block.self_attn
                hook = attn.o_proj.register_forward_pre_hook(_zero_final(indices, attn.head_dim))
            elif kind == 'neuron':
                hook = block.mlp.down_proj.register_forward_pre_hook(_zero_final(indices, 1))
            elif kind == 'layer':
                hook = block.register_forward_hook(_skip_final)
            else:
                raise ValueError(f'Unknown intervention {kind!r}')
            stack.enter_context(hook)
        return model(input_ids=ids, use_cache=False, logits_to_keep=1).logits[:, -1]
