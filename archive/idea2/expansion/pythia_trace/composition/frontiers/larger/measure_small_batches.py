"""Run the frozen Wikipedia measurement with less memory for the remaining models."""
import gc
import json

import numpy as np


def restrict_batch(evaluate):
    def run(model, ids, arms, cached=False):
        if len(arms) != 148:
            return evaluate(model, ids, arms, cached=cached)
        # One edit kind at a time. No change to individual runs or the full-context audit.
        return np.concatenate([evaluate(model, ids, arms[i:i+37], cached=cached)
                               for i in range(0, 148, 37)])
    return run


if __name__ == '__main__':
    import external as study
    import torch

    torch.set_num_threads(5)
    device = 'mps' if torch.backends.mps.is_available() else 'cpu'
    passages = study.panel()
    index = [{k:v for k,v in row.items() if k != 'text'} for row in passages]
    assert index == json.loads((study.OUT/'articles.json').read_text())
    assert study.lock() == json.loads((study.OUT/'commitment.json').read_text())
    # Match the archived run. GPT-2 completed in one batch per article.
    original = study.edit_logits
    for tag in study.REPOS:
        if (study.OUT/f'{tag}_observations.json').exists():
            continue
        study.edit_logits = original if tag == 'gpt2' else restrict_batch(original)
        print(tag, 'measure', device, flush=True)
        model, tokenizer = study.checkpoint(tag, device)
        study.measure(tag, model, tokenizer, passages)
        del model
        gc.collect()
        if device == 'mps':
            torch.mps.empty_cache()
