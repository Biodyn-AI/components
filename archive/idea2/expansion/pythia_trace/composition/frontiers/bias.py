"""Exploratory arithmetic decomposition of changes on matched answer orders."""
import json
from pathlib import Path
import numpy as np
from behavior import records


def explain(before, after):
    # Both orders win iff mean signed margin exceeds absolute half-difference.
    retain = ~(before > 0).all(axis=1) & (after > 0).all(axis=1)
    def split(margins):
        x, y = margins[retain].T
        return (x + y)/2, abs(x-y)/2
    c0, b0 = split(before)
    c1, b1 = split(after)
    bias, content = c0 > b1, c1 > b0
    return dict(n=int(retain.sum()), bias_only=int((bias & ~content).sum()),
                content_only=int((content & ~bias).sum()), both_needed=int((~bias & ~content).sum()),
                either=int((bias & content).sum()), weaker_letter_bias=int((b1 < b0).sum()),
                stronger_content_preference=int((c1 > c0).sum()))


if __name__ == '__main__':
    root = Path('results')
    out = {}
    signs = np.array([1 if r['correct']=='A' else -1 for r in records()])
    for name in ('smol', 'qwen'):
        choices = json.loads((root / f'{name}_questions_forecast.json').read_bytes())['choices']
        scores = json.loads((root / f'{name}_questions_score.json').read_bytes())['records']
        for kind, selected in choices.items():
            raw = np.array([r['ab'] for r in scores[kind]], dtype=float)
            letter = raw[:,:,0] - raw[:,:,1]
            margins = signs[:,None]*letter
            arms = [9 + selected[r['item']]['ab']['correct'] for r in records()]
            before = margins[:,0].reshape(-1,2)
            after = margins[np.arange(len(arms)),arms].reshape(-1,2)
            out[name+'_'+kind] = dict(**explain(before,after),
                clean_A=int((letter[:,0]>0).sum()), clean_B=int((letter[:,0]<0).sum()),
                same_letter=int((before.prod(axis=1)<0).sum()),
                same_letter_after=int((after.prod(axis=1)<0).sum()))
    (root/'bias.json').write_text(json.dumps(out, indent=2))
