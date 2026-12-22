"""Withhold the second ordering from the selector and test it separately."""
import numpy as np
from control import _margins


def first_order(rows, ab, outside):
    margins = _margins(rows, ab, outside, 28)
    return {mode: {target: s[:, :, 0].argmax(axis=1).tolist() for target, s in values.items()}
            for mode, values in margins.items()}


def evaluate(rows, ab, outside, choices):
    margins = _margins(rows, ab, outside, 37)
    def score(wins, arms):
        pre = wins[:, 0]
        post = wins[np.arange(len(arms)), np.array(arms)+9]
        return dict(n=len(arms), clean_seen=int(pre[:,0].sum()), clean_unseen=int(pre[:,1].sum()),
                    seen=int(post[:,0].sum()), unseen=int(post[:,1].sum()),
                    unseen_fixes=int((post[:,1] & ~pre[:,1]).sum()),
                    unseen_losses=int((~post[:,1] & pre[:,1]).sum()),
                    both=int(post.all(axis=1).sum()), clean_both=int(pre.all(axis=1).sum()))
    return {mode: {target: score(s > 0, choices[mode][target]) for target, s in values.items()}
            for mode, values in margins.items()}
