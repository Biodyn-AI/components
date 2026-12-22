"""Draw the components and compute pre-intervention predictions from eight singles."""
from itertools import combinations
from math import sqrt
import random

import numpy as np


KINDS = ('head', 'group', 'layer', 'neuron')
DOUBLES = list(combinations(range(8), 2))


def draw(model, key, stream):
    return random.Random(f'joint-v1/{model}/{key}/{stream}')


def atoms(model, key, kind, cfg, active):
    layers = sorted(draw(model, key, 'depths').sample(range(cfg.num_hidden_layers), 8))
    rng = draw(model, key, kind)
    edits = []
    for layer in layers:
        if kind == 'head':
            channels = sorted(rng.sample(range(cfg.num_attention_heads), 2))
        elif kind == 'group':
            channels = sorted(rng.sample(range(cfg.intermediate_size), cfg.intermediate_size // 8))
        elif kind == 'neuron':
            channels = [int(active[layer])]
        elif kind == 'layer':
            channels = []
        else:
            raise ValueError(kind)
        edits.append(('neuron' if kind == 'group' else kind, layer, channels))
    return edits


def combinations_for(model, key):
    fours = draw(model, key, 'quads').sample(list(combinations(range(8), 4)), 8)
    return DOUBLES + fours + [tuple(range(8))]


def add_shifts(clean, singles, arms):
    shifts = singles - clean
    return np.stack([clean + shifts[list(arm)].sum(axis=0) for arm in arms])


def classify(logits):
    winners = logits.argmax(axis=-1)
    # Two scans avoid partitioning a copy of the full vocabulary for every arm.
    best = np.expand_dims(winners, -1)
    lead = np.take_along_axis(logits, best, axis=-1)
    np.put_along_axis(logits, best, -np.inf, axis=-1)
    runner = logits.max(axis=-1)
    np.put_along_axis(logits, best, lead, axis=-1)
    return winners.tolist(), (lead[..., 0] - runner).tolist()


def readout(logits, letters):
    scores = logits[..., letters].copy()
    logits[..., letters] = -np.inf
    outside = logits.max(axis=-1)
    logits[..., letters] = scores
    return scores, outside


def text_forecasts(row, model, kind, edits, arms, clean, singles):
    predicted = add_shifts(clean, singles, arms)
    pred, margins = classify(predicted)
    base, base_gap = classify(clean)
    winners, gaps = classify(singles)
    # Centering logits removes any common offset that cannot affect a choice.
    sizes = np.var(singles - clean, axis=-1, dtype=np.float64).tolist()
    strengths = np.std(predicted - clean, axis=-1).tolist()
    for arm, winner, gap, strength in zip(arms, pred, margins, strengths):
        changed = [i for i in arm if winners[i] != base]
        copy = winners[max(changed, key=gaps.__getitem__)] if changed else base
        layers = [edits[i][1] for i in arm]
        yield dict(id=row['id'], doc=row['doc'], split=row['split'], model=model, kind=kind,
                   arm=list(arm), size=len(arm), first=layers[0], span=layers[-1]-layers[0],
                   closest=min(b-a for a, b in zip(layers, layers[1:])), clean=base,
                   clean_gap=base_gap, copy=copy, single_winners=[winners[i] for i in arm],
                   pred=winner, gap=gap, strength=strength,
                   energy=sqrt(sum(sizes[i] for i in arm)),
                   interaction=sqrt(sum(sizes[i]*sizes[j] for i, j in combinations(arm, 2))))
