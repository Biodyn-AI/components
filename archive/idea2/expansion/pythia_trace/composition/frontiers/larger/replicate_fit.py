"""Cross-family predictions trained solely on the two original development archives."""
from collections import defaultdict
from functools import lru_cache
from hashlib import sha256
from itertools import combinations
from math import fsum, log, sqrt

import numpy as np

from review_controls import DEPTHS, design
from summarize import HERE, read


def alternatives(rows):
    """Recover squared single sizes from the 28 pair energy sums for each draw."""
    groups = defaultdict(list)
    for i, r in enumerate(rows):
        groups[r['model'], r['id'], r['kind']].append(i)
    features = np.empty((len(rows), 2))
    for ix in groups.values():
        pairs = {tuple(rows[i]['arm']): rows[i]['energy']**2 for i in ix if rows[i]['size'] == 2}
        if set(pairs) != set(combinations(range(8), 2)):
            raise ValueError('Need every pair of the eight edits')
        # Each site occurs in 7 pairs. Its incident sum counts that site 6 extra times.
        total = fsum(pairs.values()) / 7
        energy = [(fsum(v for arm, v in pairs.items() if j in arm)-total)/6 for j in range(8)]
        if min(energy) <= 0:
            raise ValueError('Cannot take logs of zero or negative reconstructed sizes')
        for i in ix:
            r = rows[i]
            squares = sorted(energy[j] for j in r['arm'])
            e2 = fsum(squares)
            u2 = fsum(x*y for x, y in combinations(squares, 2))
            if abs(e2/r['energy']**2-1) > 1e-6 or abs(u2/r['interaction']**2-1) > 1e-6:
                raise ValueError('Pair energies do not reproduce the archived scales')
            features[i] = (.5*log(fsum(squares[:-1])/e2), log(fsum(map(sqrt, squares))/sqrt(e2)))
    return features


def matrices(rows, depth):
    extra = alternatives(rows)
    groups = defaultdict(list)
    for i, r in enumerate(rows):
        groups[r['kind'], r['size']].append(i)
    for key, ix in groups.items():
        augmented = design([rows[i] for i in ix], depth)
        control = augmented[:, :-1]
        yield key, ix, dict(control=control, augmented=augmented,
                            tail=np.column_stack([control, extra[ix, 0]]),
                            sum=np.column_stack([control, extra[ix, 1]]))


@lru_cache(maxsize=1)
def coefficients():
    archive = HERE.parent/'results'
    hashes = read(archive/'commitment.json')
    pooled = defaultdict(list)
    for family, (depth, _) in DEPTHS.items():
        source = archive/f'{family}_dev_train.json'
        if sha256(source.read_bytes()).hexdigest() != hashes['results/'+source.name]:
            raise ValueError('Development archive changed')
        dev = [r for group in read(source)['records'].values() for r in group]
        if any(r['split'] != 'dev' or r['model'] != family for r in dev):
            raise ValueError('Unexpected development record')
        for key, ix, designs in matrices(dev, depth):
            y = np.log([dev[i]['residual'] for i in ix])
            for name, x in designs.items():
                pooled[key, name].append(np.column_stack([x, y]))
    fits = {}
    for key, blocks in pooled.items():
        values = np.vstack(blocks)
        fits[key] = np.linalg.lstsq(values[:, :-1], values[:, -1], rcond=None)[0]
    return fits


def predict(rows, depth):
    if any('residual' in r or 'actual' in r for r in rows):
        raise ValueError('Only unscored forecasts are permitted')
    fits = coefficients()
    output = {name: np.empty(len(rows)) for name in ('control', 'augmented', 'tail', 'sum')}
    for key, ix, designs in matrices(rows, depth):
        for name, x in designs.items():
            output[name][ix] = np.exp(x @ fits[key, name])
    return output
