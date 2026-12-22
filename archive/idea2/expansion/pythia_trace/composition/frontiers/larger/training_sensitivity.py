"""Post hoc paired bootstrap, refitting on books and evaluating on Wikipedia articles."""
from collections import defaultdict
from hashlib import sha256
import json
import sys

import numpy as np

from external_report import OUT, interval, ratio
from review_controls import DEPTHS, design
from summarize import HERE, read


SEED, DRAWS = 1105, 2000
TARGETS = dict(gpt2=12, pythia=24, smol=32, qwen=28)
SIZES = (2, 4, 8)


def resample(labels, draws, rng):
    # Row zero is always the observed sample, one column per whole document.
    counts = np.ones((draws + 1, len(labels)), dtype=int)
    for label in sorted(set(labels)):
        ix = np.flatnonzero(np.asarray(labels) == label)
        counts[1:, ix] = rng.multinomial(len(ix), np.full(len(ix), 1/len(ix)), draws)
    return counts


def refit(x, y, books, counts):
    # QR of each book's [X,y] preserves every squared residual norm. Its small
    # triangular factor avoids reprocessing identical rows for each resample.
    blocks = [np.linalg.qr(np.column_stack([x[books==i], y[books==i]]), mode='r')
              for i in range(counts.shape[1])]
    books = np.repeat(np.arange(len(blocks)), [len(block) for block in blocks])
    z = np.vstack(blocks)
    x, y = z[:, :-1], z[:, -1]
    beta = np.empty((len(counts), x.shape[1]))
    deficient, max_condition = 0, 0.
    for j, weights in enumerate(counts):
        w = np.sqrt(weights[books])
        beta[j], _, rank, singular = np.linalg.lstsq(x*w[:, None], y*w, rcond=None)
        if rank < x.shape[1]:
            # Keep NumPy's minimum-norm solution and flag the draw.
            deficient += 1
        else:
            max_condition = max(max_condition, singular[0]/singular[-1])
    if not np.isfinite(beta).all():
        raise ValueError('Nonfinite refit')
    return beta, dict(rank_deficient=deficient, max_full_rank_condition=float(max_condition))


def training(rng):
    parent = HERE.parent
    hashes = read(parent/'results/commitment.json')
    if sha256((parent/'passages.json').read_bytes()).hexdigest() != hashes['passages.json']:
        raise ValueError('Changed book metadata')
    genres = {r['doc']: r['genre'] for r in read(parent/'passages.json') if r['split']=='dev'}
    books = sorted(genres)
    if len(books) != 16 or sum(g=='fiction' for g in genres.values()) != 8:
        raise ValueError('Expected eight development books per genre')
    draws = resample([genres[d] for d in books], DRAWS, rng)
    pooled = defaultdict(list)
    for family, (depth, _) in DEPTHS.items():
        name = f'results/{family}_dev_train.json'
        if sha256((parent/name).read_bytes()).hexdigest() != hashes[name]:
            raise ValueError('Changed development archive')
        for kind, group in read(parent/name)['records'].items():
            for size in SIZES:
                rows = [r for r in group if r['size']==size]
                if any(r['model'] != family or r['split'] != 'dev' for r in rows):
                    raise ValueError('Unexpected training record')
                ix = [books.index(r['doc']) for r in rows]
                y = np.log([r['residual'] for r in rows])
                pooled[kind, size].append(np.column_stack([design(rows, depth), ix, y]))
    fits, diagnostics = {}, {}
    for key, blocks in pooled.items():
        z = np.vstack(blocks)
        for method, stop in [('control', -3), ('augmented', -2)]:
            fits[key, method], diagnostics[f'{key[0]}_{key[1]}_{method}'] = refit(
                z[:, :stop], z[:, -1], z[:, -2].astype(int), draws)
    return fits, diagnostics


def summarize(loss_difference, totals):
    # Exponentiate after averaging log losses, including for equal size weights.
    pooled = ratio(loss_difference.sum(axis=1), totals.sum(axis=1))
    equal = ratio(loss_difference, totals).mean(axis=1)
    return dict(control_over_augmented=interval(np.exp(pooled)),
                equal_size_control_over_augmented=interval(np.exp(equal)))


def evaluate(tag, docs, draws, fits):
    rows = read(OUT/f'{tag}_predictions.json')
    observed = read(OUT/f'{tag}_observations.json')['rows']
    groups = defaultdict(list)
    for i, (r, o) in enumerate(zip(rows, observed, strict=True)):
        if r['model'] != tag or r['pred'] != o['replay'] or r['split'] != 'test':
            raise ValueError('Unexpected evaluation record')
        groups[r['kind'], r['size']].append(i)
    delta = np.zeros((len(draws), len(SIZES)))
    totals = np.zeros_like(delta)
    max_error = 0.
    for key, ix in groups.items():
        col = SIZES.index(key[1])
        sample = [rows[i] for i in ix]
        x = design(sample, TARGETS[tag])
        doc = np.array([docs.index(r['doc']) for r in sample])
        y = np.array([observed[i]['residual'] for i in ix])
        use = y > 0
        counts = draws[:, doc[use]]
        totals[:, col] += counts.sum(axis=1)
        for method, sign in [('control', 1), ('augmented', -1)]:
            beta = fits[key, method]
            pred = beta @ x[:, :beta.shape[1]].T
            archived = np.log([r['scale'][method] for r in sample])
            np.testing.assert_allclose(pred[0], archived, rtol=0, atol=1e-8)
            max_error = max(max_error, np.abs(pred[0]-archived).max())
            losses = np.abs(pred[:, use] - np.log(y[use]))
            delta[:, col] += sign*np.einsum('ij,ij->i', counts, losses)
    return dict(**summarize(delta, totals), max_abs_log_replay_error=float(max_error),
                n=len(rows), excluded=int(len(rows)-totals[0].sum()))


if __name__ == '__main__':
    for name, digest in read(OUT/'commitment.json').items():
        if sha256((HERE.parent/name).read_bytes()).hexdigest() != digest:
            raise ValueError(f'Changed commitment input {name}')
    rng = np.random.default_rng(SEED)
    fits, stats = training(rng)
    docs = sorted(r['doc'] for r in read(OUT/'articles.json'))
    article_counts = resample(['wiki']*len(docs), DRAWS, rng)
    results = {tag: evaluate(tag, docs, article_counts, fits) for tag in sys.argv[1:] or TARGETS}
    print(json.dumps(dict(seed=SEED, draws=DRAWS, fits=stats, checkpoints=results),
                     indent=2, allow_nan=False))
