"""Reproduce the 32 larger-model test prompts without running a model."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import random
import re
import sys
from urllib.request import urlopen


HERE = Path(__file__).resolve().parent
PANEL = HERE / 'passages.json'
# Use the same Gutenberg parser and 12-word overlap test as the smaller panel.
sys.path.append(str(HERE.parent))
import passages as prior

CACHE = prior.CACHE / 'frontiers-larger-text'
BOOKS = {
    'fiction': [12, 46, 74, 140, 159, 164, 203, 244, 421, 863, 996, 1342, 1818, 2641, 2685, 4300],
    'nonfiction': [59, 148, 281, 621, 731, 1067, 1656, 2298, 2300, 2376, 2397, 3600, 5827, 5891, 10615, 14328],
}
MIRRORS = {
    'fiction': 'https://mirrors.xmission.com/gutenberg',
    'nonfiction': 'https://www.mirrorservice.org/sites/ftp.ibiblio.org/pub/docs/books/gutenberg',
}


def verify(doc, raw, expected):
    if sha256(raw).hexdigest() != expected:
        raise ValueError(f'Changed source for {doc}')


def sample(doc, text):
    rng = random.Random('larger-v1/' + doc)
    left, right = len(text) // 10, 9 * len(text) // 10
    for _ in range(500):
        start = text.index(' ', rng.randrange(left, right - 200)) + 1
        end = text.rfind(' ', start + 140, min(start + 181, right + 1))
        if end == -1:
            continue
        prompt = text[start:end]
        if (prompt[0].isalpha() and prompt[-1].isalpha()
                and not re.search(r'[\d_\[\]*]', prompt)
                and sum(c.islower() for c in prompt) > len(prompt) * 0.65):
            return start, prompt
    raise ValueError(f'No eligible passage for {doc}')


def historical():
    """Compare to the full earlier source texts and extra tokenized project prompts."""
    yield from prior.historical()
    books = {r['doc']: r['sha256'] for r in json.loads(prior.PANEL.read_bytes())}
    for doc, digest in books.items():
        raw = (prior.CACHE / 'frontiers-texts' / (doc + '.txt')).read_bytes()
        verify(doc, raw, digest)
        yield doc, raw.decode('utf-8-sig')

    from behavior import records
    from tokenizers import Tokenizer
    for row in records():
        yield row['id'], row['prompt']

    gpt = Tokenizer.from_file(str(next(Path.home().glob(
        '.cache/huggingface/hub/models--gpt2/snapshots/*/tokenizer.json'))))
    for name in ('fresh', 'historical'):
        path = prior.CACHE / 'input-source' / (name + '.jsonl')
        with path.open() as stream:
            for row in map(json.loads, stream):
                yield row['document_id'], gpt.decode(row['tokens'] + [row['target']])

    pythia = Tokenizer.from_file(str(next((prior.CACHE / 'pythia/idea3').glob('*/tokenizer.json'))))
    for folder, names in [('extension', ['corpus', 'holdout']), ('benchmark', ['test']),
                          ('compact', ['test', 'long', 'aux'])]:
        for name in names:
            path = prior.CACHE.parent / 'idea3' / folder / 'results' / (name + '.jsonl')
            with path.open() as stream:
                for row in map(json.loads, stream):
                    yield row['id'], pythia.decode(row['ids'] + [row['target_id']])


def build(expected):
    rows = []
    CACHE.mkdir(parents=True, exist_ok=True)
    for pair in zip(*BOOKS.values(), strict=True):
        for genre, number in zip(BOOKS, pair):
            doc = f'pg{number}'
            path = CACHE / (doc + '.txt')
            folder = '/'.join(str(number)[:-1])
            url = f'{MIRRORS[genre]}/{folder}/{number}/{number}-0.txt'
            if path.exists():
                raw = path.read_bytes()
            else:
                with urlopen(url, timeout=60) as response:
                    raw = response.read()
            if expected:
                verify(doc, raw, expected[doc])
            # Ebook 148 has two byte-order marks. Ebook 621 omits the space
            # after the delimiters. These adjustments leave book text intact.
            source = raw.removeprefix(b'\xef\xbb\xbf')
            if number == 621:
                source = source.replace(b'***START OF', b'*** START OF').replace(b'***END OF', b'*** END OF')
            text = prior.body(source)
            start, prompt = sample(doc, text)
            if not path.exists():
                path.write_bytes(raw)
            rows.append(dict(id=f'{doc}/{start}', doc=doc, genre=genre, split='test',
                             prompt=prompt, start=start, sha256=sha256(raw).hexdigest(), url=url))
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prior', action='store_true', help='also audit earlier local caches')
    args = parser.parse_args()
    saved = json.loads(PANEL.read_bytes()) if PANEL.exists() else []
    rows = build({row['doc']: row['sha256'] for row in saved})
    prior.check_overlap(rows, historical() if args.prior or not saved else [])
    if saved and saved != rows:
        raise ValueError('Reproduction differs from saved test passages')
    if not saved:
        PANEL.write_text(json.dumps(rows, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(len(rows), sha256(PANEL.read_bytes()).hexdigest())
