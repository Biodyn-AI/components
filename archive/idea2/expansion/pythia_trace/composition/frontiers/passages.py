"""Reproduce the 128 English passages and audit them against earlier panels."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import random
import re
from urllib.request import urlopen
from zipfile import ZipFile


HERE = Path(__file__).resolve().parent
PANEL = HERE / 'passages.json'
CACHE = HERE.parents[4] / '.cache'
BOOKS = {
    'fiction': [16, 33, 60, 78, 82, 103, 135, 145, 155, 160, 521, 768, 829, 1741, 2148, 2600],
    'nonfiction': [23, 61, 132, 147, 205, 815, 1228, 1232, 1497, 2680, 3207, 3300, 4363, 7142, 7370, 34901],
}


def body(raw):
    text = raw.decode('utf-8-sig')
    match = re.search(r'(?ms)^\*\*\* START [^\n]+\n(.*?)^\*\*\* END ', text)
    if not match:
        raise ValueError('Missing Gutenberg body delimiters')
    return ' '.join(match[1].split())


def sample(doc, text):
    # Avoid title pages and appendices. Each quarter of the central 80% of
    # the book (20% of the full length) supplies one contiguous slice.
    rng = random.Random('frontiers-v1/' + doc)
    selected = []
    for tenth in (1, 3, 5, 7):
        left = tenth * len(text) // 10
        right = (tenth + 2) * len(text) // 10
        for _ in range(500):
            start = text.index(' ', rng.randrange(left, right - 270)) + 1
            if start + 245 > right:
                continue
            end = text.rfind(' ', start + 190, start + 246)
            if end < 0:
                continue
            prompt = text[start:end]
            if (prompt[0].isalpha() and prompt[-1].isalpha()
                    and not re.search(r'[\d_\[\]*]', prompt)
                    and sum(c.islower() for c in prompt) > len(prompt) * 0.65):
                selected.append((start, prompt))
                break
        else:
            raise ValueError(f'No eligible passage for {doc} at tenth {tenth}')
    return selected


def historical():
    """Read the actual source bytes from five earlier cached studies."""
    trace = HERE.parents[1]
    studies = [
        (trace.parent / 'language_sources.json', 'idea2-language', 'gutenberg.zip'),
        (trace.parent / 'language_gain_sources.json', 'idea2-language', 'gutenberg.zip'),
        (trace / 'corpus_manifest.json', 'pythia-trace-corpus', 'inaugural.zip'),
        (trace / 'clean_response/corpus_sources.json', 'pythia-clean-corpus', None),
        (HERE.parent / 'panel_sources.json', 'pythia-composition-corpus', None),
    ]
    for manifest, directory, archive in studies:
        root = CACHE / directory
        for record in json.loads(manifest.read_bytes())['documents']:
            name = record.get('name') or record['doc']
            if 'member' in record:
                with ZipFile(root / archive) as source:
                    raw = source.read(record['member'])
            elif directory == 'pythia-trace-corpus':
                raw = (root / (record['sha256'] + '.source')).read_bytes()
            else:
                suffix = '.py' if directory == 'idea2-language' else '.txt'
                raw = (root / record.get('file', name + suffix)).read_bytes()
            if sha256(raw).hexdigest() != record['sha256']:
                raise ValueError(f'Changed prior document {name}')
            encoding = 'latin-1' if archive == 'gutenberg.zip' else 'utf-8-sig'
            yield name, raw.decode(record.get('encoding', encoding))


def shingles(text):
    words = re.findall(r'[^\W\d_]+', text.casefold())
    for i in range(len(words) - 11):
        yield tuple(words[i:i + 12])


def check_overlap(rows, previous):
    seen = set()
    for row in rows:
        words = set(shingles(row['prompt']))
        if words & seen:
            raise ValueError(f"Repeated 12-word sequence in {row['id']}")
        seen.update(words)
    names = {r['doc'] for r in rows}
    for doc, text in previous:
        if doc in names or not seen.isdisjoint(shingles(text)):
            raise ValueError(f'Overlap with prior study document {doc}')


def build():
    rows = []
    for genre, books in BOOKS.items():
        order = sorted(books, key=lambda n: sha256(f'frontiers-split-v1/{n}'.encode()).digest())
        for i, number in enumerate(order):
            doc = f'pg{number}'
            path = CACHE / 'frontiers-texts' / (doc + '.txt')
            if not path.exists():
                folder = '/'.join(str(number)[:-1])
                mirror = ('https://www.mirrorservice.org/sites/ftp.ibiblio.org/pub/docs/books/gutenberg'
                          if genre == 'nonfiction' or number in (103, 155, 160)
                          else 'https://mirrors.xmission.com/gutenberg')
                url = f'{mirror}/{folder}/{number}/{number}-0.txt'
                path.parent.mkdir(parents=True, exist_ok=True)
                with urlopen(url, timeout=60) as response:
                    path.write_bytes(response.read())
            raw = path.read_bytes()
            digest = sha256(raw).hexdigest()
            for start, prompt in sample(doc, body(raw)):
                rows.append(dict(id=f'{doc}/{start}', doc=doc, genre=genre,
                                 split='dev' if i < 8 else 'test', prompt=prompt,
                                 start=start, sha256=digest))
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prior', action='store_true', help='also audit earlier caches')
    args = parser.parse_args()
    records = build()
    check_overlap(records, historical() if args.prior or not PANEL.exists() else [])
    if PANEL.exists():
        if records != json.loads(PANEL.read_bytes()):
            raise ValueError('Regeneration differs from saved sources or passages')
    else:
        PANEL.write_text(json.dumps(records, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(len(records), sha256(PANEL.read_bytes()).hexdigest())
