"""Offline invariants for the held-out English documents."""

from collections import Counter
import json
import unittest

import passages


class TestPassages(unittest.TestCase):
    def test_panel(self):
        rows = json.loads(passages.PANEL.read_bytes())
        self.assertEqual(len(rows), 128)
        self.assertEqual(len({r['id'] for r in rows}), 128)
        self.assertEqual(len({r['doc'] for r in rows}), 32)
        groups = Counter((r['split'], r['genre'], r['doc']) for r in rows)
        self.assertEqual(set(groups.values()), {4})
        self.assertEqual(Counter((s, g) for s, g, _ in groups),
                         {(s, g): 8 for s in ('dev', 'test')
                          for g in ('fiction', 'nonfiction')})
        previous_end = {}
        for row in rows:
            text = row['prompt']
            self.assertTrue(190 <= len(text) <= 245)
            self.assertEqual(text, ' '.join(text.split()))
            self.assertTrue(text[-1].isalpha())
            self.assertGreaterEqual(row['start'], previous_end.get(row['doc'], 0))
            previous_end[row['doc']] = row['start'] + len(text)
            self.assertRegex(row['sha256'], r'^[0-9a-f]{64}$')
        passages.check_overlap(rows, [])

    def test_normalization_and_sampling(self):
        prose = ('An ordinary sentence can form the beginning of a passage. ' * 200).strip()
        raw = ('metadata\n*** START OF THE PROJECT GUTENBERG EBOOK 123 ***\r\n'
               + prose.replace(' ', ' \n') + '\n*** END OF THE PROJECT GUTENBERG EBOOK 123 ***\n')
        text = passages.body(raw.encode())
        self.assertEqual(text, prose)
        selected = passages.sample('pg123', text)
        self.assertEqual(selected, passages.sample('pg123', text))
        self.assertEqual(len(selected), 4)
        for start, prompt in selected:
            self.assertEqual(text[start:start + len(prompt)], prompt)
            self.assertEqual(text[start - 1], ' ')
            self.assertEqual(text[start + len(prompt)], ' ')
        with self.assertRaises(ValueError):
            passages.body(b'missing reference markers')

    def test_rejects_reuse(self):
        text = 'There are more than twelve words in this example text about a river.'
        row = dict(id='sample', doc='example', prompt=text)
        with self.assertRaises(ValueError):
            passages.check_overlap([row, row], [])
        with self.assertRaises(ValueError):
            passages.check_overlap([row], [('old', text.replace('words', 'words,').upper())])
