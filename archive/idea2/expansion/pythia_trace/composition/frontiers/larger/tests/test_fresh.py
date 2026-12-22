"""Offline checks for the larger-model test sample."""

from hashlib import sha256
import json
import unittest

import fresh


class TestFresh(unittest.TestCase):
    def test_test_only_and_alternating(self):
        rows = json.loads(fresh.PANEL.read_bytes())
        self.assertEqual([r['genre'] for r in rows], ['fiction', 'nonfiction'] * 16)
        self.assertEqual({r['split'] for r in rows}, {'test'})
        self.assertEqual(len({r['doc'] for r in rows}), 32)
        self.assertEqual(len({r['id'] for r in rows}), 32)
        earlier = json.loads(fresh.prior.PANEL.read_bytes())
        self.assertFalse({r['doc'] for r in rows} & {r['doc'] for r in earlier})
        fresh.prior.check_overlap(rows, ((r['doc'], r['prompt']) for r in earlier))
        for row in rows:
            text = row['prompt']
            self.assertTrue(140 <= len(text) <= 180)
            self.assertTrue(text[-1].isalpha())
            self.assertEqual(' '.join(text.split()), text)
            self.assertEqual(row['id'], f"{row['doc']}/{row['start']}")
            self.assertRegex(row['sha256'], r'^[0-9a-f]{64}$')

    def test_replay_and_word_boundaries(self):
        body = 'Fresh English language passages are taken from the middle of a book. ' * 60
        start, prompt = fresh.sample('pg999', body)
        self.assertEqual((start, prompt), fresh.sample('pg999', body))
        self.assertEqual(body[start:start + len(prompt)], prompt)
        self.assertEqual(body[start - 1], ' ')
        self.assertEqual(body[start + len(prompt)], ' ')
        self.assertGreaterEqual(start, len(body) // 10)
        self.assertLessEqual(start + len(prompt), 9 * len(body) // 10)
        with self.assertRaises(ValueError):
            fresh.sample('pg999', 'a 1 b 2 ' * 500)

    def test_verifies_cached_bytes(self):
        raw = b'fiction'
        fresh.verify('pg123', raw, sha256(raw).hexdigest())
        with self.assertRaises(ValueError):
            fresh.verify('pg123', b'other', sha256(raw).hexdigest())
