"""Regression checks independent of model weights or network access."""
import csv
import hashlib
import math
import json
from pathlib import Path
import tempfile
import unittest

from reproduce import ARCHIVE, MODELS, ROOT, STUDY, check_archive, check_forest, compare, summary


class ResearchRecords(unittest.TestCase):
    def test_detects_altered_measurements(self):
        with tempfile.TemporaryDirectory() as location:
            root = Path(location)
            digest = hashlib.sha256(b'original').hexdigest()
            (root/'SHA256SUMS').write_text(f'{digest}  rows.json\n')
            (root/'rows.json').write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError, 'rows.json'):
                check_archive(root)

    def test_frozen_records(self):
        self.assertEqual(check_archive(ARCHIVE), (161, 105))

    def test_wikipedia_headlines_from_raw_records(self):
        # Independent arithmetic check with the standard library only.
        folder = ARCHIVE/STUDY/'larger/external'
        with (ROOT/'results/wikipedia.csv').open(encoding='utf-8') as stream:
            reference = {row['model']: row for row in csv.DictReader(stream)}
        self.assertEqual(set(reference), set(MODELS.values()))
        for tag, model in MODELS.items():
            forecasts = json.loads((folder/f'{tag}_predictions.json').read_bytes())
            outcomes = json.loads((folder/f'{tag}_observations.json').read_bytes())['rows']
            rows = list(zip(forecasts, outcomes, strict=True))
            self.assertEqual(len(rows), 9472)
            self.assertEqual(len({p['doc'] for p in forecasts}), 64)
            self.assertTrue(all(p['pred'] == o['replay'] for p, o in rows))
            switches = [(p, o) for p, o in rows if p['clean'] != o['actual']]
            hits = sum(p['pred'] == o['actual'] for p, o in switches)
            self.assertEqual(len(switches), int(reference[model]['actual_switches']))
            self.assertEqual(hits, int(reference[model]['exact_switch_hits']))
            for predictor, column in [('control', 'control_factor'), ('augmented', 'balance_factor')]:
                loss = math.fsum(abs(math.log(p['scale'][predictor]/o['residual'])) for p, o in rows)
                self.assertAlmostEqual(math.exp(loss/len(rows)), float(reference[model][column]))

    def test_forest_reference_and_published_ratios(self):
        mac = json.loads((ARCHIVE/STUDY/'larger/tree_check.json').read_bytes())
        linux = json.loads((ROOT/'results/reference/forest-linux-x86_64.json').read_bytes())
        for tag in MODELS:
            for records in (mac, linux):
                row = records[tag]
                self.assertAlmostEqual(row['control']/row['balance'], row['ratio']['point'])
                self.assertEqual(row['ratio']['valid'], 2000)
                self.assertGreater(row['ratio']['ci95'][0], 1)
        check_forest(mac, linux, linux_x86=True)
        check_forest(mac, mac, linux_x86=False)
        linux['gpt2']['ratio']['point'] += 0.00001
        with self.assertRaises(ValueError):
            check_forest(mac, linux, linux_x86=True)

    def test_numeric_comparison(self):
        report = {'ratio': [1.01, 1.12], 'agreed': True}
        compare(report, {'ratio': [1.01 + 1e-12, 1.12], 'agreed': True})
        for altered in ({'ratio': [1.01, 1.1], 'agreed': True},
                        {'ratio': [1.01], 'agreed': True},
                        {'ratio': [1.01, 1.12]}, {'ratio': [1.01, 1.12], 'agreed': 1}):
            with self.assertRaises(ValueError):
                compare(report, altered)

    def test_summary_and_denominators(self):
        report = json.loads((ARCHIVE/STUDY/'larger/external_report.json').read_bytes())
        rows = list(summary(report))
        self.assertEqual(len(rows), 4)
        self.assertEqual(sum(r['joint_sets'] for r in rows), 37888)
        pythia = next(r for r in rows if r['model'] == 'Pythia-410M')
        self.assertEqual(pythia['exact_switch_hits'], 929)
        self.assertEqual(pythia['actual_switches'], 1321)
        self.assertAlmostEqual(pythia['blocks_half_over_full'], 0.55976115)
        self.assertAlmostEqual(pythia['control_factor']/pythia['balance_factor'],
                               pythia['factor_ratio'])
        self.assertEqual((pythia['checks'], pythia['candidates']), (2304, 9216))
