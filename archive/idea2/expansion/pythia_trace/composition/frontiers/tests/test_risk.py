"""Small examples with analytically known discrimination and tie behavior."""
import json
import unittest

import risk


def example(i):
    return dict(id=str(i), doc=f'd{i % 2}', model='qwen' if i % 2 else 'smol', split='dev',
                kind='head' if i % 2 else 'neuron', size=2, clean=5, pred=6 if i % 2 else 5,
                gap=.3, clean_gap=.5, strength=.1, energy=.1, interaction=.004,
                span=8, first=1, closest=8, actual=5)


class RiskTests(unittest.TestCase):
    def test_blind_prediction_and_dev_only(self):
        rows = [example(i) for i in range(50)]
        blind = [{k: v for k, v in r.items() if k != 'actual'} for r in rows[:2]]
        model = json.loads(json.dumps(risk.fit(rows), allow_nan=False))
        scores = risk.predict(model, blind)
        self.assertEqual(scores, risk.predict(model, rows[:2]))
        self.assertEqual(scores['margin'], [-.3, -.3])
        self.assertAlmostEqual(scores['interaction'][0], .004 / (.3 + 1e-6))
        self.assertAlmostEqual(scores['calibrated_margin'][0], .5)
        self.assertLess(scores['full'][0], .2)
        self.assertGreater(scores['full'][1], .8)
        with self.assertRaises(ValueError):
            risk.fit(rows + [dict(rows[0], split='test')])

    def test_tied_cutoff_and_bootstrap(self):
        rows = [dict(example(i), doc='one', actual=(6 if i in (0, 3) else 5)) for i in range(4)]
        # Failures in rows 0 and 1, equal risk for rows 1 and 2.
        scores = dict(margin=[4, 2, 2, 1], interaction=[4, 2, 2, 1],
                      full=[.5]*4, calibrated_margin=[.5]*4)
        metrics = risk.evaluate(rows, scores)
        json.dumps(metrics, allow_nan=False)
        self.assertEqual(metrics['overall']['errors'], 2)
        margin = metrics['overall']['methods']['margin']
        self.assertEqual(margin['auroc'], .875)
        self.assertEqual(margin['kept_errors'], .5)
        self.assertEqual(margin['kept_accuracy'], .75)
        self.assertEqual(metrics['overall']['methods']['full']['brier'], .25)
        self.assertEqual(metrics['paired']['accuracy_gain']['ci95'], [-.25, -.25])
        self.assertEqual(metrics['paired']['brier_reduction']['point'], 0)
        self.assertEqual(metrics['predicted_switches']['n'], 2)
        self.assertEqual(metrics['by_model']['qwen']['errors'], 1)
        self.assertEqual(metrics['by_kind']['neuron']['n'], 2)
        self.assertEqual(metrics['by_size']['2']['n'], 4)

    def test_zero_effect_one_class_and_no_switches(self):
        rows = [dict(example(0), gap=0, energy=0, strength=0, interaction=0)]
        scores = risk.predict(risk.fit(rows), rows)
        metrics = risk.evaluate(rows, scores)
        json.dumps(metrics, allow_nan=False)
        self.assertIsNone(metrics['overall']['methods']['full']['auroc'])
        self.assertEqual(metrics['predicted_switches']['n'], 0)
        self.assertAlmostEqual(scores['full'][0], .25)
