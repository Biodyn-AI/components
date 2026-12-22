"""Small tables with explicit ranking, tie and resampling outcomes."""
import json
import unittest

from analysis_large import analyze


def row(i, wrong, risk, *, switch=True, kind='head'):
    pred = int(switch)
    actual = 1 - pred if wrong else pred
    return dict(model='smol', kind=kind, size=2, clean=0, pred=pred,
                copy=0, single_winners=[0, 0], actual=actual, actual_gap=.5,
                doc=str(i//2), genre=('fiction' if i < 2 else 'nonfiction'),
                scores=dict(full=risk, margin=-risk, interaction=risk,
                            calibrated_margin=1-risk),
                residual=.5, scale=dict(constant=.25, energy=.5, interaction=1.))


class LargerAnalysis(unittest.TestCase):
    def test_reverse_ranking_and_calibration(self):
        rows = [row(0,False,.1), row(1,True,.9), row(2,False,.1), row(3,True,.9)]
        report = analyze(rows)
        json.dumps(report, allow_nan=False)
        metrics = report['risk']['predicted_switches']['methods']
        self.assertEqual(metrics['full']['auroc'], 1)
        self.assertEqual(metrics['margin']['kept_errors'], 2)
        self.assertEqual(metrics['stratum']['matched_errors'], 1)
        self.assertEqual(metrics['stratum']['kept_errors'], 1)
        self.assertAlmostEqual(metrics['full']['brier'], .01)
        self.assertAlmostEqual(metrics['full']['ece'], .1)
        self.assertEqual(metrics['full']['at_10']['coverage'], .5)
        self.assertEqual(metrics['full']['at_10']['errors'], 0)
        for key in ('pooled','matched'):
            self.assertEqual(report['paired'][key]['ci95'], [1.,1.])
        c = report['counts']['head_2']
        self.assertEqual((c['changes'], c['recovered'], c['copy_recovered']), (2,2,0))
        self.assertEqual((c['joint_only'],c['joint_recovered'],c['false_calls']), (2,2,2))
        self.assertEqual(report['scale']['all']['constant']['factor'], 2.)

    def test_strata_account_for_all_advantage(self):
        rows = [row(0,False,.1), row(1,False,.1),
                row(2,True,.9,kind='layer'), row(3,True,.9,kind='layer')]
        report = analyze(rows)
        self.assertEqual(report['paired']['pooled']['point'], 1.)
        self.assertEqual(report['paired']['matched']['point'], 0.)
        scores = report['risk']['overall']['methods']
        self.assertEqual(scores['full']['matched_errors'], 1.)
        self.assertEqual(scores['stratum']['kept_errors'], 0.)

    def test_zero_effect_and_no_switch_forecasts(self):
        rows = [dict(row(0,True,.5,switch=False),residual=0.)]
        report = analyze(rows)
        json.dumps(report, allow_nan=False)
        self.assertEqual(report['scale_excluded'],1)
        self.assertEqual(report['risk']['predicted_switches']['n'],0)
        self.assertIsNone(report['risk']['overall']['methods']['full']['auroc'])
        self.assertIsNone(report['paired']['pooled']['ci95'])
        self.assertEqual(report['counts']['all']['changes'], 1)
        self.assertEqual(report['counts']['all']['recovered'], 0)

    def test_stratified_resampling_preserves_zero_alarm_documents(self):
        # One of two fiction documents has a switch. Nonfiction has none.
        rows = [row(0, False,.1),dict(row(1,False,.1,switch=False), doc='other'),
                row(2,False,.5,switch=False)]
        paired = analyze(rows)['paired']
        self.assertLess(paired['valid_draws'], paired['draws'])
        self.assertEqual(paired['matched']['ci95'],[0.,0.])
