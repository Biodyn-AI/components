"""Write the editable Wikipedia tables from the saved numerical reports."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
STUDY = HERE.parents[1] / 'expansion/pythia_trace/composition/frontiers/larger'
OUT = HERE.parent / 'source'
OUT.mkdir(exist_ok=True)
MODELS = {'gpt2':'GPT-2 small', 'pythia':'Pythia-410M', 'smol':'SmolLM2-360M', 'qwen':'Qwen3-0.6B'}


def band(stat, points=False):
    a, b = stat['ci95']
    x = stat['point']
    if points:
        return f'{100*x:+.1f} [{100*a:+.1f}, {100*b:+.1f}]'
    return f'{x:.3f} [{a:.3f}, {b:.3f}]'


def table(key, caption, layout, heading, entries):
    start = r"""\begin{table}[htbp]
\caption{""" + caption + r"""}
\label{tab:""" + key + r"""}
\centering\small\setlength{\tabcolsep}{4.2pt}
\begin{tabular}{@{}""" + layout + r"""@{}}
\toprule
""" + heading + '\n' + r'\midrule' + '\n'
    rows = [' & '.join(row) + r'\\' for row in entries]
    assert len(rows) == 4 and all(row.count('&') == len(layout)-1 for row in rows)
    (OUT/('table_'+key+'.tex')).write_text(start + '\n'.join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}
""")


def build():
    wiki = json.loads((STUDY/'external_report.json').read_text())
    extra = json.loads((STUDY/'decision_checks.json').read_text())
    sensitivity = json.loads((STUDY/'training_sensitivity.json').read_text())['checkpoints']
    forest = json.loads((STUDY/'tree_check.json').read_text())
    magnitude, budget, switches, step, refit = [], [], [], [], []
    for tag, name in MODELS.items():
        report = wiki[tag]
        m = report['magnitude']['all']
        assert m['n'] == 9472 and m['excluded'] == 0
        magnitude.append([name, *[f"{m['factors'][k]:.3f}" for k in
            ('control','augmented','tail','sum','frozen')], band(m['ratio_to_augmented']['control'])])
        b = report['budget']['all']
        assert (b['n'], b['verified']) == (9216, 2304)
        counts = [b[k]['errors_found'] for k in ('control','augmented')]
        assert all(int(x)==x for x in counts)
        budget.append([name, *[f"{100*b[k][metric]:.1f}" for metric in ('rms_share','tv_share')
                          for k in ('control','augmented')], *[str(int(x)) for x in counts],
                       str(b['errors'])])
        s = report['switches']
        d = extra[tag]['switches']
        assert s['recovered'] == d['recovered'] and s['true_switches'] == d['true_switches']
        switches.append([name, f"{s['recovered']}/{s['true_switches']}", str(d['copy_recovered']),
                         f"{d['joint_recovered']}/{d['joint_only']}", str(s['predicted_switches']),
                         '$'+band(s['product_minus_square'], True)+'$'])
        c = report['correction']
        step.append([name, *[f"{c[k][mode+'_vs_none']['rms_ratio']['point']:.2f}"
                              for k in ('head','neuron','group','layer') for mode in ('full','half')],
                     ' / '.join(str(c['layer']['correct'][mode]) for mode in ('none','full','half'))])
        t = sensitivity[tag]
        refit.append([name, band(t['control_over_augmented']),
                      band(t['equal_size_control_over_augmented']), band(forest[tag]['ratio'])])

    table('scale', r"""\textbf{Predicting score error on Wikipedia.} Each row covers 9,472 combinations from 64 articles. The first five numbers are error factors. Lower is better. The control (C) gains one feature at a time, balance ($b$), strength outside the largest edit (rest) or normalized sum (sum). The simple rule uses $0.948\,U$. The final column compares the control with the regression adding $b$, with a paired 95\% interval.""",
          'lrrrrrc', r'Model & C & C+$b$ & C+rest & C+sum & Simple & Ratio [95\% interval]\\', magnitude)

    table('budget', r"""\textbf{What a quarter of the checks found.} Among 9,216 candidates per checkpoint we checked 2,304. The first two pairs of columns give percentages of total score error and total variation (TV) captured. The last three columns count wrong winners found and all wrong winners available. C uses the control prediction and B adds balance. Higher capture is better.""",
          'lrrrrrrr', r"""& \multicolumn{2}{c}{Score error (\%)} & \multicolumn{2}{c}{TV (\%)} & \multicolumn{3}{c}{Wrong winners}\\
\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(l){6-8}
Model & C & B & C & B & C & B & Available\\""", budget)

    table('switch', r"""\textbf{Exact replacement tokens on Wikipedia.} Addition and copying are scored on the same actual switches. The subset counts hits among actual switches for which every individual edit left the winner unchanged. Calls are switches predicted by addition. The last column gives the change in precision in percentage points when ranking calls by $U$ compared with $E^2$ after dividing both by the adjusted gap and retaining half within each kind and count.""",
          'lrrrrc', r'Model & Hits / switches & Copy hits & Subset & Calls & Change [95\% interval]\\', switches)

    table('eight', r"""\textbf{Corrections for eight edits on Wikipedia.} Each cell uses 64 articles. F and H give pooled RMS error after the full and half steps divided by the uncorrected error. Smaller is better. The last column gives correct block-removal winners out of 64 in the order uncorrected, full, half.""",
          'lrrrrrrrrc', r"""&\multicolumn{2}{c}{Heads}&\multicolumn{2}{c}{Channel}&\multicolumn{2}{c}{Group}&\multicolumn{2}{c}{Blocks}& Block hits\\
\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}
Model & F & H & F & H & F & H & F & H & None / F / H\\""", step)

    table('refit', r"""\textbf{Sensitivity to fitting and weighting on Wikipedia.} Each entry is the control error factor divided by the factor with balance, with a paired 95\% interval. The first two columns of results resample training books and test articles. The second weights each edit count equally. The forest column uses the original frequencies and resamples test articles with the fitted forests fixed.""",
          'lccc', r'Model & Refit & Refit, equal counts & Random forest\\', refit)


if __name__ == '__main__':
    build()
