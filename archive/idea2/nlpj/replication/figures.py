"""Rebuild both manuscript figures from archived paired document estimates."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, NullLocator, StrMethodFormatter

HERE = Path(__file__).resolve().parent
STUDY = HERE.parents[1] / 'expansion/pythia_trace/composition/frontiers/larger'
OUT = HERE.parent / 'source'
OUT.mkdir(exist_ok=True)
plt.rcParams.update({'pdf.fonttype': 42, 'font.size': 9, 'text.color': '#172b36',
                     'xtick.color': '#3d545d', 'font.family': 'DejaVu Sans'})
COLORS = ('#006b70', '#bf591a', '#515792')
MODELS = [('smol_large', 'SmolLM2-1.7B'), ('qwen_large', 'Qwen3-4B'),
          ('gpt2', 'GPT-2 small'), ('pythia', 'Pythia-410M'),
          ('smol', 'SmolLM2-360M'), ('qwen', 'Qwen3-0.6B')]


def estimates():
    books = json.loads((STUDY/'review_controls.json').read_text())
    pairs = json.loads((STUDY/'review_pairs.json').read_text())
    wiki = json.loads((STUDY/'external_report.json').read_text())
    balance, step = [], []
    for tag, _ in MODELS:
        if tag.endswith('_large'):
            scores = books[tag.split('_')[0]]['scores']
            balance.append([scores['all_'+n]['control_over_augmented'] for n in '248'])
            half = [pairs[tag]['8'][kind]['half'] for kind in ('layer', 'head')]
            step.append([dict(point=x['vs_full'], ci95=x['vs_full_ci95']) for x in half])
        else:
            scores = wiki[tag]
            balance.append([scores['magnitude'][n]['ratio_to_augmented']['control'] for n in '248'])
            step.append([scores['correction'][kind]['half_vs_full']['rms_ratio']
                         for kind in ('layer', 'head')])
    return balance, step


def plot(rows, labels, ticks, limits, xlabel, number):
    fig, ax = plt.subplots(figsize=(6.3, 3.78 if number == 1 else 3.48))
    fig.subplots_adjust(left=.26, right=.965, top=.86, bottom=.16)
    if number == 2:
        ax.set_xscale('log', base=2)
    ax.set_xlim(limits)
    ax.set_ylim(-.45, 6.26)
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.xaxis.set_major_formatter(StrMethodFormatter('{x:g}'))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_yticks([])
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=4)
    ax.grid(axis='x', color='#d7e1e4', linewidth=.6)
    ax.axvline(1, color='#334e56', lw=1, ls='--')
    ax.axhline(3.83, color='#c8d6d9', lw=.7, xmin=-.34, clip_on=False)
    for y, name in [(6.12, 'BOOKS'), (3.48, 'WIKIPEDIA')]:
        ax.text(-.337, y, name, transform=ax.get_yaxis_transform(), va='center',
                color='#425f69', fontsize=8, fontweight='bold')
    levels = (5.59, 4.59, 3, 2, 1, 0)
    for i, ((_, name), y, row) in enumerate(zip(MODELS, levels, rows)):
        ax.text(-.025, y, name, ha='right', va='center', transform=ax.get_yaxis_transform())
        for j, (label, interval) in enumerate(zip(labels, row)):
            x = interval['point']
            lo, hi = interval['ci95']
            assert limits[0] < lo <= x <= hi < limits[1], (name, label, interval)
            level = y + .235*((len(labels)-1)/2-j)
            ax.errorbar(x, level, xerr=[[x-lo], [hi-x]], color=COLORS[j],
                        fmt='os^'[j], markersize=4.4, lw=1.2, capsize=2, capthick=1,
                        label=label if i == 0 else None)
    ax.legend(loc='lower center', bbox_to_anchor=(.5, 1.01), ncol=len(labels),
              frameon=False, handletextpad=.45, borderaxespad=0, columnspacing=1.4)
    ax.set_xlabel(xlabel, labelpad=5)
    fig.savefig(OUT/f'Figure_{number}.pdf', metadata={'CreationDate': None, 'ModDate': None})
    plt.close(fig)


if __name__ == '__main__':
    magnitude, correction = estimates()
    plot(magnitude, ['2 edits', '4 edits', '8 edits'], [.9, 1, 1.1, 1.2, 1.3], (.89, 1.32),
         'Error factor without balance / with balance', 1)
    plot(correction, ['Whole blocks', 'Head pairs'], [.5, 1, 2, 4, 8], (.32, 8.3),
         'Pooled score error with half correction / full correction', 2)
