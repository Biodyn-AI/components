"""Read the four saved summaries and render a self-contained study figure."""
from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


OUT = Path(__file__).parent/'results'
TAGS = ['smol_small','smol_large','qwen_small','qwen_large']
NAMES = ['SmolLM2 360M','SmolLM2 1.7B','Qwen3 0.6B','Qwen3 4B']
INK,GRAY,BLUE,ORANGE,TEAL = '#15334a','#4d6377','#24599a','#bf571e','#00786a'


def frame(ax, title, caption):
    ax.spines[:].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis='x',color='#d9e3ea',linewidth=.8)
    ax.tick_params(length=0,pad=6,colors=GRAY,labelsize=10)
    ax.set_yticks([3,2,1,0],NAMES)
    ax.set_ylim(-.5,3.55)
    ax.text(-.27,1.32,title,transform=ax.transAxes,color=INK,fontsize=13,weight='bold')
    ax.text(-.27,1.16,caption,transform=ax.transAxes,color=GRAY,fontsize=10)


def key(ax):
    ax.legend(loc='upper center',bbox_to_anchor=(.42,-.19),frameon=False,ncols=2,
              handletextpad=.45,columnspacing=1.6,fontsize=9.6,labelcolor=INK)


def plot():
    summaries = [json.loads((OUT/tag/'summary.json').read_bytes()) for tag in TAGS]
    fig,axes = plt.subplots(2,2,figsize=(13.6,8.75))
    fig.subplots_adjust(left=.146,right=.964,top=.778,bottom=.135,wspace=.55,hspace=1.0)
    fig.text(.055,.939,'How far do predictions from smaller models transfer?',size=21,weight='bold',color=INK)
    fig.text(.055,.894,'32 new books   /   4,736 joint interventions per checkpoint   /   same frozen risk model throughout',
             size=11.5,color=GRAY)
    y = np.arange(3,-1,-1)
    ax=axes[0,0]
    frame(ax,'1   Gain over ranking by score margin','Percentage points of accuracy among the safest half of predicted switches')
    ax.axvline(0,color=GRAY,ls='--',lw=1)
    for k,color,shift,label in [('pooled',BLUE,.135,'Pooled'),('matched',TEAL,-.135,'Within edit type and size')]:
        for j,s in enumerate(summaries):
            stats = s['paired'][k]
            ax.plot(np.array(stats['ci95'])*100,[y[j]+shift]*2,color=color,lw=2)
            ax.scatter(stats['point']*100,y[j]+shift,color=color,s=47,label=label if j==0 else None)
    ax.margins(x=.08)
    key(ax)
    ax=axes[0,1]
    frame(ax,'2   Predicting the size of the score error','Typical error factor across all edits. Closer to 1 is better.')
    for k,color,shift,label in [('power',ORANGE,.145,'Fitted power of total size'),
                                ('interaction',TEAL,-.145,'Pair products')]:
        vals = [s['scale']['all'][k]['factor'] for s in summaries]
        bars = ax.barh(y+shift,np.array(vals)-1,left=1,height=.25,color=color,label=label)
        ax.bar_label(bars,labels=[f'{v:.2f}×' for v in vals],padding=4,color=INK,size=9)
    ax.set_xlim(1,1+(ax.get_xlim()[1]-1)*1.18)
    key(ax)
    ax=axes[1,0]
    frame(ax,'3   Doubling the removal strength','Median error multiplier from ¼ to ½ strength, above the numerical floor')
    for k,color,shift,label in [('residual',BLUE,.14,'Singles only'),('higher',ORANGE,-.14,'After pair correction')]:
        vals = [s['diagnostics']['all']['slope'][1][k] for s in summaries]
        for j,v in enumerate(vals):
            if v['resolved']:
                ax.plot(2**np.array(v['quartiles']),[y[j]+shift]*2,color=color,lw=2)
                ax.scatter(2**v['median'],y[j]+shift,color=color,s=47,label=label if j==0 else None)
    for x in (4,8):
        ax.axvline(x,color=GRAY,ls='--',lw=1)
    ax.set_xlim(left=0)
    key(ax)
    ax=axes[1,1]
    frame(ax,'4   How much error remains after pairs?','Ratio of pooled RMS errors. Above 1 means the correction hurts.')
    for n,color,shift,label in [('4',TEAL,.145,'Four edits'),('8',ORANGE,-.145,'Eight edits')]:
        vals = [s['diagnostics']['all']['pairs'][n]['relative_higher'] for s in summaries]
        bars = ax.barh(y+shift,vals,height=.25,color=color,label=label)
        ax.bar_label(bars,labels=[f'{v:.2f}' for v in vals],padding=4,color=INK,size=9)
    ax.axvline(1,color=INK,ls='--',lw=1)
    ax.set_xlim(0,ax.get_xlim()[1]*1.12)
    key(ax)
    fig.text(.055,.018,'Lines show 95% book bootstrap intervals in panel 1 and interquartile ranges in panel 3. Dashed lines in panel 3 mark the local predictions of 4× and 8×.',
             color=GRAY,size=9)
    fig.savefig(OUT/'transfer.pdf')
    fig.savefig(OUT/'transfer.png',dpi=165)


if __name__ == '__main__':
    plot()
