"""One view of the three held-out tests. No development outcomes are included."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


OUT = Path('results')
ink, gray, blue, teal, amber = '#102f45', '#496274', '#185a9d', '#008276', '#be5c22'


def label(x, y, s, size=11, color=gray, weight='normal'):
    fig.text(x, y, s, fontsize=size, color=color, fontweight=weight, va='top')


def style(ax):
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, colors=gray, labelsize=10, pad=6)
    ax.set_axisbelow(True)
    ax.grid(axis='x', color='#e1e9ed', linewidth=.85)


def read(name):
    return json.loads((OUT/(name+'.json')).read_bytes())


if __name__ == '__main__':
    general = read('generalization')
    risk = read('risk_results')
    control = read('control_results')
    fig = plt.figure(figsize=(12.4,8.5), facecolor='white')
    label(.045,.955,'Predicting the next token after removing model components',21,ink,'bold')
    label(.046,.902,'SmolLM2-360M-Instruct and Qwen3-0.6B   /   16 held-out books and 96 paired questions')
    label(.046,.825,'01   Can smaller edits predict a larger one?',14,ink,'bold')
    label(.046,.781,'Exact replacement tokens among actual switches')
    ax = fig.add_axes([.171,.53,.296,.203])
    style(ax)
    for j,(count,color) in enumerate([(2,teal),(4,blue),(8,amber)]):
        rows = [general[f'both_{kind}_{count}'] for kind in ['head','neuron','group','layer']]
        values = [100*r['recovered']/r['changes'] if r['changes'] else np.nan for r in rows]
        ax.scatter(values, np.arange(4)[::-1]+(1-j)*.19, s=52, color=color,
                   linewidth=.6, edgecolor='white',label=str(count)+' edits')
    ax.set(xlim=(0,103),ylim=(-.55,3.55),xticks=[0,25,50,75,100],
           xticklabels=['0','25','50','75','100%'],yticks=[3,2,1,0],
           yticklabels=['Head pairs','Active neurons','Neuron groups','Whole blocks'])
    ax.legend(loc='upper center',ncols=3, bbox_to_anchor=(.45,-.18),fontsize=9.5,
              handletextpad=.1,columnspacing=1.25,frameon=False)
    label(.532,.825,'02   Can we flag likely mistakes?',14,ink,'bold')
    label(.532,.781,'Errors among 9,472 selected forecasts')
    ax = fig.add_axes([.682,.53,.237,.203])
    style(ax)
    methods = ['margin','interaction','cross','full']
    errors = [risk['quota_errors'][m] for m in methods]
    ax.barh([3,2,1,0], errors, color=['#9aaeb8',amber,blue,teal], height=.54)
    ax.set(yticks=[3,2,1,0], yticklabels=['Margin only','Interaction / gap','Other model fit','Two-model fit'],
           xlim=(0,max(errors)*1.20),ylim=(-.55,3.55))
    for i, value in enumerate(errors):
        ax.text(value+max(errors)*.025,3-i,f'{value:,.0f}',va='center',color=ink,fontsize=10)
    label(.532,.448,'Keep half within each model, edit type and size.',10)
    label(.046,.389,'03   Can one edit make the correct answer win in both option orders?',14,ink,'bold')
    label(.046,.346,'Number of newly solved items when choosing between A and B. Reversing the options reverses the required letter.')
    ax = fig.add_axes([.105,.105,.845,.195])
    style(ax)
    ax.xaxis.grid(False)
    ax.yaxis.grid(True, color='#e1e9ed',linewidth=.85)
    x = np.array([0,1,2,3.6,4.6,5.6])
    values = [control[m+'_'+k]['overall']['ab']['correct']
              for m in ['smol','qwen'] for k in ['head','group','layer']]
    for col,(key,title,color) in enumerate([('successes','Chosen edit',teal),('random9','Random search, 9 tries',amber),
                                           ('greedy9','Learned list, 9 tries',blue)]):
        heights = [r[key] for r in values]
        bars = ax.bar(x+.24*(col-1),heights,color=color,width=.205,label=title)
        ax.bar_label(bars, labels=[f'{h:.1f}' if col==1 else str(h) for h in heights],
                     fontsize=9, padding=2,color=ink)
    ax.set_xticks(x, ['Head pairs','Neuron groups','Blocks']*2)
    ax.set_ylim(0,ax.get_ylim()[1]*1.17)
    ax.legend(ncols=1,bbox_to_anchor=(.67,.82),loc='center',frameon=True,framealpha=1,edgecolor='none',fontsize=9.5,
              handlelength=.85,handletextpad=.5,labelspacing=.7)
    for pos,name,idx in [(.272,'SmolLM2',0),(.72,'Qwen3',3)]:
        fig.text(pos,.039,f'{name}   /   {values[idx]["eligible"]} eligible items',ha='center',color=ink,weight='bold',size=10)
    fig.savefig(OUT/'comparison.png',dpi=180)
    fig.savefig(OUT/'comparison.pdf')
