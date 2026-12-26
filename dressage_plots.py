"""Figures for the calibrated hierarchical dressage score model."""
from io import BytesIO

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd

COLORS = {'blue':'#19609B','teal':'#007D75','orange':'#BD4815','ink':'#19364A'}


def _output(fig) -> bytes:
    b=BytesIO()
    fig.savefig(b,format='png',dpi=155,bbox_inches='tight',facecolor='white')
    plt.close(fig)
    return b.getvalue()


def _axis(ax):
    ax.grid(alpha=.17)
    ax.spines[['top','right']].set_visible(False)
    ax.tick_params(labelsize=9)
    ax.set_axisbelow(True)


def plot_wins(wins:pd.DataFrame, crossing:pd.DataFrame, test:str, B:float,
              d_max:float=1.5) -> bytes:
    fig,axs=plt.subplots(1,2,figsize=(12.6,4.6),sharex=True,sharey=True,layout='constrained')
    fig.suptitle('How much better trained must the lower-gait horse be to win?',fontsize=17,fontweight='bold',color=COLORS['ink'])
    specs = [([(6.,7.),(7.,8.)],'One gait point apart'), ([(6.,8.)],'Two gait points apart')]
    for ax,(pairs,subtitle) in zip(axs,specs):
        for lo,hi in pairs:
            z=wins[(wins.lower_gait==lo)&(wins.higher_gait==hi)]
            color=COLORS['blue'] if hi-lo==1 else COLORS['orange']
            style='-' if lo in (6.,) else '--'
            ax.plot(z.d,z.win,color=color,lw=2.6,ls=style,
                    label=f'Gait {lo:g} beats gait {hi:g}')
            for chance in (.5,.9):
                hit=crossing[(crossing.lower_gait==lo)&(crossing.higher_gait==hi)&(crossing.probability==chance)]
                if hit.empty or not np.isfinite(hit.d.iloc[0]):continue
                v=float(hit.d.iloc[0])
                ax.plot([v],[chance],'o',ms=5,markeredgewidth=1.2,
                        markeredgecolor=color,markerfacecolor='white' if chance==.9 else color,zorder=5)
                if chance==.5:
                    ax.annotate(f'{v:.3f}',xy=(v,chance),xytext=(0,13),textcoords='offset points',
                                ha='center',color=color,fontweight='bold',fontsize=9)
                elif lo == 6.:
                    ax.annotate(f'{v:.3f}',xy=(v,chance),xytext=(6,-14),textcoords='offset points',
                                ha='left',color=color,fontweight='bold',fontsize=9)
        for y in (.5,.9):
            ax.axhline(y,ls=':',color=COLORS['ink'],lw=1,alpha=.6)
        ax.set_xlim(0,d_max)
        ax.set_ylim(-.015,1.035)
        _axis(ax)
        ax.set_title(subtitle,fontsize=12,fontweight='bold',loc='left',pad=12)
        ax.set_xlabel('Training advantage of lower-gait horse d (marks)',fontsize=10)
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.legend(loc='lower right',frameon=False,fontsize=9)
    axs[0].set_ylabel('Probability of a strict win',fontsize=11)
    fig.supxlabel(f'{test}   •   B = {B:.2%}   •   Filled dots = 50%, open circles = 90% (ties excluded)',
                  fontsize=10,color='#4F6675')
    return _output(fig)


def plot_thresholds(df:pd.DataFrame,test:str,B:float) -> bytes:
    fig,ax=plt.subplots(figsize=(11.6,5.25),layout='constrained')
    colors={60:COLORS['blue'],63:COLORS['teal'],70:COLORS['orange']}
    for goal in (60,63,70):
        for prob in (.5,.9):
            z=df[(df.score_pct==goal)&(df.probability==prob)]
            ax.plot(z.gait,z.t_h,linestyle='-' if prob==.5 else '--',
                    marker='o',markersize=5,linewidth=2.2,color=colors[goal],
                    markerfacecolor=colors[goal] if prob==.5 else 'white',
                    label=f'{goal}% score · {prob:.0%} chance')
    _axis(ax)
    ax.axhline(0,color=COLORS['ink'],lw=1.1)
    ax.set_xlim(5.9,8.1)
    ax.set_xticks([6,6.5,7,7.5,8])
    ax.set_xlabel('Gait score',fontsize=11)
    ax.set_ylabel('Required horse-level training tₕ (marks)',fontsize=11)
    ax.set_title(f'Training needed to reach each score — {test}',loc='left',
                 color=COLORS['ink'],fontsize=17,fontweight='bold',pad=15)
    ax.legend(loc='upper right',frameon=False,ncol=2,fontsize=9)
    ax.text(.02,-.17,f'B = {B:.2%}   •   Solid = 50% chance   •   Dashed = 90% chance\n'
            'Negative values indicate below-average training suffices under these assumptions.',
            transform=ax.transAxes,fontsize=9,color='#4F6675',va='top')
    return _output(fig)


def plot_population(scores:np.ndarray,pmfs:dict,test:str,B:float) -> bytes:
    fig,ax=plt.subplots(figsize=(11.6,4.7),layout='constrained')
    colors={6.:COLORS['blue'],7.:COLORS['orange'],8.:COLORS['teal']}
    for g,p in pmfs.items():
        keep=p>1e-6
        ax.plot(scores[keep],p[keep],lw=2.3,color=colors[g],label=f'Gait {g:g}')
    _axis(ax)
    ax.set(xlabel='Total test score (%)',ylabel='Probability at each attainable score')
    ax.set_title(f'Population score distributions — {test}',loc='left',color=COLORS['ink'],fontsize=16,fontweight='bold')
    ax.legend(frameon=False)
    ax.text(.02,-.22,f'Population training centered at zero; σₕ controls variability. B = {B:.2%}.\n'
            'Discrete score probabilities (not a continuous probability density).',
            transform=ax.transAxes,fontsize=9,color='#4F6675',va='top')
    return _output(fig)
