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


def plot_wins(wins: pd.DataFrame, crossing: pd.DataFrame, test: str, B: float,
              d_max: float = 1.5, fixed_points: pd.DataFrame | None = None) -> bytes:
    """Plot both gait comparisons, with exact probabilities at d=0.5 and d=1.

    `fixed_points` must be computed by the model itself, rather than by
    interpolation of a plot grid.  Both summary values and diamond markers
    use those exact calculations. Crossings are computed separately.
    """
    fig = plt.figure(figsize=(14.5, 6.1), layout='constrained')
    gs = fig.add_gridspec(1, 2, width_ratios=(4.75, 1.65))
    ax = fig.add_subplot(gs[0, 0])
    panel = fig.add_subplot(gs[0, 1])
    panel.axis('off')

    pairs = [
        (6., 7., COLORS['blue'], 'Gait 6 vs. gait 7'),
        (6., 8., COLORS['orange'], 'Gait 6 vs. gait 8'),
    ]
    for lo, hi, color, label in pairs:
        z = wins[(wins.lower_gait == lo) & (wins.higher_gait == hi)]
        ax.plot(z.d, z.win, color=color, lw=2.7, label=label)
        for chance in (.5, .9):
            hit = crossing[(crossing.lower_gait == lo) &
                           (crossing.higher_gait == hi) &
                           (np.isclose(crossing.probability, chance))]
            if hit.empty or not np.isfinite(hit.d.iloc[0]):
                continue
            d = float(hit.d.iloc[0])
            if not 0 <= d <= d_max:
                continue
            ax.plot(d, chance, 'o', ms=7, markeredgewidth=1.6,
                    markeredgecolor=color,
                    markerfacecolor=color if chance == .5 else 'white', zorder=6)
            yoff = 13 if chance == .5 else -17
            ax.annotate(f'{d:.3f}', xy=(d, chance),
                        xytext=(0, yoff), textcoords='offset points',
                        ha='center', color=color, fontsize=9, fontweight='bold')

        if fixed_points is not None:
            f = fixed_points[(fixed_points.lower_gait == lo) &
                             (fixed_points.higher_gait == hi)]
            for r in f.itertuples():
                if r.d <= d_max + 1e-10:
                    ax.scatter([r.d], [r.win], marker='D', s=50, zorder=8,
                               facecolor='white', edgecolor=color, linewidth=1.8)

    for y, tag in [(0.5, '50%'), (0.9, '90%')]:
        ax.axhline(y, ls=':', color=COLORS['ink'], lw=1.1, alpha=.55)
        ax.text(.012, y+.017, f'{tag} win chance', color=COLORS['ink'],
                transform=ax.get_yaxis_transform(), fontsize=9,
                ha='left', va='bottom')
    for d in (0.5, 1.0):
        if d <= d_max + 1e-9:
            ax.axvline(d, color='#667983', lw=1.25, ls='--', alpha=.7)
            ax.annotate(f'{d:g} mark' + ('s' if d != 1 else ''),
                        xy=(d,1.01), xycoords=('data','axes fraction'),
                        xytext=(0,3), textcoords='offset points',
                        ha='center', va='bottom', fontsize=9, color='#536978')
    xticks=np.unique(np.r_[np.arange(0, d_max+.001, .25), d_max,
                             [v for v in (.5, 1.) if v <= d_max]])
    ax.set_xticks(xticks)
    ax.set_xlim(0, d_max)
    ax.set_ylim(-.015, 1.035)
    _axis(ax)
    ax.set_xlabel('Training advantage of gait-6 horse d (marks)', fontsize=11)
    ax.set_ylabel('Probability gait 6 wins (strictly higher test score)', fontsize=11)
    ax.set_title(f'Win probability by training advantage — {test}', loc='left',
                 fontsize=15, fontweight='bold', color=COLORS['ink'], pad=34)
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.legend(loc='lower right', frameon=False, fontsize=10)

    # Numerical key beside, rather than covering, the probability curves.
    panel.set_xlim(0,1)
    panel.set_ylim(0,1)
    panel.text(.02, .96, 'Exact win probability', fontsize=13, weight='bold',
               color=COLORS['ink'], va='top')
    panel.text(.02, .90, 'At these training advantages:', fontsize=10,
               color='#526B79', va='top')
    panel.text(.56, .79, '0.5 mark', ha='center', fontsize=10,
               weight='bold', color=COLORS['ink'])
    panel.text(.91, .79, '1.0 mark', ha='center', fontsize=10,
               weight='bold', color=COLORS['ink'])
    for y, (lo, hi, color, name) in zip((.66,.46), pairs):
        panel.plot([.03, .14], [y, y], color=color, lw=3, clip_on=False)
        panel.text(.02, y+.08, name, fontsize=11, color=color,
                   va='bottom', weight='bold')
        for d, xpos in ((.5,.56),(1.,.91)):
            if fixed_points is None:
                label = '—'
            else:
                hit = fixed_points[(fixed_points.lower_gait == lo) &
                                   (fixed_points.higher_gait == hi) &
                                   (np.isclose(fixed_points.d,d))]
                label = '—' if hit.empty else f'{float(hit.win.iloc[0]):.1%}'
            panel.text(xpos, y, label, fontsize=15, weight='bold',
                       ha='center', va='center', color=color)
    panel.plot([.02, .98], [.37, .37], color='#D9E3E9', lw=1)
    panel.text(.02, .32, '◇  Diamonds identify these four', fontsize=9.5,
               color='#526B79', va='top')
    panel.text(.12, .26, 'values on the curves.', fontsize=9.5,
               color='#526B79', va='top')
    panel.text(.02, .13, 'Strict wins only; ties excluded.', fontsize=9.4,
               color='#526B79', va='top')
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


def plot_population(scores: np.ndarray, pmfs: dict, test: str, B: float) -> bytes:
    """Plot the computed discrete PMF, without KDE or artificial smoothing.

    The horse-level integration uses >=151 quadrature nodes in the model,
    removing the oscillations created by the old 25-node calculation.
    """
    fig, ax = plt.subplots(figsize=(11.6, 4.9), layout='constrained')
    colors = {6.: COLORS['blue'], 7.: COLORS['orange'], 8.: COLORS['teal']}
    for gait, pmf in pmfs.items():
        keep = pmf > 1e-7
        ax.plot(scores[keep], pmf[keep], lw=2.4,
                color=colors[gait], label=f'Gait {gait:g}')
    _axis(ax)
    ax.set(xlabel='Total test score (%)',
           ylabel='Probability at each attainable score')
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.set_title(f'Population score distributions — {test}',
                 loc='left', color=COLORS['ink'], fontsize=16,
                 fontweight='bold')
    ax.legend(frameon=False)
    return _output(fig)
