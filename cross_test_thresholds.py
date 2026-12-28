"""Across-test fixed-training score thresholds for the hierarchical model.

This module has no Streamlit dependency, so plots can be validated outside
Streamlit. It does NOT change the existing per-test scoring model.
"""
from __future__ import annotations

from io import BytesIO

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from dressage_model import HierarchicalScoreModel, ModelParameters, tests

# Same test progression as pages/brilliance.py. The FEI sequence is a
# presentation convention; it is not a measured ranking of test difficulty.
TEST_ORDER = (
    'USEF Training 1', 'USEF Training 2', 'USEF Training 3',
    'USEF First 1', 'USEF First 2', 'USEF First 3',
    'USEF Second 1', 'USEF Second 2', 'USEF Second 3',
    'USEF Third 1', 'USEF Third 2', 'USEF Third 3',
    'USEF Fourth 1', 'USEF Fourth 2', 'USEF Fourth 3',
    'FEI Prix St Georges', 'FEI Intermediate I',
    'FEI Intermediate A', 'FEI Intermediate B', 'FEI Intermediate II',
    'FEI Grand Prix 16-25', 'FEI Grand Prix', 'FEI Grand Prix Special',
)
TARGETS = (60.0, 63.0)
GAITS = (6.0, 7.0, 8.0)
PROBABILITY = .9
COLORS = {6.0: '#19609B', 7.0: '#BD4815', 8.0: '#007D75'}
MARKERS = {6.0: 'o', 7.0: 's', 8.0: '^'}


def ordered_names() -> list[str]:
    """Use the same order as the brilliance page, and retain future tests."""
    actual = tests()
    return [t for t in TEST_ORDER if t in actual] + sorted(set(actual) - set(TEST_ORDER))


def calculate_thresholds(params: ModelParameters) -> pd.DataFrame:
    """Find minimum fixed horse training for P(score >= target) >= 0.9.

    One model object per test. `required_training` reuses that object's
    movement/score PMF caches across targets and gaits. No Monte Carlo.
    """
    params.validate()
    records = []
    for name in ordered_names():
        model = HierarchicalScoreModel(name, params)
        for target in TARGETS:
            for gait in GAITS:
                t_h = model.required_training(gait, target, PROBABILITY)
                records.append({
                    'Test': name,
                    'Target score (%)': int(target),
                    'Gait': int(gait),
                    'Required training (marks)': float(t_h),
                    'Target probability': PROBABILITY,
                })
    return pd.DataFrame.from_records(records)


def plot_thresholds_across_tests(table: pd.DataFrame, target: int) -> bytes:
    """Return plot PNG with tests in increasing *level*, not increasing B."""
    if target not in (60, 63):
        raise ValueError('Supported targets are 60% and 63%.')
    names = ordered_names()
    slice_ = table[table['Target score (%)'] == target]
    if len(slice_) != 3 * len(names):
        raise ValueError('Threshold data must include all three gaits for every test.')
    fig, ax = plt.subplots(figsize=(16.5, 7.3), layout='constrained')
    xs = np.arange(len(names))
    yvals = []
    for gait in GAITS:
        entries = (slice_[slice_['Gait'] == int(gait)]
                   .set_index('Test')
                   .reindex(names)['Required training (marks)'])
        ys = entries.to_numpy(dtype=float)
        yvals.extend(ys[np.isfinite(ys)])
        ax.plot(xs, ys, lw=2.3, markersize=5.8,
                marker=MARKERS[gait], color=COLORS[gait],
                label=f'Gait {int(gait)}', zorder=3)
    ax.axhline(0, color='#4B6473', ls='--', lw=1.15, alpha=.65, zorder=1)
    ax.grid(axis='y', color='#B9CCD7', alpha=.48, linewidth=.9)
    ax.grid(axis='x', color='#B9CCD7', alpha=.12, linewidth=.6)
    ax.set_axisbelow(True)
    ax.spines[['top', 'right']].set_visible(False)
    ax.set_xticks(xs)
    ax.set_xticklabels(names, rotation=61, ha='right', rotation_mode='anchor', fontsize=8.5)
    ax.tick_params(axis='x', length=0, pad=6)
    ax.tick_params(axis='y', labelsize=10)
    ax.set_xlabel('Dressage test (approximate level / difficulty progression)', fontsize=11, labelpad=13)
    ax.set_ylabel('Required horse-level training $t_h$ (marks)', fontsize=11)
    ax.set_title(f'Training required for a 90% chance of scoring at least {target}%',
                 loc='left', fontsize=16, fontweight='bold', color='#19364A', pad=19)
    ax.legend(loc='upper right', ncol=3, frameon=False, fontsize=11)
    ax.margins(x=.012)
    if yvals:
        span = max(yvals) - min(yvals)
        pad = max(.07, .09*span)
        ax.set_ylim(min(min(yvals), 0)-pad, max(max(yvals), 0)+pad)
    out = BytesIO()
    fig.savefig(out, format='png', dpi=155, facecolor='white', bbox_inches='tight')
    plt.close(fig)
    return out.getvalue()
