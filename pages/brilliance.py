"""Static reference: display B values computed once from Dressage_Tests.xlsx."""
from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data'

st.title('Brilliance factors by dressage test')
st.write(
    'The brilliance factor **B** is the coefficient-weighted share of numbered movements '
    'classified as brilliance-sensitive in each test. Results are displayed as a static reference table. '
    'Non-brilliance movements are reinback, turn on the haunches, walk pirouette, and free walk, receiving c_j = 1. '
    'All other movements are modeled as gait sensitive brilliance movements with c_j=1. Weights w_j are movement '
    'coefficients as they appear in the evaluated dressage tests.'
)
st.latex(r'B=\frac{\sum_j w_j c_j}{\sum_j w_j},\qquad c_j\in\{0,1\}')

# Pedagogical progression through the standard USEF levels followed by FEI tests.
# FEI Intermediate / age-specific pathways are not a strict single difficulty ranking;
# this is a sensible display sequence, not a measured difficulty estimate.
TEST_ORDER = [
    'USEF Training 1', 'USEF Training 2', 'USEF Training 3',
    'USEF First 1', 'USEF First 2', 'USEF First 3',
    'USEF Second 1', 'USEF Second 2', 'USEF Second 3',
    'USEF Third 1', 'USEF Third 2', 'USEF Third 3',
    'USEF Fourth 1', 'USEF Fourth 2', 'USEF Fourth 3',
    'FEI Prix St Georges', 'FEI Intermediate I',
    'FEI Intermediate A', 'FEI Intermediate B', 'FEI Intermediate II',
    'FEI Grand Prix 16-25', 'FEI Grand Prix', 'FEI Grand Prix Special',
]
table = pd.read_csv(DATA / 'brilliance_factors.csv')
missing = set(table['Test']) - set(TEST_ORDER)
if missing:
    st.warning('New tests are not yet in the display order: ' + ', '.join(sorted(missing)))
rank = {name: index for index, name in enumerate(TEST_ORDER)}
table['_rank'] = table['Test'].map(rank).fillna(len(TEST_ORDER))
table = table.sort_values(['_rank', 'Test']).drop(columns='_rank').reset_index(drop=True)

def make_line_plot(frame: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(12, 5.5), layout='constrained')
    x = range(len(frame))
    ax.plot(x, frame['B'], marker='o', linewidth=2)
    ax.set_title('Brilliance factor by test', loc='left', weight='bold')
    ax.set_xlabel('Dressage test (in approximate level / difficulty progression)')
    ax.set_ylabel('Brilliance factor B')
    ax.set_xticks(list(x))
    ax.set_xticklabels(frame['Test'], rotation=65, ha='right', fontsize=9)
    ax.set_ylim(0, min(1.02, max(1.0, frame['B'].max() + 0.05)))
    ax.grid(alpha=0.25)
    ax.spines[['top', 'right']].set_visible(False)
    return fig

fig = make_line_plot(table)
st.pyplot(fig, width='stretch')
st.caption('Tests follow the usual level progression, beginning with USEF Training 1; FEI Intermediate and age-group tests are not a strict total difficulty ranking.')

display_table = table.copy()
display_table['B (%)'] = (display_table['B'] * 100).round(2)
display_table = display_table.drop(columns=['B'])
st.dataframe(display_table, hide_index=True, width='stretch')
st.download_button(
    'Download fixed brilliance-factor table (CSV)',
    data=(DATA / 'brilliance_factors.csv').read_bytes(),
    file_name='brilliance_factors.csv',
    mime='text/csv'
)
st.caption(
    'Brilliance factors derived from static snapshot of dressage tests (source repo: data/Dressage_Tests.xlsx), indexed 20 December 2026. '
    'USEF test definitions use the 2027 cycle and the FEI tests use the 2022 FEI score sheets. '
    'Movement classifications of brilliance vs. non-brilliance are modeling assumptions. '
    'Revising those assumptions or updating the tests requires an offline update of the static files.'
)
