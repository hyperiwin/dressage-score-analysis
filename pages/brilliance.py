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
    'classified as brilliance-sensitive in each test. It is a **static reference table**, '
    'not a calculation rerun for each analysis or visitor.'
)
st.latex(r'B=\frac{\sum_j w_j c_j}{\sum_j w_j},\qquad c_j\in\{0,1\}')

table = pd.read_csv(DATA / 'brilliance_factors.csv')
table = table.sort_values(['B', 'Test'], ascending=[True, True]).reset_index(drop=True)

def make_line_plot(frame: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(12, 5.5), layout='constrained')
    x = range(len(frame))
    ax.plot(x, frame['B'], marker='o', linewidth=2)
    ax.set_title('Brilliance factor by test', loc='left', weight='bold')
    ax.set_xlabel('Dressage test (ordered by increasing B)')
    ax.set_ylabel('Brilliance factor B')
    ax.set_xticks(list(x))
    ax.set_xticklabels(frame['Test'], rotation=65, ha='right', fontsize=9)
    ax.set_ylim(0, min(1.02, max(1.0, frame['B'].max() + 0.05)))
    ax.grid(alpha=0.25)
    ax.spines[['top', 'right']].set_visible(False)
    return fig

fig = make_line_plot(table)
st.pyplot(fig, width='stretch')
st.caption('Tests are ordered from lowest to highest brilliance factor B.')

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
    'Static snapshot from Dressage_Tests.xlsx, indexed 20 December 2026. '
    'USEF test definitions use the 2027 cycle and the FEI tests use the '
    'historical sheets documented in the source workbook. '
    'Movement classifications are modeling assumptions. '
    'Revising those assumptions requires an explicit offline update of the static files.'
)
