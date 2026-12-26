"""Static reference: display B values computed once from Dressage_Tests.xlsx."""
from pathlib import Path
import pandas as pd
import streamlit as st

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'data'

st.title('Brilliance factors by dressage test')
st.write('The brilliance factor **B** is the coefficient-weighted share of numbered movements '
         'classified as brilliance-sensitive in each test. It is a **static reference table**, '
         'not a calculation rerun for each analysis or visitor.')
st.latex(r'B=\frac{\sum_j w_j c_j}{\sum_j w_j},\qquad c_j\in\{0,1\}')
st.image(DATA/'brilliance_factors.png',width='stretch')
table=pd.read_csv(DATA/'brilliance_factors.csv')
table['B (%)']=(table['B']*100).round(2)
table=table.drop(columns=['B'])
st.dataframe(table,hide_index=True,width='stretch')
st.download_button('Download fixed brilliance-factor table (CSV)',
                   data=(DATA/'brilliance_factors.csv').read_bytes(),
                   file_name='brilliance_factors.csv',mime='text/csv')
st.caption('Static snapshot from Dressage_Tests.xlsx, indexed 20 December 2026. '
           'USEF test definitions use the 2027 cycle and the FEI tests use the '
           'historical sheets documented in the source workbook. '
           'Movement classifications are modeling assumptions. '
           'Revising those assumptions requires an explicit offline update of the static files.')
