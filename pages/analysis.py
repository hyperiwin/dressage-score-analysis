"""Public-facing inputs, exact scoring analysis, reference plots, reproducibility downloads."""
from dataclasses import asdict
from io import BytesIO
import json
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
import pandas as pd
import streamlit as st

from dressage_model import (
    HierarchicalScoreModel, ModelParameters, MATCHUPS,
    threshold_grid, tests, win_crossing, wins_grid,
)
from dressage_plots import plot_population, plot_thresholds, plot_wins

VERSION = "hierarchical-1.0.0"


@st.cache_data(show_spinner=False,max_entries=12,ttl=3600)
def analyze(test: str, params: ModelParameters, d_max: float) -> dict:
    model=HierarchicalScoreModel(test,params)
    d_max=min(float(d_max),params.x)
    wins=pd.DataFrame(wins_grid(model,d_max=d_max,d_step=.025))
    crossings=pd.DataFrame([
        dict(lower_gait=lo,higher_gait=hi,probability=chance,
             d=win_crossing(model,lo,hi,chance,max_d=d_max))
        for lo,hi in MATCHUPS for chance in (.5,.9)
    ])
    thresholds=pd.DataFrame(threshold_grid(model))
    pmfs={g:model.population_score_pmf(g) for g in (6.,7.,8.)}
    population=pd.DataFrame({'score_pct':model.score_grid,
                             **{f'gait_{g:g}':pmfs[g] for g in pmfs}})
    images={
        'win_probabilities.png':plot_wins(wins,crossings,test,model.test_data['B'],d_max),
        'training_thresholds.png':plot_thresholds(thresholds,test,model.test_data['B']),
        'population_distributions.png':plot_population(model.score_grid,pmfs,test,model.test_data['B']),
    }
    return {'test':test,'settings':asdict(params), 'test_data':model.test_data,
            'd_max':d_max, 'wins':wins,'crossings':crossings,
            'thresholds':thresholds,'population':population,'images':images}


def downloadable_zip(result: dict) -> bytes:
    bio=BytesIO()
    with ZipFile(bio,'w',ZIP_DEFLATED) as z:
        details={
            'model_version':VERSION,
            'test':result['test'],
            'parameters':result['settings'],
            'training_advantage_plot_range':[0,result['d_max']],
            'brilliance_factor_B':result['test_data']['B'],
            'scoring':'Numbered movements only; independent residuals conditional on horse training.',
            'methods':'Gauss-Jacobi quadrature over errors and horse effects; convolution of awarded half-marks.',
            'win_definition':'Strict score superiority, averaged over independent horse-training pairs conditional on t_lower-t_higher=d; ties counted separately.',
            'threshold_definition':'P(test score >= target | gait, fixed t_h) >= requested probability',
        }
        z.writestr('scenario.json',json.dumps(details,indent=2,allow_nan=False))
        for fname,key in [('win_probabilities.csv','wins'),
                          ('win_crossings.csv','crossings'),
                          ('training_thresholds.csv','thresholds'),
                          ('population_scores.csv','population')]:
            z.writestr(fname,result[key].to_csv(index=False))
        for fname,bytes_ in result['images'].items():z.writestr(fname,bytes_)
        z.writestr('README.txt',
                   'Illustrative hierarchical dressage scoring model. Not an official judging prediction.\n'
                   'Win comparisons average over pairs conditioned on horse training gap d; ties excluded.\n'
                   'Training thresholds condition on a specified horse training value t_h.\n'
                   'Population distributions integrate over bounded horse-level training; default population mean is zero.\n'
                   'The engine uses quadrature and exact discrete convolution, not Monte Carlo sampling.\n'
                   'No collectives, deductions, freestyle, judge panels, or dependence beyond the horse training effect.\n')
    return bio.getvalue()


st.title('Dressage score stability analysis')
st.write('Explore how a horse’s natural movement quality and training can affect dressage scores '
         'under a **hierarchical model** with separate horse-level and movement-level variation.')
st.caption('Research sensitivity analysis · Numbered movements only · Not a prediction of official results')

st.subheader('1 · Choose a test and assumptions')
st.markdown('''**What you control:** Choose a dressage test. To experiment with different assumptions, open
**Advanced parameters**. The starting values reproduce the calibrated example from the most recent Dressage Score Notebook.

- **Gait sensitivity (λ)** determines how strongly natural gait quality affects movements classified as brilliance-sensitive.
- **Rider contribution (r)** changes the expected mark uniformly; negative values are permitted.
- **Horse training** is a characteristic of each horse shared across its movements. Movement execution and judging add further variation.

See the **Model & parameters** page in the left navigation for the complete probability model and parameter definitions.''')

all_tests=list(tests())
start=all_tests.index('FEI Prix St Georges') if 'FEI Prix St Georges' in all_tests else 0
with st.form('run_hierarchical'):
    test=st.selectbox('Dressage test',all_tests,index=start,
                      help='Movement coefficients and brilliance classifications come from the saved test definitions.')
    d_max=st.slider('Maximum training advantage shown in win comparison, d (marks)',
                    min_value=.5,max_value=2.0,value=1.5,step=.1,
                    help='Positive d means the lower-gait horse receives more horse-level training than its opponent.')
    with st.expander('Advanced parameters — change the statistical assumptions',expanded=False):
        st.caption('The defaults are calibrated research assumptions, not established dressage population estimates.')
        c1,c2=st.columns(2)
        with c1:
            z0=st.number_input('Common baseline z₀ (marks)',min_value=0.,max_value=10.,value=6.,step=.1,
                               help='Starting expected mark when no gait advantage, rider contribution, or training is added.')
            lam=st.number_input('Gait sensitivity λ',min_value=0.,max_value=2.,value=.62,step=.02,
                               help='Increment in a brilliance movement per additional gait point before rounding.')
            r=st.number_input('Rider contribution r (marks)',min_value=-3.,max_value=3.,value=-.14,step=.02,
                              help='Common shift applied to every movement; may be negative.')
            x=st.number_input('Maximum absolute horse/total training x (marks)',min_value=.25,max_value=5.,value=2.5,step=.25,
                              help='Bounds horse-level training and the combined horse-plus-movement adjustment.')
        with c2:
            sigma_h=st.number_input('Horse training population SD σₕ (marks)',min_value=.01,max_value=2.,value=.36,step=.01,
                                    help='Variation across horses; affects population curves and conditional-pair win calculations, but not fixed-training thresholds.')
            sigma_m=st.number_input('Movement residual SD parameter σₘ (marks)',min_value=.01,max_value=2.,value=.25,step=.01,
                                    help='Calibrates the mean-zero within-horse Beta residual; actual conditional variance depends on truncation.')
            sigma_e=st.number_input('Judging error SD σₑ (marks)',min_value=.005,max_value=.30,value=.05,step=.005,format='%.3f',
                                    help='Sets the variance of an independent bounded symmetric Beta judging error.')
        st.caption('Population training is centered at τ₆ = τ₇ = τ₈ = 0. Win probability averages over independent horse pairs conditional on lower minus higher training = d.')
    submitted=st.form_submit_button('Run analysis',type='primary',use_container_width=True)

if submitted:
    st.session_state.pop("last_analysis",None)
    params=ModelParameters(z0=z0,lam=lam,r=r,x=x,
                           sigma_h=sigma_h,sigma_m=sigma_m,sigma_e=sigma_e)
    try:
        params.validate()
        with st.spinner('Computing conditional wins, training thresholds and population distributions…'):
            output=analyze(test,params,d_max)
        st.session_state['last_analysis']=output
    except (ValueError,ArithmeticError,AssertionError,FloatingPointError) as err:
        st.error(f'Analysis could not be completed: {err}')

if 'last_analysis' not in st.session_state:
    st.info('Choose a test and click **Run analysis** to show the comparison plots.')
    st.stop()

a=st.session_state['last_analysis']
if a['test'] != test and not submitted:
    st.info(f'Results below are for the last run: **{a["test"]}**. Click Run analysis to update them.')

st.divider()
st.subheader('2 · Results for the selected dressage test')
s1,s2,s3,s4=st.columns(4)
s1.metric('Selected test',a['test'])
s2.metric('Numbered movements',a['test_data']['movement_count'])
s3.metric('Weighted brilliance factor B',f'{a["test_data"]["B"]:.2%}')
s4.metric('Coefficient total',a['test_data']['total_weight'])

st.markdown('#### A. Probability of winning')
st.write('**Read the x-axis:** the horse with lower gait quality receives *d* additional marks of horse-level '
         'training relative to its opponent at neutral training. **Read the y-axis:** the probability '
         'that the lower-gait horse achieves a strictly higher total test score, averaging over pairs '
         'of horses *conditional on that gap*. A crossing at 50% indicates approximate parity in winning chances; '
         'a crossing at 90% indicates a substantial advantage. Ties are reported separately.')
st.image(a['images']['win_probabilities.png'],width='stretch')
with st.expander('Exact win thresholds and ties'):
    st.dataframe(a['crossings'].round(5),hide_index=True,width='stretch')
    st.dataframe(a['wins'].round(5),hide_index=True,width='stretch')

st.markdown('#### B. Horse training required to score 60%, 63% or 70%')
st.write('For each gait score, the lines show the horse-level training value needed to have either '
         'a 50% chance (solid) or a 90% chance (dashed) of scoring **at least** the specified percentage. '
         'These condition on the horse’s training value; they do **not** integrate over the population distribution.')
st.image(a['images']['training_thresholds.png'],width='stretch')
with st.expander('Numerical training thresholds'):
    st.dataframe(a['thresholds'].round(5),hide_index=True,width='stretch')

st.markdown('#### C. Population score distributions')
st.write('Unlike the comparisons above, these distributions integrate over horse-level training '
         'variation within each gait group, with population center τ_g = 0. '
         'The σₕ parameter changes this panel and the conditional-pair win comparison, but not the fixed-training score-threshold panel.')
st.image(a['images']['population_distributions.png'],width='stretch')

with st.expander('Selected test: scoring movements and brilliance classification'):
    st.dataframe(pd.DataFrame(a['test_data']['movements']),hide_index=True,width='stretch')

st.download_button('Download numerical results, plots, and parameters (ZIP)',
                   data=downloadable_zip(a),file_name='Dressage_hierarchical_results.zip',
                   mime='application/zip',type='primary',width='stretch')
st.caption(f'Model {VERSION} · Exact numerical integration/convolution · '
           'Movement brilliance classifications are modeling assumptions · '
           'No collectives, penalties, judge panels, or freestyle scores')
