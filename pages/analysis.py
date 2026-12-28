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

VERSION = "hierarchical-1.2.0"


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
    # Evaluate these probabilities directly, even if a particular value does
    # not fall on the line plot's grid. Keep ties and losses for download.
    fixed_points=pd.DataFrame([
        dict(test=test,lower_gait=lo,higher_gait=hi,d=d,
             win=values[0],tie=values[1],loss=values[2])
        for lo,hi in ((6.,7.),(6.,8.))
        for d in (.5,1.0)
        for values in (model.win_and_tie(lo,hi,d),)
    ])
    thresholds=pd.DataFrame(threshold_grid(model))
    pmfs={g:model.population_score_pmf(g) for g in (6.,7.,8.)}
    population=pd.DataFrame({'score_pct':model.score_grid,
                             **{f'gait_{g:g}':pmfs[g] for g in pmfs}})
    images={
        'win_probabilities.png':plot_wins(wins,crossings,test,model.test_data['B'],d_max,fixed_points=fixed_points),
        'training_thresholds.png':plot_thresholds(thresholds,test,model.test_data['B']),
        'population_distributions.png':plot_population(model.score_grid,pmfs,test,model.test_data['B']),
    }
    return {'test':test,'settings':asdict(params), 'test_data':model.test_data,
            'd_max':d_max, 'wins':wins,'crossings':crossings,'fixed_points':fixed_points,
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
                          ('fixed_training_advantage_probabilities.csv','fixed_points'),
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


st.title('Model-based Per-Test Dressage Score Analysis')
st.write('**Objective**: Explore the relative impact of gait quality, training, and rider influence on dressage scores '
         'under a hypothetical model for training distributions with separate population-level (horse) and '
         'individual (movement) variations. The model treats rider skill and influence and a common "preparedness" baseline '
         'as **shared parameters** across horses, specifies discrete gait quality scores (6, 7, or 8), and treats training '
         'as the only random variable(s) in the model, other than a small noise term. This provides an "all else equal" heuristic '
         'enabling direct comparison of scoring distribution outcomes across gait classes as a function of training. See the model '
         ' page for more details. \n\n'
         '**AI Use Disclaimer**: Streamlit interface, modeling, numerical integration, and plotting code co-developed '
         'with ChatGPT. Model definition and parameter selection primarily performed by the author with verification '
         'tests and tuning facilitated by ChatGPT. This model and interface are a work in progress and are continuing '
         'to be evaluated by the author for correctness and relevance (26-Dec-26).')
st.caption('Research analysis · Numbered movements only · Not a prediction of official results')

st.subheader('1 · Choose a test and assumptions')
st.markdown('''Select a dressage test and adjust the assumptions on parameter values below. All values are measured in **marks** unless noted otherwise. "Marks" are fractional points from 0 to 10 used in scoring individual movements in dressage tests. Marks are not limited to half-points. Scores in the model will automatically be rounded to half-points for analysis.

- **Common baseline (z₀):** Represents the gait score received by all horses in "non-brilliance" movements (reinback, turn on the haunches, walk pirouette, free walk). Contributions from gait quality, rider, and training modify this score. Constant across all horses once selected. Must be in [0,10] (as in movement scores). Default: 6, indicating a horse with correct rhythm and regularity in gaits.
- **Gait sensitivity (λ):** Fractional contribution of relative gait score g-z₀ added to brilliance movements before rounding to half-marks. Constant across all horses once selected. This factor represents the degree of "gait inflation" present in scoring. Must be in [0,1]. Default 0.62, meaning for every 1 point difference in gait score, the horse receives 0.62 added to every movement (more than a half-point increase).
- **Rider contribution (r):** Represents the influence of the rider on each movement, attributed to skill and effectiveness, added to the base score. Constant across all horses once selected. Should be in [-1,1] to limit the effect of the rider to a deviation from the scaled gait score no more than 1 point up or down. Default: -0.14, meaning a slight decrease in movement score attributed to the rider. 
- **Maximum absolute training (x):** Represents the maximum number of points up or down that training quality influences the score. Applies to the combined individual training quality and movement-specific adjustment. Constant across all horses once selected, but impacts random variables in training distribution models. Since gait scores g=6,7,8 are evaluated, this is most useful when x<4. Default: 2.5, meaning training changes the movement score no more than 2.5 points up or down.

**Example**: For the default values of the above parameters, before drawing for training, the score of a brilliance movement for a horse with 7 gaits is z₀+λ(g-z₀)+r = 6+0.62-0.14=6.48, which rounds to 6.5. For a horse with 6 gaits, the score is 5.86, which rounds to 6. A training adjustment >0.27 is required to push the 7-gait horse's score to a 7 and a training adjustment of >0.39 is required to push the 6-gait horse's score to 6.5, with half-point rounding).

**Model**: For the equations and distribution assumptions, see **Model & parameters** in the left navigation.
''')

all_tests=list(tests())
start=all_tests.index('FEI Prix St Georges') if 'FEI Prix St Georges' in all_tests else 0
with st.form('run_hierarchical'):
    test=st.selectbox('Dressage test',all_tests,index=start,
                      help='Movement coefficients and brilliance classifications come from the saved test definitions.')
    c1,c2=st.columns(2)
    with c1:
        z0=st.number_input('Common baseline z₀ (marks in range [0,10])',min_value=0.,max_value=10.,value=6.,step=.1,
                           help='Base movement score for all horses attributed to fundamentals of correct gaits, valued in [0,10].')
        r=st.number_input('Rider contribution r (marks in range [-1,1])',min_value=-3.,max_value=3.,value=-.14,step=.02,
                          help='Uniform additive adjustment applied to every movement attributed to rider skill and effectiveness.')
    with c2:
        lam=st.number_input('Gait sensitivity λ (scale factor in range [0,1])',min_value=0.,max_value=2.,value=.62,step=.02,
                            help='Weighting on pre-rounding marks for gait quality vs. common baseline in brilliance movements.')
        x=st.number_input('Max abs. training x adjustment (marks in range [-4,4])',min_value=.5,max_value=5.,value=2.5,step=.25,
                          help='Bounds random variables drawn for individual horse training and conditional movement training score contributions.')
    
    with st.expander('Advanced parameters', expanded=False):
        st.caption('The statistical defaults are illustrative calibration assumptions.')
        c3, c4 = st.columns(2)

        with c3:
            sigma_h = st.number_input(
                'Horse training SD σₕ (marks in range [0.01,1])',
                min_value=0.01, max_value=2.0,
                value=0.36, step=0.01,
                help='Standard deviation of horse-level training across the population. '
                     'Affects population score distributions and conditional-pair win probabilities.'
            )

            sigma_m = st.number_input(
                'Movement training residual SD σₘ (marks in range [0.01,0.5])',
                min_value=0.01, max_value=2.0,
                value=0.25, step=0.01,
                help='Beta residual concentration; truncation can change '
                     'the realized conditional SD.'
            )

        with c4:
            sigma_e = st.number_input(
                'Judging variability SD σₑ (marks in range [0.005,0.25])',
                min_value=0.005, max_value=0.30,
                value=0.05, step=0.005, format='%.3f',
                help='SD of independent, bounded judging variability before rounding.'
            )

            d_max = st.slider(
                'Maximum training advantage shown in results (marks in range [1,2])',
                min_value=1.0, max_value=2.0,
                value=1.5, step=0.1,
                help='Upper bound of training advantage d on the win-comparison x-axis.'
            )

        # The between-horse training SD is fixed at the reference calibration;
        # users adjust the two residual/error SDs only in this interface.
    submitted=st.form_submit_button('Run analysis',type='primary',use_container_width=True)

if submitted:
    st.session_state.pop("last_analysis",None)
    params=ModelParameters(z0=z0,lam=lam,r=r,x=x,
                           sigma_h=sigma_h,
                           sigma_m=sigma_m,sigma_e=sigma_e)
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
st.subheader(f'2 · Results — {a["test"]}')
st.metric(f'Weighted brilliance factor B for {a["test"]}',f'{a["test_data"]["B"]:.2%}')
st.caption('See Brilliance page for movement counts and coefficient totals.')

st.markdown('#### A. Probability of winning: How much can training improve per horse performance over their perceived gait quality relative to higher gait quality horses?')
st.write('Compare the expected performance of 6-movers vs. 7- and 8-movers as relative training quality of the 6-mover '
         'improves: The horse with lower gait quality (g=6) receives *d* additional marks for overall training relative '
         'to horses with 7 or 8 quality gaits (x-axis: relative training quality of 6-mover increases left-to-right). '
         'The y-axis shows the probability that the lower-gait horse achieves a *strictly higher total movement score*, '
         'averaging over pairs (low-quality, high-quality) gaits conditional on the gap *d*. A crossing at 50% indicates '
         'approximate parity in winning chances; a crossing at 90% indicates a substantial advantage to the 6-mover. '
         'Dashed vertical guides mark 0.5 and 1.0 mark a half-point, resp. whole point, training compensation of the '
         '6-mover in *every movement* of the test. Ties are reported separately.')
st.image(a['images']['win_probabilities.png'],width='stretch')
st.caption('Filled dots mark 50% winning probability; open circles mark 90%. '
           'Crossing labels give corresponding training compensation marks in every movement required for the 6-mover. '
           'The four white diamonds mark strict-win probabilities at exactly 0.5 and 1.0 training mark compensation by '
           'the 6-mover. The table on the right of the chart shows their probabilities.')
st.write('**Win probabilities at fixed training advantages**')
fixed_table=a['fixed_points'].copy()
fixed_table['Comparison']=fixed_table.apply(
    lambda row: f'Gait {row.lower_gait:g} vs. gait {row.higher_gait:g}',axis=1)
fixed_table['Training advantage (marks)']=fixed_table['d']
fixed_table['Win probability']=fixed_table['win'].map(lambda p:f'{p:.1%}')
st.dataframe(fixed_table[['Comparison','Training advantage (marks)','Win probability']],
             hide_index=True,width='stretch')
with st.expander('Exact win thresholds and ties'):
    st.dataframe(a['crossings'].round(5),hide_index=True,width='stretch')
    st.dataframe(a['fixed_points'].round(7),hide_index=True,width='stretch')
    st.dataframe(a['wins'].round(5),hide_index=True,width='stretch')

st.markdown('#### B. Horse training adjustment required to score 60%, 63% or 70%')
st.write('For each gait score (x-axis), the lines show the horse-level training value (y-axis) needed to have either '
         'a 50% chance (solid) or a 90% chance (dashed) of scoring **at least** the specified percentage. '
         'These condition on an individual horse’s training adjustment value; they do **not** integrate over '
         'the population distribution. Negative values indicate that below-average training detrimental to gait '
         'quality can be incurred **while still achieving performance objective**.')
st.image(a['images']['training_thresholds.png'],width='stretch')
with st.expander('Numerical training thresholds'):
    st.dataframe(a['thresholds'].round(5),hide_index=True,width='stretch')


# Add this block in pages/analysis.py after the population
# score distributions plot, before the final ZIP download button.
# Requires cross_test_thresholds.py in the project root.

from cross_test_thresholds import (
    calculate_thresholds,
    plot_thresholds_across_tests,
)

@st.cache_data(max_entries=10, ttl=3600, show_spinner=False)
def compute_all_test_thresholds(params: ModelParameters):
    return calculate_thresholds(params)


# st.markdown('#### C. Training required across all dressage tests')
# st.write(
#     'For each test, compare the horse-level training required '
#     'for gait scores 6, 7, and 8 to achieve a **90% probability** '
#     'of scoring at least 60% or 63%. Tests are ordered by '
#     'increasing level, beginning with Training Level Test 1.'
# )

# # Use the parameters saved by the most recent Run analysis.
# # This includes any user-specified advanced parameters.
# params_all_tests = ModelParameters(**a['settings'])

# with st.spinner('Calculating training thresholds for all tests…'):
#     all_test_thresholds = compute_all_test_thresholds(params_all_tests)

# for target in (60, 63):
#     st.markdown(f'##### Training needed to reach {target}%')

#     plot_bytes = plot_thresholds_across_tests(
#         all_test_thresholds, target
#     )
#     st.image(plot_bytes, width='stretch')

#     st.download_button(
#         f'Download {target}% plot (PNG)',
#         data=plot_bytes,
#         file_name=f'training_by_test_{target}pct.png',
#         mime='image/png',
#         key=f'analysis_all_tests_{target}'
#     )

# with st.expander('View training requirements for all tests'):
#     st.dataframe(
#         all_test_thresholds,
#         hide_index=True,
#         width='stretch'
#     )

#     st.download_button(
#         'Download all-test training requirements (CSV)',
#         data=all_test_thresholds.to_csv(index=False),
#         file_name='training_by_test.csv',
#         mime='text/csv'
#     )


st.markdown('#### C. Population total movement score distributions: How much do gait scores separate performance?')
st.write('The curves show the calculated probability at each attainable test score for each gait quality *g*. '
         'More overlap means horses with different gait qualities are more comparably evaluated under model assumptions '
         'of equal training distributions and rider impacts. Less overlap means individual horses in different '
         'gait-dependent distributions are perceived less comparably under this model.')
st.image(a['images']['population_distributions.png'],width='stretch')



st.download_button('Download numerical results, plots, and parameters (ZIP)',
                   data=downloadable_zip(a),file_name='Dressage_hierarchical_results.zip',
                   mime='application/zip',type='primary',width='stretch')
st.caption(f'Model {VERSION} · Exact numerical integration/convolution · '
           'Movement brilliance classifications are modeling assumptions · '
           'No collectives, penalties, judge panels, or freestyle scores used')
