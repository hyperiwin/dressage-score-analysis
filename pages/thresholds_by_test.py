"""Across-test score targets at 90% probability, using the hierarchical model."""
from dataclasses import asdict
import json

import pandas as pd
import streamlit as st

from cross_test_thresholds import (
    TARGETS, calculate_thresholds, ordered_names, plot_thresholds_across_tests,
)
from dressage_model import ModelParameters


@st.cache_data(max_entries=10, ttl=3600, show_spinner=False)
def _run(params: ModelParameters) -> pd.DataFrame:
    return calculate_thresholds(params)


st.title('Training needed by dressage test')
st.write('Compare the horse-level training required for a **90% probability of scoring at '
         'least 60% or 63%**, across all dressage tests. Each plot includes gait '
         'scores **6, 7 and 8**. Tests follow the same approximate difficulty '
         'progression as the Brilliance by test page, starting with Training Level Test 1.')
st.caption('Numbered movements only · Fixed horse training · Illustrative hierarchical scoring model')

# Begin with the assumptions of the latest run on the Analysis page, when
# available. User inputs on THIS page remain independently editable.
saved = st.session_state.get('cross_test_threshold_params')
previous = st.session_state.get('last_analysis')
if saved is not None:
    defaults = saved
elif isinstance(previous, dict):
    defaults = previous.get('settings', asdict(ModelParameters()))
else:
    defaults = asdict(ModelParameters())

st.subheader('Model assumptions')
st.write('**Common baseline:** reference mark before gait, rider and training effects. '
         '**Gait sensitivity:** contribution of gait quality on brilliance-sensitive '
         'movements. **Rider contribution:** common mark adjustment. '
         '**Maximum absolute training:** bound on horse and combined movement training adjustments.')

with st.form('all_tests_threshold_form'):
    c1, c2 = st.columns(2)
    with c1:
        z0 = st.number_input('Common baseline z₀ (marks)',
                             min_value=0., max_value=10., value=float(defaults['z0']), step=.1)
        r = st.number_input('Rider contribution r (marks)',
                            min_value=-3., max_value=3., value=float(defaults['r']), step=.02)
    with c2:
        lam = st.number_input('Gait sensitivity λ',
                              min_value=0., max_value=2., value=float(defaults['lam']), step=.02)
        x = st.number_input('Maximum absolute training x (marks)',
                            min_value=.5, max_value=5., value=float(defaults['x']), step=.25)
    with st.expander('Advanced parameters', expanded=False):
        c3, c4 = st.columns(2)
        with c3:
            sigma_h = st.number_input(
                'Horse training SD σₕ (marks)', min_value=.01, max_value=2.,
                value=float(defaults['sigma_h']), step=.01,
                help='Relevant to population comparisons, but it does not affect these '
                     'fixed-training score thresholds.')
            sigma_m = st.number_input(
                'Movement residual SD σₘ (marks)', min_value=.01, max_value=2.,
                value=float(defaults['sigma_m']), step=.01,
                help='Controls the movement residual distribution conditional on horse training.')
        with c4:
            sigma_e = st.number_input(
                'Judging error SD σₑ (marks)', min_value=.005, max_value=.30,
                value=float(defaults['sigma_e']), step=.005, format='%.3f',
                help='Independent bounded judging error before half-mark rounding.')
        st.caption('σₕ is included for consistency with the Analysis page; '
                   'these calculations condition on a fixed training value, '
                   'so their thresholds do not depend on σₕ.')
    run = st.form_submit_button('Run all-test analysis', type='primary', use_container_width=True)

if run:
    params = ModelParameters(z0=z0, lam=lam, r=r, x=x,
                             sigma_h=sigma_h, sigma_m=sigma_m, sigma_e=sigma_e)
    try:
        params.validate()
        with st.spinner('Calculating 90% thresholds for each test and gait…'):
            results = _run(params)
        st.session_state['cross_test_threshold_params'] = asdict(params)
        st.session_state['cross_test_threshold_results'] = results
    except (ValueError, ArithmeticError, AssertionError, FloatingPointError) as exc:
        st.error(f'Across-test calculation failed: {exc}')
        st.stop()

if 'cross_test_threshold_results' not in st.session_state:
    st.info('Choose model assumptions and click **Run all-test analysis** to generate both plots.')
    st.stop()

results = st.session_state['cross_test_threshold_results']
active = st.session_state.get('cross_test_threshold_params', {})
st.divider()
st.subheader('Results — 90% probability of reaching each score')
st.caption('Values are the minimum horse-level training adjustment tₕ needed to reach '
           'the specified score with at least 90% probability. '
           'Negative values mean that below-neutral training is sufficient. '
           'An unavailable threshold is shown as a gap.')

for target in TARGETS:
    st.markdown(f'#### At least {int(target)}%')
    picture = plot_thresholds_across_tests(results, int(target))
    st.image(picture, width='stretch')
    st.download_button(f'Download {int(target)}% threshold plot (PNG)',
                       data=picture,
                       file_name=f'training_required_{int(target)}pct_90chance.png',
                       mime='image/png', key=f'plot_download_{int(target)}')

with st.expander('Numerical results and reproducibility information'):
    st.dataframe(results, hide_index=True, width='stretch')
    st.download_button('Download all training thresholds (CSV)',
                       data=results.to_csv(index=False).encode('utf-8'),
                       file_name='training_thresholds_all_tests_90pct.csv',
                       mime='text/csv')
    st.json({'parameter_values': active, 'test_order': ordered_names(),
             'thresholds': [int(t) for t in TARGETS],
             'required_probability': .9})
    st.download_button('Download analysis assumptions (JSON)',
                       data=json.dumps({'parameters': active, 'chance': .9,
                                        'targets': list(TARGETS),
                                        'test_order': ordered_names()}, indent=2),
                       file_name='all_tests_threshold_settings.json',
                       mime='application/json')

st.caption('FEI Intermediate and age-specific tests do not form a strict '
           'difficulty ordering. The scoring assumptions, movement classifications '
           'and coefficients are the same as on the Analysis page.')
