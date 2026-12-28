"""Scientific documentation of the model and parameter effects."""
import pandas as pd
import streamlit as st

st.title('Hierarchical model & parameter definitions')
st.write('This page describes the model used in the analytics pages. \n\n'
         '**Assumptions**: Judges use the per-movement scoring heuristic score = gait quality (Q) + basics adjustment (B) + essence adjustment (E) + modifiers adjustment (M), '
         'where Q accounts for fundamental correctness of the gaits in non-brilliance movements (reinback, turn on haunches, walk pirouette, free walk), and '
         'additional gait qualities described in the movement criteria otherwise. We assume Q is scored first as a general impression and makes up the bulk of the score in the [0,10] range.'
         'The adjustments B, E, and M may be positive or negative, and as a heuristic, generally do not aggregate to an adjustment of more than 3-4 points up or down. '
         'We assume B is primarily influenced by training, and E and M are primarily influenced by rider skill and effectiveness. While B, E, and M may each be influenced '
         'nonlinearly by training quality and rider skill and effectiveness, we do not model these nonlinearities and instead model the **perceived impact on B, E, and M** '
         'as linear adjustments.  '
         '\n\n '
         '**Notes**: The training model is hierarchical and makes a distinction between a persistent '
         '**individual training effect** (horse-level random variable t_h for "training quality") added to every movement and independent **movement execution effects** (horse-conditional movement-level random variable t_hj). '
         'The distinction is essential in any future applications attempting to make inferences about model values from observed scores: movement scores from the same horse are independent conditional on the individual training quality, but marginally dependent through this shared variable. '
         'In practice, this means that among horses with equivalent gaits and riders, a horse with higher score for one movement is more likely to receive a high score for another movement. '
         'The "movement execution effect" t_hj provides the independent random variability due to maturity of the training of the particular movement relative to others in the test.')

st.subheader('1 · Terms and model equation')
st.latex(r'\mathrm{Gait,\; rider,\; and\; individual\; training\; model:}\; A_{hj}=z_0+\lambda c_j(g_h-z_0)+r+t_h')
st.latex(r'\mathrm{Movement\; variability\; model:}\; Z_{hj}=A_{hj}+t_{hj}+\varepsilon_{hj}')
st.latex(r'\mathrm{Movement\; score\; calculation:}\; M_{hj}=\tfrac12\operatorname{round}\!\left(2\,\operatorname{clip}(Z_{hj},0,10)\right)')
st.latex(r'\mathrm{Total\; weighted\; movement\; percentage:}\; P_h=\frac{10}{W}\sum_j w_j M_{hj},\qquad W=\sum_j w_j')
# st.write('A horse has a gait-quality value **g**, one horse training effect **tₕ**, and '
#          'a score for each numbered test movement **j**. Each movement has a coefficient '
#          '**wⱼ** and brilliance indicator **cⱼ ∈ {0,1}**. The awarded half-mark is **Mₕⱼ**; '
#          '**Pₕ** is the total percentage from numbered movements only.')

items=[
('z₀','6.00','Common baseline mark for gait fundamentals, before assessing brilliance','Changing z₀ shifts every movement score and also the reference used by the scaled gait term.'),
('g_h','6, 7, 8','Horse gait quality','Cannot be changed by user. Analysis page evaluates g_h=6, 7, 8'),
('λ','0.62','Gait-quality weighting on brilliance-sensitive movements','An extra gait point over z₀ contributes λ marks to every score with cⱼ = 1. No such contribution when cⱼ = 0.'),
('r','−0.14','Common rider contribution adjusting every movement score','Changing r shifts every movement score. This may be negative to simulate skill and effectiveness faults. Set to 0 for a "neutral" rider.'),
('c_j','0,1','Brilliance indicator','Cannot be changed by user. Values are 0 or 1, but emprically almost always 1. See Brilliance page for comprehensive evaluation.'),
('t_h','0','Individual training quality adjustment','Randomly selected per horse based on model specified by x and σₕ. Increasing x or σₕ increases the range of values seen for t_h. Expected value is 0.'),
('t_hj','0','Movement training quality adjustment conditioned on individual training quality','Randomly selected per horse and movement based on model specified by t_h, x, and σₘ.'),
('epsilon_hj','0','Noise term simulating random effects/variability in judging.','Randomly selected per horse and movement based on σₑ.'),
('w_j','1,2','Movement coefficient.','Determined by movement within a test. '),
]
st.dataframe(pd.DataFrame(items,columns=['Symbol','Default/Expected Values','Interpretation','Effects']),hide_index=True,width='stretch')

st.subheader('2 · Distributional Model Parameter definitions')
items=[
('x','2.50','Training support bound (marks)','Horse training tₕ lies within ±x, and the combined horse/movement training adjustment also stays in ±x.'),
('σₕ','0.36','SD of horse-level training across the population','Changes population distributions and win comparisons averaged over pairs at a fixed training gap d.'),
('σₘ','0.25','Nominal SD setting of movement residual variation','Determines the Beta concentration; truncation changes the realized conditional variance.'),
('σₑ','0.05','SD of independent judging variation before rounding','Error is bounded to ±0.5 by construction.'),
('d','0–1.5','Training advantage on the analysis results gait matchup x-axis','The training difference d = tₕ,lower − tₕ,higher is fixed; the pair is averaged over the conditional population distribution.'),
('B','Depends on test','Coefficient-weighted fraction of brilliance-sensitive movements','Fixed for each test; see the Brilliance by Test page.'),
]
st.dataframe(pd.DataFrame(items,columns=['Symbol','Default','Interpretation','Effect']),hide_index=True,width='stretch')


st.subheader('3 · Horse-level training distribution')
st.latex(r'U_h\sim\operatorname{Beta}(\kappa_h/2,\kappa_h/2),\qquad t_h=2xU_h-x')
st.latex(r'\kappa_h=\frac{x^2}{\sigma_h^2}-1,\qquad E[t_h]=0,\quad\operatorname{SD}(t_h)=\sigma_h')
st.write('This symmetric bounded Beta distribution describes variation across horses within a '
         'gait group. One draw of tₕ applies to the entire test performed by that horse, '
         'not a fresh draw per movement.')

st.subheader('4 · Movement-to-Movement Training Residual')
st.latex(r'L_{hj}=\max(-x-t_h,-A_{hj}),\qquad H_{hj}=\min(x-t_h,10-A_{hj})')
st.latex(r'\mu_{hj}=\frac{-L_{hj}}{H_{hj}-L_{hj}},\qquad \kappa_m=\frac{x^2}{\sigma_m^2}-1')
st.latex(r'V_{hj}\sim\operatorname{Beta}(\kappa_m\mu_{hj},\kappa_m(1-\mu_{hj}))')
st.latex(r't_{hj}=L_{hj}+(H_{hj}-L_{hj})V_{hj},\qquad E[t_{hj}\mid t_h,g_h,c_j]=0')
st.write('These formulas apply when 0 < Aₕⱼ < 10 and there is a nondegenerate feasible interval. '
         'The residual is constrained both by the total training bound and the requirement '
         'that the pre-error movement score remains in [0,10]. At a degenerate endpoint, '
         'the residual is zero. When Aₕⱼ is already outside [0,10], the residual is omitted, '
         'but judging error, clipping, and half-mark rounding still apply.')

st.subheader('5 · Judging Variability and Awarded Marks')
st.latex(r'Q_{hj}\sim\operatorname{Beta}(q,q),\qquad \varepsilon_{hj}=Q_{hj}-\tfrac12')
st.latex(r'q=\frac{1}{8\sigma_\varepsilon^2}-\frac12')
st.write('Judging error is independent of the horse training and movement residuals and '
         'is always drawn. Each movement is clipped to the 0–10 mark range and rounded '
         'to the nearest 0.5 mark.')

st.subheader('6 · Expected Movement Percentage for Individual Horse with Specified t_h')
st.latex(r'\mathrm{Provisional\; weighted\; movement\; percentage:}\; P_h^*=\frac{10}{W}\sum_j w_j Z_{hj},\qquad W=\sum_j w_j')
st.latex(r'\mathrm{Once\; the\; individual\; training\; is\; specified,\; A_{hj}\; is\; constant:}\; P_h^*=10(z_0+r+t_h)+10B\lambda(g_h-z_0)+\bar{\eta}_h')
st.latex(r'\mathrm{Bias\; due\; to\; movement\; training\; and\; judging\; variability\; aligning\; with\; larger\;coefficients:}\; \bar{\eta}_h=\frac{10}{W}\sum_j w_j({t}_{hj}+{\varepsilon}_{hj})')
st.latex(r'\mathrm{Comparing\; populations\; with\; fixed\; gait\; and\; training\; quality:}\; E[\Delta P_h^*]=10(\Delta t_h+B\lambda\Delta g_h)')
st.write('The comparison shows aggregate "gait inflation" of severity λ for a test with brilliance factor B requires a '
         'training compensation of λB for every point of deficit in gait quality a horse has vs. competitors.')

st.subheader('7 · Definition of Analysis Results')
st.markdown('''**Win probability.** For lower gait *g* versus higher gait *g′* at advantage *d*,
we condition the two independent population horse-training draws on their difference *d*:''')
st.latex(r'\Pr(P_{g,\,t_{\ell}}>P_{g\prime,\,t_{h}}\mid t_{\ell}-t_{h}=d)')
st.latex(r'f(t_{h}\mid d)\propto f_h(t_{h})\,f_h(t_{h}+d)')
st.write('The pair is averaged under the conditional horse-training distribution, so σₕ affects the winning curve. Ties are not counted as wins. Comparisons are shown for 6 vs 7, 7 vs 8, and 6 vs 8; '
         'the plot focuses on the training advantage range near their win-probability transitions.')
st.markdown('**Score threshold.** For a gait value *g*, score target *T* and desired chance *p*:')
st.latex(r't^*(g,T,p)=\inf\{t\in[-x,x]:\Pr(P_{g,t}\ge T)\ge p\}')
st.write('The app shows target scores 60%, 63%, and 70% for probabilities 50% and 90% '
         'over gait values 6, 6.5, 7, 7.5 and 8.')
st.markdown('**Population distribution.** The final chart integrates the conditional test-score '
            'distribution over the bounded horse-level training distribution. '
            'The win-probability chart also depends on σₕ through conditional pairing.')

st.subheader('8 · Numerical method and scope')
st.write('Movement half-mark probabilities are computed with Gauss–Jacobi numerical quadrature '
         'over the Beta judging error and closed-form Beta cumulative distributions for the '
         'movement residual. The weighted movement mark distributions are convolved to '
         'obtain a whole-test distribution. Horse-population plots integrate over the horse '
         'training distribution by quadrature. The results are deterministic, not finite-sample '
         'Monte Carlo estimates.')
st.warning('This is an **illustrative sensitivity model**, calibrated to explore scoring '
           'assumptions, not an empirically validated prediction of a particular competition. '
           'It omits collectives, penalties, multiple judges, freestyles, and additional '
           'correlations beyond the shared horse training effect. The brilliance classification '
           'and every coefficient are assumed inputs, not measured universal facts.')
