# Dressage Score Sensitivity Explorer — hierarchical model

A three-page Streamlit application rebuilt from the December 25–26, 2026 **Dressage Score Notebook** analysis.

- **Analysis:** choose one of 23 dressage tests, optionally edit the statistical model in the Advanced parameters expander, and generate win-probability comparisons, 60/63/70 score thresholds (50% and 90% chance), and horse-population distributions.
- **Model & parameters:** full hierarchical mathematical specification, restrictions, interpretation of every parameter, methods, and model limitations.
- **Brilliance by test:** precomputed chart and CSV of the coefficient-weighted brilliance factor for every test. This page does **not** run a simulation or recalculate B.


## Usage on existing Streamlit Community Cloud

1. Navigate to https://nkmsqep98shwqvafztdt9v.streamlit.app/
2. On the Analysis page, choose desired test, set parameters and click **Run analysis** to verify the calibration.
3. The results with default parameters should show ~0.589 marks for a 50% chance of a gait-6 horse beating a gait-7 horse, and ~1.170 marks for gait 6 beating gait 8; training thresholds for a gait-6 horse should include ~0.444 marks for a 50% chance of reaching 63%.
4. Open the Model & parameters and Brilliance by test pages to learn about the model used in the analysis.

## Local development (optional)

```bash
python -m venv .venv
# On Windows: .venv\Scripts\activate
# On macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python -m unittest discover -s tests -v
streamlit run app.py
```

## Statistical definitions

The model uses for each horse one bounded symmetric Beta distributed **horse-level training** effect across all movements, mean-zero truncated/feasible Beta distributed **movement residuals**, independent bounded symmetric Beta distributed judging error, half-point awarded marks, and coefficient-weighted test scoring of movements only --- no collective remarks are used in the analysis.

The **win probability** is a conditional-pair computation: independently draw two horse-level training values from their population distributions, *condition on their difference* `d = t_lower - t_higher`, and integrate their strict win/tie/loss probabilities over the resulting pair distribution. The higher-gait horse is **not fixed at 0**. The win panel displays `d ∈ [0,1.5]` at default settings; comparisons g = 6 vs. 7 and g=7 vs. 8 are nearly coincide so only g = 6 vs. 7 is shown.

The **score threshold** conditions on one fixed horse-level training effect; it inverts `P(score ≥ T | gait, t_h)` for T = 60, 63, 70 and target probabilities 0.5 and 0.9. The **population distribution** averages fixed-training score distributions over the Beta horse-level population. These are distinct quantities. 

No Monte Carlo sampling is required because parametric distributions are assumed for the score model; the app evaluates movement probabilities with Gauss–Jacobi quadrature, uses exact weighted discrete convolution for total scores, and quadrature over the horse-level effect/pairs.

Default parameters and justifications: 
- `$z_0=6$`: A score of 6 is "satisfactory" per judging criteria.
-  `$\lambda=0.62$`: A half point increase in gait score correlates to a 3 pp test score improvement ([Data Driven Dressage]( https://datadrivendressage.substack.com/p/the-collective-marks-part-1-i-looked)). Note these data show test-level statistics rather than movement statistics.  
-   `$r=-0.14$`: Assume a slightly negative rider impact since the rider collective generally won't exceed the gait score.
-   `$x=2.5$`: The score adjustment from gait score in practice is generally not more than 2 points either direction.
-   `$\sigma_h=0.36$`: Standard deviation on horse training adjustment (population). Two standard deviations won't change movement scores more than 0.72 marks.
-   `$\sigma_m=0.25$`: Standard deviation on per movement horse training adjustments, conditioned on training adjustment (per horse). Two standard deviations won't change the score for an individual horse on an individual movement more than 0.5 marks.
-   `$\sigma_e=0.05$`: Standard deviation on residual noise/error can push scores over/under 0.5 mark thresholds and adds realizable variability due to factors not accounted for by other terms in the model.
-   
**Note:** The random variables in the model are mean 0 and are linear in random variables drawn from Beta distributions defined by the standard deviations above and appropriate support bounds. The complete models are described in pages/model.py 

**Limits:** This is an illustrative, assumption-driven scoring model, not a verified model of actual competition results. True distribution of training quality, rider skill, and raw gait quality are not directly measurable. This analysis hypothesizes a linear model based on scoring practices articulated by dressage judges (gait quality provides the base score, adjusted by basics, essence of the movement, and modifiers). We assume basics are primarily a function of horse training, and essence and modifiers are primarily functions of rider skill. Scores include numbered movements only: no collectives, penalties, freestyles, or multiple-judge scoring. The movement classification of "brilliance" vs. "non-brilliance" is not rigorously defined, but documentation will be added as soon as possible to justify the selected movements for "non-brilliance" (reinback, turn on the haunches, walk pirouette, free walk).

## Files

```
app.py                         # Entrypoint and multipage navigation
pages/analysis.py              # Inputs, analysis, plots, export
pages/model.py                 # Equation-level documentation
pages/brilliance.py            # Precomputed reference display
dressage_model.py              # Hierarchical probability engine
dressage_plots.py              # Plotting functions
data/test_definitions.json     # Snapshot of movement coefficients and classifications
data/brilliance_factors.csv    # B for each test, generated ONCE
data/brilliance_factors.png    # Static B chart, generated ONCE
data/Dressage_Tests.xlsx       # All dressage tests compiled (USEF, FEI)
tests/test_model.py            # Regression tests against last notebook
build_static_data_once.py      # Optional OFFLINE-only script; not imported in app
```

To update static definitions related to dressage tests, update the workbook at `data/Dressage_Tests.xlsx` in a separate working copy and run `python build_static_data_once.py` in an environment with `artifact_tool` installed. This updates the JSON and CSV snapshot; update the static chart separately. **The live application never invokes that script.**

## Verification

Seven automated tests cover probability normalization, 23 test definitions and brilliance weights, calibrated PSG score thresholds, conditional-pair win/tie probabilities from `Calibrated_Wins.csv`, 50%/90% crossings, influence of sigma_h, and invalid parameters. Numerical tests have been run locally. Streamlit itself is not installed in the artifact-building environment, so live browser UI testing must be completed when deployed.
