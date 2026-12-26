# Dressage Score Stability Explorer — hierarchical model

A three-page Streamlit application rebuilt from the December 25–26, 2026 **Dressage Score Notebook** analysis.

- **Analysis:** choose one of 23 dressage tests, optionally edit the statistical model in the Advanced parameters expander, and generate win-probability comparisons, 60/63/70 score thresholds (50% and 90% chance), and horse-population distributions.
- **Model & parameters:** full hierarchical mathematical specification, restrictions, interpretation of every parameter, methods, and model limitations.
- **Brilliance by test:** precomputed chart and CSV of the coefficient-weighted brilliance factor for every test. This page does **not** run a simulation or recalculate B.

The previous manual-PMF model and the old independent-movement engine have been removed. The app **does not connect to Colab or Google Drive**.

## Publish on existing Streamlit Community Cloud

1. Download and extract the project ZIP archive.
2. In the existing GitHub `dressage-score-explorer` repository, replace root-level `app.py`, `dressage_model.py`, `dressage_plots.py`, and `requirements.txt`. Upload the new `pages/` and `data/` folders, plus the updated `tests/` and this README. Preserve directory paths.
3. You can delete the old `data/Dressage_Tests.xlsx` from the deployed repository; the new app uses `data/test_definitions.json` and static `data/brilliance_factors.csv` and `.png`, not the workbook.
4. In Streamlit Community Cloud, **Main file path = `app.py`**, branch = `main`, Python version = **3.12**. Existing deployments usually automatically redeploy after a push. If the app fails, consult **Manage app → Logs**.
5. On the Analysis page, choose **FEI Prix St Georges** and click **Run analysis** to verify the calibration. The results should show ~0.589 marks for a 50% chance of a gait-6 horse beating a gait-7 horse, and ~1.170 marks for gait 6 beating gait 8; training thresholds for a gait-6 horse should include ~0.444 marks for a 50% chance of reaching 63%.
6. Open the Model & parameters and Brilliance by test pages. Confirm 23 tests and B = 93.75% for Prix St Georges.

No new GitHub, Proton, or Colab account is needed. The app serves all calculations from Python and static JSON/CSV stored in the repository. No credentials or external APIs are used.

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

The model uses one bounded symmetric Beta **horse-level training** effect across all movements, mean-zero truncated/feasible Beta **movement residuals**, independent bounded symmetric Beta judging error, half-point awarded marks, and coefficient-weighted test scoring.

The **win probability** is a conditional-pair computation: independently draw two horse-level training values from their population distributions, *condition on their difference* `d = t_lower - t_higher`, and integrate their strict win/tie/loss probabilities over the resulting pair distribution. The higher-gait horse is **not fixed at 0**. The win panel displays `d ∈ [0,1.5]` at default settings; comparisons 6–7 and 7–8 nearly coincide.

The **score threshold** conditions on one fixed horse-level training effect; it inverts `P(score ≥ T | gait, t_h)` for T = 60, 63, 70 and target probabilities 0.5 and 0.9. The **population distribution** averages fixed-training score distributions over the Beta horse-level population. These are distinct quantities. 

No Monte Carlo sampling is required; the app evaluates movement probabilities with Gauss–Jacobi quadrature, uses exact weighted discrete convolution for total scores, and quadrature over the horse-level effect/pairs.

Default parameters: `z0=6`, `lam=.62`, `r=-.14`, `x=2.5`, `sigma_h=.36`, `sigma_m=.25`, `sigma_e=.05`; `tau_6=tau_7=tau_8=0` for population centers. The additional `a` adjustment is **not used**.

**Limits:** This is an illustrative, assumption-driven scoring model, not a verified model of actual competition results. Scores include numbered movements only; no collectives, penalties, freestyles, or multiple-judge scoring. The movement classification is not an empirical law.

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
tests/test_model.py            # Regression tests against last notebook
build_static_data_once.py      # Optional OFFLINE-only script; not imported in app
```

The reference workbook `Dressage_Tests.xlsx` is deliberately not included in the deployment ZIP to minimize unnecessary exposure of workbook metadata and to avoid runtime spreadsheet dependencies. If you later want to update the static definitions, place that workbook at `source_workbook/Dressage_Tests.xlsx` in a separate working copy and run `python build_static_data_once.py` in an environment with `artifact_tool` installed. This updates the JSON and CSV snapshot; update the static chart separately. **The live application never invokes that script.**

## Verification

Seven automated tests cover probability normalization, 23 test definitions and brilliance weights, calibrated PSG score thresholds, conditional-pair win/tie probabilities from `Calibrated_Wins.csv`, 50%/90% crossings, influence of sigma_h, and invalid parameters. Numerical tests have been run locally. Streamlit itself is not installed in the artifact-building environment, so live browser UI testing must be completed when deployed.
