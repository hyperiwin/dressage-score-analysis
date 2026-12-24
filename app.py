"""Dressage Score Stability Explorer — entrypoint for Streamlit Community Cloud."""
import hashlib
import json
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
import pandas as pd
import streamlit as st

from dressage_model import DEFAULT_MANUAL_PMFS, run_analysis
from dressage_plots import plot_distributions, plot_sweep, plot_training_offsets, plot_parity_by_test

st.set_page_config(page_title="Dressage Score Stability Explorer", page_icon="🐎", layout="wide")
ROOT = Path(__file__).resolve().parent
BOOK = ROOT / "data" / "Dressage_Tests.xlsx"
MODEL_VERSION = "0.1.0"


@st.cache_data(show_spinner=False)
def test_names() -> list[str]:
    if not BOOK.exists():
        raise FileNotFoundError(f"Missing workbook: {BOOK}")
    return [name for name in pd.ExcelFile(BOOK).sheet_names if name.startswith(("USEF ", "FEI "))]


@st.cache_data(max_entries=8, show_spinner=False, ttl=3600)
def compute(test: str, model: str, z_0: float, r: float,
            gait_sensitivity: float, x: float, reference_tau: float,
            grid_step: float, kappa: float, error_sd: float,
            manual_json: str) -> dict:
    return run_analysis(
        test=test, book=BOOK, model=model, z_0=z_0, r=r,
        gait_sensitivity=gait_sensitivity, x=x, reference_tau=reference_tau,
        grid_step=grid_step, kappa=kappa, error_sd=error_sd,
        manual_pmfs=json.loads(manual_json),
    )



@st.cache_data(max_entries=4, show_spinner=False, ttl=3600)
def compute_parity(test_set: tuple[str, ...], model: str, z_0: float, r: float,
                   gait_sensitivity: float, x: float, reference_tau: float,
                   grid_step: float, kappa: float, error_sd: float,
                   manual_json: str) -> pd.DataFrame:
    manual_pmfs = json.loads(manual_json)
    rows = [run_analysis(test=name, book=BOOK, model=model, z_0=z_0, r=r,
             gait_sensitivity=gait_sensitivity, x=x, reference_tau=reference_tau,
             grid_step=grid_step, kappa=kappa, error_sd=error_sd,
             manual_pmfs=manual_pmfs, parity_only=True) for name in test_set]
    return pd.DataFrame(rows)


def make_bundle(a: dict, plots: dict[str, bytes], parity=None) -> bytes:
    settings = dict(a["settings"])
    settings["model_version"] = MODEL_VERSION
    settings["test_workbook_sha256"] = hashlib.sha256(BOOK.read_bytes()).hexdigest()
    output = BytesIO()
    with ZipFile(output, "w", ZIP_DEFLATED) as bundle:
        for filename, frame in [
            ("selected_test.csv", a["sheet"]),
            ("sweep.csv", a["results"]),
            ("limits.csv", a["limits"]),
            ("matched_distributions.csv", a["curves"]),
            ("neutral_distributions.csv", a["neutral"]),
        ]:
            bundle.writestr(filename, frame.to_csv(index=filename=="selected_test.csv"))
        bundle.writestr("scenario.json", json.dumps(settings, indent=2, allow_nan=False))
        if parity is not None:
            bundle.writestr("parity_by_test.csv", parity.to_csv(index=False))
            bundle.writestr("parity_by_test.png", plot_parity_by_test(parity))
        for filename, data in plots.items():
            bundle.writestr(filename, data)
        bundle.writestr(
            "README.txt",
            "Dressage Score Stability Explorer — reproducible scenario bundle\n"
            "This is an illustrative statistical model, not an official dressage score prediction.\n"
            "Plots and CSVs cover numbered movements only: no collectives, deductions, or judge panels.\n"
            "Probabilities are computed by integration/convolution, not Monte Carlo sampling.\n"
            "scenario.json contains model settings, version and SHA-256 of input workbook.\n"
        )
    return output.getvalue()


st.title("🐎 Dressage Score Stability Explorer")
st.write(
    "Explore how gait quality, training, and scoring assumptions change distributions "
    "of dressage test results. Choose a test and run the analysis — no Python knowledge required."
)
st.caption(
    "Experimental model • Independent movement scores • Numbered movements only • "
    "Excludes collectives, deductions and judge panels • Not a prediction of official results"
)

names = test_names()
if not names:
    st.error("No USEF or FEI tests were found in the workbook.")
    st.stop()

with st.form("scenario"):
    st.subheader("1 · Choose a scenario")
    c1, c2 = st.columns(2)
    with c1:
        default_test = "FEI Prix St Georges" if "FEI Prix St Georges" in names else names[0]
        test = st.selectbox("Dressage test", names, index=names.index(default_test))
        model = st.selectbox("Movement mark model", ["Beta", "Manual PMFs"])
        reference_tau = st.number_input("Reference training τ₆", value=0.0, min_value=-2.0,
                                        max_value=2.0, step=0.1, format="%.2f")
    with c2:
        z_0 = st.number_input("Common baseline z₀", min_value=0.0, max_value=10.0,
                              value=6.0, step=0.1, format="%.2f",
                              disabled=(model == "Manual PMFs"))
        r = st.number_input("Rider contribution r", value=0.2, step=0.1,
                            format="%.2f", disabled=(model == "Manual PMFs"))
        gait_sensitivity = st.number_input("Gait sensitivity λ", value=0.5,
                                           step=0.1, format="%.2f",
                                           disabled=(model == "Manual PMFs"))

    c3, c4 = st.columns(2)
    with c3:
        x = st.number_input("Maximum training adjustment |τ|", min_value=0.0,
                            max_value=10.0, value=2.0, step=0.25, format="%.2f")
    with c4:
        grid_step = st.selectbox("Sweep resolution (smaller = slower)",
                                 options=[0.1, 0.05, 0.02, 0.01], index=1,
                                 format_func=lambda v: f"{v:.2f} marks")

    with st.expander("Advanced parameters and manual probability inputs"):
        c5, c6 = st.columns(2)
        with c5:
            kappa = st.number_input("Beta concentration κ", value=60.0, min_value=0.1,
                                    max_value=10000.0, step=5.0,
                                    disabled=(model == "Manual PMFs"))
        with c6:
            error_sd = st.number_input("Judging error standard deviation", value=0.05,
                                       min_value=0.001, max_value=0.499, step=0.01,
                                       format="%.3f", disabled=(model == "Manual PMFs"))
        st.write("For **Manual PMFs**, edit 21 probabilities in each column. Each column must sum to 1.")
        default_table = pd.DataFrame({
            "Mark": np.arange(0, 10.5, .5),
            **{key: DEFAULT_MANUAL_PMFS[key] for key in ("p6", "p7", "p8", "p_N")},
        })
        edited = st.data_editor(default_table, hide_index=True, disabled=["Mark"],
                                num_rows="fixed", key="manual_editor",
                                column_config={
                                    "Mark": st.column_config.NumberColumn(format="%.1f"),
                                    **{key: st.column_config.NumberColumn(format="%.4f", min_value=0., max_value=1.)
                                       for key in ("p6", "p7", "p8", "p_N")},
                                })
        st.caption("p6/p7/p8 = brilliance movements; p_N = other numbered movements. "
                   "Manual mode replaces the Beta baseline/rider/gait assumptions.")

    submitted = st.form_submit_button("Run analysis", type="primary", use_container_width=True)

if submitted:
    try:
        manual = {key: edited[key].astype(float).tolist() for key in ("p6", "p7", "p8", "p_N")}
        with st.spinner("Calculating exact score distributions and matched means…"):
            result = compute(test, model, z_0, r, gait_sensitivity, x,
                             reference_tau, grid_step, kappa, error_sd,
                             json.dumps(manual, sort_keys=True))
        st.session_state["analysis_result"] = result
        st.session_state["analysis_params"] = (
            test, model, z_0, r, gait_sensitivity, x, reference_tau,
            grid_step, kappa, error_sd, json.dumps(manual, sort_keys=True)
        )
        st.session_state.pop("parity_result", None)
    except (ValueError, AssertionError, FileNotFoundError, KeyError, TypeError) as exc:
        st.error(f"Analysis could not be completed: {exc}")
        st.stop()

if "analysis_result" not in st.session_state:
    st.info("Choose your assumptions and click **Run analysis** to generate the plots.")
    st.stop()

a = st.session_state["analysis_result"]
settings = a["settings"]
st.divider()
st.subheader("2 · Results")
if settings["requested_reference_tau"] != settings["reference_tau"]:
    st.warning(f"Requested τ₆ was outside the feasible interval; using τ₆ = {settings['reference_tau']:.3f}.")

m1, m2, m3, m4 = st.columns(4)
m1.metric("Test movements", f"{settings['movements']}")
m2.metric("Total coefficient weight", f"{settings['total_weight']}")
m3.metric("Weighted brilliance share B", f"{settings['B']:.1%}")
m4.metric("Reference τ₆", f"{settings['reference_tau']:.3f}")

with st.spinner("Drawing charts…"):
    plots = {
        "sweep.png": plot_sweep(a),
        "distributions.png": plot_distributions(a),
        "training_offsets.png": plot_training_offsets(a),
    }

# Notebook plots first; extra training-offset plot uses the requested 0–0.8 grid.
t1, t2, t3, t4, t5 = st.tabs([
    "Distributions", "Sensitivity sweep", "Training offsets", "Parity by test", "Data and downloads"
])
with t1:
    st.image(plots["distributions.png"], width="stretch")
    st.caption("Left: equal neutral training. Right: the training values required "
               "for gait scores 6, 7 and 8 to achieve the same expected test score.")
with t2:
    st.image(plots["sweep.png"], width="stretch")
    st.caption("Exact-distribution metrics and the training adjustment necessary to match "
               "the mean result of gait 6 at each reference training setting.")
with t3:
    st.image(plots["training_offsets.png"], width="stretch")
    st.caption("Each panel holds gait quality fixed and sets τ = τ_reference + Δτ for "
               "Δτ ∈ {0, 0.2, 0.4, 0.6, 0.8}. Infeasible curves are omitted. "
               "These are within-gait training offsets, not parity gaps across gaits.")
with t4:
    st.write("Compare how much more training a gait-6 horse needs to match the "
             "expected score of a gait-7 or gait-8 horse on each test. "
             "This uses the current model assumptions and each test's coefficients.")
    if st.button("Calculate parity across all tests", key="parity_button"):
        try:
            _, model_parity, z_parity, r_parity, lam_parity, x_parity, tau_parity, step_parity, k_parity, err_parity, manual_parity = st.session_state["analysis_params"]
            with st.spinner("Solving equal-mean parity for each test…"):
                st.session_state["parity_result"] = compute_parity(
                    tuple(names), model_parity, z_parity, r_parity,
                    lam_parity, x_parity, tau_parity, step_parity, k_parity,
                    err_parity, manual_parity
                )
        except (ValueError, AssertionError, FileNotFoundError) as exc:
            st.error(f"Could not compute parity: {exc}")
    if "parity_result" in st.session_state:
        parity = st.session_state["parity_result"]
        st.image(plot_parity_by_test(parity), width="stretch")
        st.dataframe(parity.round(5), hide_index=True, use_container_width=True)
        st.caption("Tests follow the workbook sequence; FEI test difficulty is not necessarily "
                   "strictly ordered by this list. Blank values mean no feasible equal-score match.")

with t5:
    st.write("**Matched-mean comparison at the selected reference training**")
    st.dataframe(a["detail"].round(6), hide_index=True, use_container_width=True)
    st.write("**Feasible training intervals**")
    st.dataframe(a["limits"].round(6), hide_index=True, use_container_width=True)
    with st.expander("View selected test's movement classifications"):
        st.dataframe(a["sheet"], use_container_width=True)

    st.download_button("Download CSVs, settings and plots (ZIP)",
                       make_bundle(a, plots, st.session_state.get("parity_result")),
                       file_name="Dressage_results.zip",
                       mime="application/zip", type="primary")

st.caption(f"Model v{MODEL_VERSION}. Source sheet classifications are assumptions and "
           "should be reviewed before making scientific claims.")
