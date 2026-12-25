# Dressage Score Sensitivity Explorer

Streamlit interface for the model-based evaluation of gaits impact on test score.

## Model

- Numbered movements only; no collectives, judge panels, or deductions.
- Movement marks are assumed conditionally independent given gait quality and training.
- Assumed scoring model for $j$th movement by horse $h$:  
$Z_{hj} = z_0 + c_j(g-z_0) + r + t_h + t_{hj} + \varepsilon_j$ 
where 
  - $z_0$ is a base score,
  - $c_j$ is 1 or 0 depending on whether the movement is considered a "brilliance" movement or not (i.e. gait quality is the base score),
  - $g$ is the gait score for the horse,
  - $r$ is the impact of the rider (assumed constant),
  - $t_h$ is the base training quality for the horse and
  - $t_{hj}$ is deviation from the base for the specific movement, and
  - $\varepsilon_j$ is a small noise/error term.
- Per horse per movement score: $S_{hj} = \frac{1}{2} round(2*clip(Z_{hj},0,10))$
- Model parameters: $z_0$, $g$, $r$, and parameters associated with the models for the random variables (described below)
- Random variables: $t_h$, $t_{hj}$, $\varepsilon_j$, described below
- Beta distributions: 
- Weighted score distributions come from exact discrete convolution; this is analytic, **not Monte Carlo**.
- Solve for training adjustments using Brent's method [REF] to make the expected test scores equal.
- This is an illustrative, unvalidated sensitivity model; it is not an official dressage scoring tool.

The `Brilliance` classification and coefficients in `data/Dressage_Tests.xlsx` are explicit modeling choices. The input file's provenance, permitted redistribution and version should be checked and updated as needed to align with current tests and judging practices.

## Launch locally

Use Python 3.12 (or another current Python supported by Streamlit). In a terminal:

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS/Linux:
# source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Open the local URL shown in the terminal (usually `http://localhost:8501`).

## Deploy on Streamlit Community Cloud

1. Put the contents of this folder at the root of a GitHub repository.
2. Log into https://share.streamlit.io and connect your GitHub account.
3. Choose **Create app → Yup, I have an app**.
4. Select the repository, branch `main`, and entrypoint `app.py`.
5. Choose Python 3.12 and click **Deploy**.
6. In **Settings → Sharing**, choose public or private visibility.
7. Test on a separate browser/device. Changes committed to `main` redeploy automatically.

If you want a public website with a private source repo, use Streamlit's private GitHub repository permissions and set the app's visibility to public. Consult current Streamlit Community Cloud limits.

## Reproducing the reference calculations

Keep the Colab notebook separately as a validation reference. The migrated numerical functions in `dressage_model.py` were extracted from `Dressage_Drive_Sweep.ipynb` without changing the underlying probability formulas; compare means, variances, parity gaps and probability vectors before extending the public model.

Each download ZIP contains scenario settings, workbook SHA-256 fingerprint, CSVs, and PNG plots. No user's data or settings are saved permanently by the app itself.

## Limitations

The added **Training offsets** plot sets `tau = tau_reference + delta` within each gait. It is not a training gap between gaits. The **Parity by test** tab computes equal-mean training gaps across the 23 test sheets on demand. Future work: parameterize training-gap distributions from other notebooks.
