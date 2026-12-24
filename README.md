# Dressage Score Stability Explorer

Streamlit interface for the selected `Dressage_Drive_Sweep.ipynb` research model.

## Model

- Numbered movements only; no collectives, judge panels, or deductions.
- Movement marks are conditionally independent given gait quality and training.
- Beta model: integrate the distribution of training and scoring noise at half-mark boundaries.
- Manual model: apply an exponential tilt to user-supplied half-mark probability vectors.
- Weighted score distributions come from exact discrete convolution; this is **not Monte Carlo**.
- Solve for training adjustments using Brent's method to make the expected test scores equal.
- This is an illustrative, unvalidated sensitivity model; it is not an official dressage scoring tool.

The `Brilliance` classification and coefficients in `data/Dressage_Tests.xlsx` are explicit modeling choices. The input file's provenance, permitted redistribution and version should be checked before publishing.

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
