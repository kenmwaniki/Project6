# Mpox Time‑Series Forecasting — Quick README

A small Jupyter notebook to forecast **monthly Mpox cases in DRC** and compare classic time‑series models.

## What it does
- Loads/aggregates monthly cases (MS frequency)
- Tries **ARIMA**, **SARIMA**, **ETS/Holt‑Winters**, and optional **SARIMAX** (with neighbour lags)
- Holds out the **last 6 months** for evaluation and prints **MAE / RMSE / sMAPE**
- Plots train/test and forecasts with confidence intervals

## Data needed
A table with at least:
- `country`, `month` (YYYY‑MM or date), `cases` (and optional `deaths`)
- The notebook builds a DRC monthly series with `asfreq('MS')`

## How to run
1) Install basics (one‑time):
```bash
pip install numpy pandas matplotlib plotly scikit-learn statsmodels tqdm
```
2) Open the notebook and run cells top‑to‑bottom:
   - **Setup** (imports + helpers)
   - **Data prep** (build monthly DRC series; optional neighbour spillover)
   - **Models** (run ARIMA first; try SARIMA/ETS/SARIMAX if needed)

## Choose target (raw vs 3‑month rolling)
- **Raw monthly (recommended for fair comparison):**
```python
y = drc_m['cases'].asfreq('MS').astype(float)
```
- **Smoothed (easier target, not apples‑to‑apples):**
```python
y = drc_m['cases'].rolling(3, min_periods=1).mean().dropna().astype(float)
```

## Quick results (from your runs)
- **ARIMA(2,1,0)** on raw monthly: **MAE≈151.5**, **RMSE≈173.7** (best overall)
- **SARIMA** (s=12) on raw monthly: MAE≈258.0, RMSE≈321.7
- **ETS/Holt‑Winters** on raw monthly: MAE≈327.3, RMSE≈444.9
- **ETS on 3‑mo rolling target**: MAE≈232.4, RMSE≈255.6 (not directly comparable)

## Tips
- Monthly seasonality ⇒ use `s=12` for SARIMA/ETS.
- Multiplicative ETS needs **>0** values; otherwise use additive or `log1p`.

- Reproducibility: `np.random.seed(42)` and `random.seed(42)`.



