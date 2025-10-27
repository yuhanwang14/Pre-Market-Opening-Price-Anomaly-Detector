# Pre-Market Opening Price Anomaly Detector


## Overview

Detects abnormal pre-market opening prices for a target stock ("ABC") by predicting its expected open using only information available before the open, and then flagging significant deviations as alerts. A benchmark index ("XYZ") is used as a leading signal. The core workflow is implemented in the notebook `open_price_alarm_backtest.ipynb` and produces an alerts file `open_price_alerts.csv` for the test period.

What it does:
- Builds a daily, pre-open predictive model of ABC’s overnight return using features available before the open (e.g., XYZ overnight return, prior returns, rolling volatilities)
- Uses a time-ordered train/test split to avoid look-ahead bias and performs hyperparameter tuning
- Calibrates an alert threshold from training residuals via either an n-sigma rule or a high-quantile cutoff
- Generates alerts on test days where the observed open deviates from the predicted open beyond the threshold


## Repository Layout

- `open_price_alarm_backtest.ipynb`: End-to-end workflow (data prep → features → model → threshold → diagnostics → export)
- `abc.csv`: Sample OHLC data for the target security
- `xyz.csv`: Sample OHLC data for the benchmark index
- `open_price_alerts.csv`: Alerts exported by the notebook (created after execution)
- `requirements.txt`: Python dependencies


## Requirements

- Python 3.10+
- Packages listed in `requirements.txt` (pandas, numpy, scikit-learn, matplotlib, seaborn, scipy, jupyter)


## Setup (Build the environment)

1) Create and activate a virtual environment
   - macOS/Linux: use your preferred `venv` or `conda`
2) Install dependencies from `requirements.txt`
3) Ensure `abc.csv` and `xyz.csv` are in the project root (same folder as the notebook)

Notes:
- The notebook prints the exact versions it was tested with near the top (Python, pandas, numpy, scikit-learn, matplotlib).
- If you use a different Python version, keep dependencies in a compatible range.

Quickstart with venv (recommended):

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

Alternative with conda:

```bash
conda create -n open-price-alarm python=3.11 -y
conda activate open-price-alarm
pip install -r requirements.txt
```


## How to Run

Interactive (recommended while exploring):
- Open the notebook `open_price_alarm_backtest.ipynb` in Jupyter and run all cells from top to bottom. This will produce `open_price_alerts.csv` and show diagnostics plots.

```bash
# from project root
jupyter lab
# or
jupyter notebook
```

Headless (non-interactive CLI):
- Execute the notebook from the command line using Jupyter’s nbconvert so you can reproduce results and generate outputs without opening a UI. The executed notebook and artifacts (including `open_price_alerts.csv`) will be created in place.

```bash
# from project root; executes in-place and writes open_price_alerts.csv
jupyter nbconvert --to notebook --execute --inplace open_price_alarm_backtest.ipynb

# or, save an executed copy as a new notebook
jupyter nbconvert --to notebook --execute open_price_alarm_backtest.ipynb \
  --output open_price_alarm_backtest_executed.ipynb

# optional: produce an HTML report
jupyter nbconvert --to html --execute open_price_alarm_backtest.ipynb \
  --output report.html
```

Outputs after a successful run:
- `open_price_alerts.csv`: A table of test-period days with predicted vs actual open, residuals, threshold, and a boolean alert flag
- Plots in the notebook: residual distribution and time series with threshold/alerts overlay


## Inputs and Data Contracts

Input CSVs: `abc.csv`, `xyz.csv`
- Required columns: `date, open, high, low, close`
- `date` must be parseable as a date; data should be daily and trading-calendar aligned
- Column names are lowercased by the notebook automatically
- The workflow performs inner-join alignment by date; non-overlapping trading days are dropped


## Features, Model, and Thresholding

Features (pre-open only):
- XYZ overnight return (benchmark opens first and is assumed observable before ABC opens)
- Prior day returns for ABC and XYZ
- Rolling volatility features for ABC computed strictly on lagged returns

Model:
- `HistGradientBoostingRegressor` with time-series cross-validation and early stopping
- Hyperparameter grid search over max depth, learning rate, and iterations

Train/Test split:
- Chronological split (default 75% train / 25% test) to prevent leakage

Threshold calibration:
- Based on training residuals only
- Method: either n-sigma (default 3σ) or quantile (e.g., 97.5th percentile of |residual|)

Alerts:
- A day is flagged if |residual| ≥ calibrated threshold


## Configuration Knobs (edit in the notebook)

- `TRAIN_FRACTION`: train/test split fraction (chronological)
- `THRESHOLD_METHOD`: "sigma" or "quantile"
- `SIGMA_MULTIPLIER`: k for the n-sigma rule (default 3.0)
- `QUANTILE`: quantile for the quantile method (e.g., 0.975)
- `RANDOM_STATE`: random seed for reproducibility


## Output Schema

`open_price_alerts.csv` columns:
- `Date`: trading date
- `actual_open`: ABC actual opening price
- `predicted_open`: ABC predicted opening price (derived from predicted overnight return)
- `residual`: (actual − predicted) in return space mapped back to price context
- `threshold`: scalar threshold used for the run
- `alert`: boolean flag whether the residual exceeded the threshold


## Results at a Glance (sample data)

- The sample notebook run trains on ~75% of the history and tests on the remaining ~25%
- Residuals show heavy tails, so realized alert rates can be higher than a Gaussian 3σ baseline
- The notebook exports the alerts and renders diagnostics to help refine thresholding


## Limitations and Next Steps

Known limitations:
- Static thresholds may not adapt to changing volatility regimes
- Limited feature set avoids future leakage but may miss context (events, sentiment, microstructure)

Potential improvements:
- Dynamic thresholding tied to realized volatility and model calibration drift
- Add pre-market indicators (auction imbalance, futures), market microstructure, and event features (earnings/macros)
- Consider simple ensembles (GBM + linear + RF) and periodic recalibration
- Build a lightweight batch job that executes headless daily and distributes alerts (email/dashboard)


## Attribution

Parts of the implementation and documentation were assisted by AI tooling (Cursor + ChatGPT) and then reviewed and validated by the author.

