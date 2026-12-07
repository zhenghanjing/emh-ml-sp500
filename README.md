# Can Machine Learning Beat the Random Walk? Short-Horizon Predictability in S&P 500 Constituents

Zhenghan Jing & Yuzhou Pan — Final project.

The project tests whether linear, ensemble (Random Forest, LightGBM) and recurrent (LSTM) models can predict
next-day direction of point-in-time S&P 500 constituents (2016–2025) better than linear/ARIMA baselines, using
purged walk-forward cross-validation, Bayesian (TPE) hyper-parameter search and cost-aware backtests.

## Repository layout

```
src/
  build_dataset.py   point-in-time universe, 39 technical/risk features, labels  -> data/panel.parquet
  eda.py             ADF tests, fractional differencing, rank-IC analysis         -> figures/fig1, fig2, results/eda.json
  common.py          purged walk-forward splitter, preprocessing, metrics
  models.py          tune | lr | rf | lgbm | lstm | arima | ablation               -> results/oos_*.parquet, metrics_*.json
  backtest.py        decile long-short / long-only portfolios with costs           -> results/backtest*.json, figures/fig4
  report_figs.py     summary table, CV schematic, SHAP, per-year IC                -> results/summary_table.csv, figures/fig3
  run_all.sh, run_xs.sh   full pipeline for the two targets
notebooks/main.ipynb  walk-through of the experimental setup and results (reads results/)
report/               LaTeX source of the report
```

## Setup

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
mkdir -p data/raw
# price + membership data (public, ~240 MB), from github.com/Johnbrick123/sp500-data
curl -L -o data/raw/prices.parquet https://github.com/Johnbrick123/sp500-data/releases/download/data/prices.parquet
curl -L -o data/raw/membership_intervals.parquet https://github.com/Johnbrick123/sp500-data/releases/download/data/membership_intervals.parquet
```

## Reproduce

```bash
cd src
python build_dataset.py            # ~20 s
python eda.py                      # ~1.5 min
python models.py tune              # ~10 min  (Optuna TPE, inner folds 2016->2017, 2016-17->2018)
bash run_all.sh                    # raw-direction target: lr, lgbm, rf, arima, lstm, ablation, backtest
bash run_xs.sh                     # market-relative target (TARGET=xs): tuning, models, ablation, backtest
python report_figs.py && python gen_tables.py
cd ../report && xelatex main && xelatex main
```

Total runtime on a 2-core CPU machine is about 1.5 hours (ARIMA, LSTM and the random forest dominate). All random seeds are fixed (42).
`TARGET=dir` (default) labels a day as positive when the next-day log return is > 0; `TARGET=xs` labels it positive
when the next-day return beats the cross-sectional median.

## Headline results (out of sample, 2019-2025)

| | AUC dir | AUC xs | rank IC xs | LS gross SR | LS net SR (5 bp) |
|---|---|---|---|---|---|
| Logistic (L2) | 0.504 | 0.507 | 1.58% | 0.34 | -0.91 |
| ARIMA(1,0,1) | 0.505 | 0.507 | 1.51% | 1.25 | -1.66 |
| Random forest | 0.509 | 0.512 | 2.26% | 0.90 | -0.87 |
| LightGBM | 0.501 | 0.511 | 2.26% | 0.90 | -0.60 |
| LSTM | 0.512 | 0.510 | 1.97% | 0.81 | -0.40 |
| Ensemble, 5-day smoothed | - | - | - | 1.05 | 0.35 |
