#!/bin/bash
# Market-relative target (TARGET=xs). Run after run_all.sh (reuses ARIMA forecasts and RF hyper-parameters).
set -e
export TARGET=xs
TUNE=lr,lgbm python models.py tune > ../results/log_tune_xs.txt 2>&1
for m in lgbm lr rf lstm ablation; do python models.py $m > ../results/log_${m}_xs.txt 2>&1; done
python backtest.py > ../results/log_backtest_xs.txt 2>&1
