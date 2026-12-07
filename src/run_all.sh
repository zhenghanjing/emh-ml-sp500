#!/bin/bash
# Raw-direction target (TARGET=dir). Run `python models.py tune` first.
set -e
for m in lr lgbm rf arima lstm ablation; do python models.py $m > ../results/log_$m.txt 2>&1; done
python backtest.py > ../results/log_backtest.txt 2>&1
