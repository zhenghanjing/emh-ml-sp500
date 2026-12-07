"""Shared utilities: purged walk-forward splitter, preprocessing, metrics."""
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics import roc_auc_score, accuracy_score, log_loss

ROOT = Path(__file__).resolve().parents[1]
DATA, RES, FIG = ROOT / "data", ROOT / "results", ROOT / "figures"
SEED = 42
TEST_YEARS = list(range(2019, 2026))      # 7 out-of-sample years
HORIZON = 1                               # label looks 1 trading day ahead
EMBARGO = 10                              # extra trading days dropped between train and test
NON_FEATURES = ("date", "ticker", "ret_fwd", "y")


def load_panel(target="dir"):
    """target='dir': y = 1{r_{t+1} > 0} (raw direction, as in the proposal)
       target='xs' : y = 1{r_{t+1} > cross-sectional median of r_{t+1}} (market-relative direction,
                     as in Krauss et al. 2017 / Fischer & Krauss 2018)."""
    p = pd.read_parquet(DATA / "panel.parquet")
    feats = [c for c in p.columns if c not in NON_FEATURES]
    if target == "xs":
        med = p.groupby("date")["ret_fwd"].transform("median")
        p["y"] = (p["ret_fwd"] > med).astype(np.int8)
    return p, feats


def purged_walk_forward(dates: pd.Series, test_years=TEST_YEARS, horizon=HORIZON, embargo=EMBARGO):
    """Purged group time-series CV (groups = trading days), expanding window.

    For test year Y, the training set contains every trading day strictly before the first test day,
    minus the last (horizon + embargo) trading days: their labels (or serially-correlated features)
    overlap the test period. Yields (year, train_mask, test_mask)."""
    udates = np.sort(dates.unique())
    for y in test_years:
        test_days = udates[(udates >= np.datetime64(f"{y}-01-01")) & (udates <= np.datetime64(f"{y}-12-31"))]
        first = np.searchsorted(udates, test_days[0])
        cutoff = udates[first - horizon - embargo]           # last allowed training day (exclusive)
        train_mask = (dates < cutoff).values
        test_mask = dates.isin(test_days).values
        yield y, train_mask, test_mask


def inner_split(dates: pd.Series, val_year=2018, horizon=HORIZON, embargo=EMBARGO):
    """Tuning split inside the first outer training window (everything before 2019):
    train on all days before `val_year` (minus purge/embargo), validate on `val_year`
    (its last horizon+embargo days purged as well)."""
    udates = np.sort(dates.unique())
    first = np.searchsorted(udates, np.datetime64(f"{val_year}-01-01"))
    cutoff = udates[first - horizon - embargo]
    va_end = udates[np.searchsorted(udates, np.datetime64(f"{val_year + 1}-01-01")) - horizon - embargo]
    tr = (dates < cutoff).values
    va = ((dates >= f"{val_year}-01-01") & (dates < va_end)).values
    return tr, va


class Preprocessor:
    """Winsorise at train quantiles, standardise with train moments, impute NaN with 0 (= train mean).
    Every statistic is estimated on the training fold only, so no test information leaks in."""

    def __init__(self, lo=0.005, hi=0.995):
        self.lo, self.hi = lo, hi

    def fit(self, X: np.ndarray):
        self.ql = np.nanquantile(X, self.lo, axis=0)
        self.qh = np.nanquantile(X, self.hi, axis=0)
        Xc = np.clip(X, self.ql, self.qh)
        self.mu = np.nanmean(Xc, axis=0)
        self.sd = np.nanstd(Xc, axis=0) + 1e-8
        return self

    def transform(self, X: np.ndarray):
        Z = (np.clip(X, self.ql, self.qh) - self.mu) / self.sd
        return np.nan_to_num(Z, nan=0.0).astype(np.float32)


def daily_rank_ic(df: pd.DataFrame, col: str):
    """Mean over days of the cross-sectional Spearman correlation between prediction and next-day return."""
    r = df[["date", col, "ret_fwd"]].copy()
    r[[col, "ret_fwd"]] = r.groupby("date")[[col, "ret_fwd"]].rank()
    ic = r.groupby("date")[[col, "ret_fwd"]].apply(lambda g: g[col].corr(g["ret_fwd"]))
    return float(ic.mean()), float(ic.mean() / ic.std() * np.sqrt(len(ic)))


def clf_metrics(y, p, thr=0.5):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return {"auc": roc_auc_score(y, p), "acc": accuracy_score(y, p > thr), "logloss": log_loss(y, p)}
