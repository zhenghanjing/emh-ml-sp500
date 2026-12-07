"""Build the point-in-time S&P 500 feature panel (2016-01-01 .. 2025-12-31).

Input : data/raw/prices.parquet, data/raw/membership_intervals.parquet
        (github.com/Johnbrick123/sp500-data, release asset "data")
Output: data/panel.parquet  -- one row per (date, ticker) while ticker is an index member,
        with technical features computed only from information available at the close of t,
        the next-day log return `ret_fwd` and the binary target `y` (ret_fwd > 0).
"""
import numpy as np
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
START, END = pd.Timestamp("2016-01-01"), pd.Timestamp("2025-12-31")
WARMUP = pd.Timestamp("2014-06-01")          # enough history for 252-day windows
FFD_D, FFD_TAU = 0.4, 1e-4                    # fractional differencing order / weight cut-off


def ffd_weights(d, tau=1e-4, max_len=1000):
    """Weights of the fixed-width-window fractional difference (1-B)^d (Lopez de Prado, 2018)."""
    w = [1.0]
    k = 1
    while k < max_len:
        w_k = -w[-1] * (d - k + 1) / k
        if abs(w_k) < tau:
            break
        w.append(w_k)
        k += 1
    return np.array(w)


FFD_W = ffd_weights(FFD_D, FFD_TAU)


def ffd(series: np.ndarray, w=FFD_W):
    out = np.full(series.shape, np.nan)
    L = len(w)
    if len(series) >= L:
        # out[t] = sum_k w_k * x[t-k]  (uses only past and current values)
        out[L - 1:] = np.convolve(series, w, mode="valid")
    return out


def rsi(close: pd.Series, n=14):
    d = close.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    return 100 - 100 / (1 + up / dn.replace(0, np.nan))


def ticker_features(g: pd.DataFrame) -> pd.DataFrame:
    g = g.sort_values("date").copy()
    adj = g["adj_close"].astype(float)
    fac = adj / g["close"]                                  # split/dividend adjustment factor
    o, h, l = g["open"] * fac, g["high"] * fac, g["low"] * fac
    v = g["volume"].replace(0, np.nan)
    lp = np.log(adj)
    r = lp.diff()
    f = pd.DataFrame({"date": g["date"].values, "ticker": g["ticker"].values}, index=g.index)
    # --- returns / momentum
    for k in range(5):
        f[f"r_lag{k}"] = r.shift(k)
    for n in (5, 10, 21, 63):
        f[f"mom{n}"] = lp - lp.shift(n)
    f["mom252_21"] = lp.shift(21) - lp.shift(252)            # 12-1 month momentum
    # --- volatility / risk
    for n in (5, 21, 63):
        f[f"vol{n}"] = r.rolling(n, min_periods=n).std()
    f["vol_ratio"] = f["vol5"] / f["vol63"]
    hl = np.log(h / l)
    f["park_vol21"] = np.sqrt((hl ** 2).rolling(21, min_periods=15).mean() / (4 * np.log(2)))
    tr = pd.concat([h - l, (h - adj.shift()).abs(), (l - adj.shift()).abs()], axis=1).max(axis=1)
    f["atr14_n"] = tr.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean() / adj
    f["skew63"] = r.rolling(63, min_periods=63).skew()
    # --- oscillators
    f["rsi14"] = rsi(adj, 14)
    ema12, ema26 = adj.ewm(span=12, adjust=False).mean(), adj.ewm(span=26, adjust=False).mean()
    macd = ema12 - ema26
    sig = macd.ewm(span=9, adjust=False).mean()
    f["macd_n"], f["macd_sig_n"], f["macd_hist_n"] = macd / adj, sig / adj, (macd - sig) / adj
    ma20, sd20 = adj.rolling(20).mean(), adj.rolling(20).std()
    f["bb_pctb"] = (adj - (ma20 - 2 * sd20)) / (4 * sd20)
    f["bb_width"] = 4 * sd20 / ma20
    f["dist_ma50"] = adj / adj.rolling(50).mean() - 1
    f["dist_52w_high"] = adj / adj.rolling(252, min_periods=200).max() - 1
    f["dist_52w_low"] = adj / adj.rolling(252, min_periods=200).min() - 1
    # --- intraday structure
    f["gap"] = np.log(o / adj.shift())
    f["intraday"] = np.log(adj / o)
    f["hl_range"] = hl
    # --- volume (rolling z-score -> scale free)
    lv = np.log(v)
    f["vol_z21"] = (lv - lv.rolling(21, min_periods=15).mean()) / lv.rolling(21, min_periods=15).std()
    f["log_dvol21"] = np.log((adj * v).rolling(21, min_periods=15).mean())
    f["amihud21"] = (r.abs() / (adj * v)).rolling(21, min_periods=15).mean() * 1e9
    # --- fractionally differentiated log price (memory-preserving stationary series)
    f["ffd_logp"] = ffd(lp.values)
    # --- target: next-day log return
    f["ret_fwd"] = r.shift(-1)
    f["traded"] = (v.notna() & (r != 0)).astype(np.int8)   # flags carried/halted days
    return f


def main():
    cols = ["date", "ticker", "open", "high", "low", "close", "volume", "adj_close"]
    px = pd.read_parquet(RAW / "prices.parquet", columns=cols,
                         filters=[("date", ">=", WARMUP), ("date", "<=", END + pd.Timedelta(days=10))])
    mem = pd.read_parquet(RAW / "membership_intervals.parquet")
    mem["end"] = mem["end"].fillna(pd.Timestamp("2100-01-01"))
    mem = mem[(mem["end"] > START) & (mem["start"] <= END)]
    px = px[px["ticker"].isin(mem["ticker"].unique())]
    # recycled-ticker guard: price history must start before the membership interval ends
    first = px.groupby("ticker")["date"].min()
    print(f"universe tickers: {px.ticker.nunique()}, rows: {len(px):,}")

    feats = [ticker_features(g) for _, g in px.groupby("ticker", sort=False)]
    f = pd.concat(feats, ignore_index=True)

    # point-in-time membership filter
    f = f.merge(mem, on="ticker", how="inner")
    f = f[(f["date"] >= f["start"]) & (f["date"] < f["end"])]
    f = f[f["ticker"].map(first) <= f["end"]]
    f = f.drop(columns=["start", "end"]).drop_duplicates(["date", "ticker"])
    f = f[(f["date"] >= START) & (f["date"] <= END)]

    # market (cross-sectional equal-weight) context features -- same-day info only
    mkt = f.groupby("date")["r_lag0"].mean().rename("mkt_r")
    mkt_df = pd.DataFrame({"mkt_r": mkt})
    mkt_df["mkt_vol21"] = mkt_df["mkt_r"].rolling(21).std()
    mkt_df["mkt_mom21"] = mkt_df["mkt_r"].rolling(21).sum()
    mkt_df["breadth"] = f.groupby("date")["r_lag0"].apply(lambda s: (s > 0).mean())
    f = f.merge(mkt_df, left_on="date", right_index=True)
    f["rel_r"] = f["r_lag0"] - f["mkt_r"]
    # rolling 63-day beta to the equal-weight market (risk metric)
    f = f.sort_values(["ticker", "date"])
    def beta(g):
        c = g["r_lag0"].rolling(63, min_periods=40).cov(g["mkt_r"])
        v = g["mkt_r"].rolling(63, min_periods=40).var()
        return c / v
    f["beta63"] = f.groupby("ticker", group_keys=False)[["r_lag0", "mkt_r"]].apply(beta)

    # drop rows without a label or untradeable (halted/carried) days
    f = f[f["ret_fwd"].notna() & (f["traded"] == 1)]
    f = f[f["ret_fwd"].abs() < 1.0]            # remove obvious bad prints (>|100%| log move)
    f["y"] = (f["ret_fwd"] > 0).astype(np.int8)
    f = f.drop(columns=["traded"]).sort_values(["date", "ticker"]).reset_index(drop=True)
    num = f.select_dtypes("float64").columns
    f[num] = f[num].astype(np.float32)
    f.to_parquet(ROOT / "data" / "panel.parquet", index=False)
    print(f"panel rows: {len(f):,}  tickers: {f.ticker.nunique()}  dates: {f.date.nunique()}")
    print(f"FFD weights length: {len(FFD_W)}")
    print(f["y"].mean(), f.isna().mean().sort_values(ascending=False).head(8))


if __name__ == "__main__":
    main()
