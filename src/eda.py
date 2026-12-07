"""Exploratory data analysis: stationarity tests, fractional differencing, return stylised facts,
univariate predictive power of each feature. Writes figures/ and results/eda.json."""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from statsmodels.tsa.stattools import adfuller, acf
from pathlib import Path
from build_dataset import ffd_weights, RAW, ROOT

plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.dpi": 200})
FIG, RES = ROOT / "figures", ROOT / "results"
BLUE, ORANGE, GREY = "#2a6fb0", "#d9822b", "#7a7a7a"
out = {}

# ---------- 1. Stationarity of SPY (benchmark index proxy) ----------
spy = pd.read_parquet(RAW / "prices.parquet", columns=["date", "ticker", "adj_close"],
                      filters=[("ticker", "==", "SPY"), ("date", ">=", pd.Timestamp("2014-06-01")),
                               ("date", "<=", pd.Timestamp("2025-12-31"))]).set_index("date")["adj_close"]
lp = np.log(spy)
r = lp.diff().dropna()
adf_p = adfuller(lp[lp.index >= "2016-01-01"], autolag="AIC")
adf_r = adfuller(r[r.index >= "2016-01-01"], autolag="AIC")
out["adf_logprice"] = {"stat": adf_p[0], "p": adf_p[1]}
out["adf_logret"] = {"stat": adf_r[0], "p": adf_r[1]}

ds, stats, corrs = np.round(np.arange(0, 1.01, 0.1), 2), [], []
for d in ds:
    w = ffd_weights(d, 1e-4) if d > 0 else np.array([1.0])
    x = pd.Series(np.convolve(lp.values, w, mode="valid"), index=lp.index[len(w) - 1:])
    x = x[x.index >= "2016-01-01"]
    stats.append(adfuller(x, maxlag=1, regression="c", autolag=None)[0])
    corrs.append(np.corrcoef(x, lp.loc[x.index])[0, 1])
crit = adfuller(r, maxlag=1, autolag=None)[4]["5%"]
d_star = float(next(d for d, s in zip(ds, stats) if s < crit))
out["ffd"] = {"d": ds.tolist(), "adf": stats, "corr": corrs, "crit5": crit, "d_star": d_star}

r16 = r[r.index >= "2016-01-01"]
out["spy_ret_kurtosis"] = float(r16.kurt())
out["spy_ret_skew"] = float(r16.skew())
acf_r, acf_a = acf(r16, nlags=20), acf(r16.abs(), nlags=20)

fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.1))
a0 = ax[0]; a0.plot(lp[lp.index >= "2016"], color=BLUE, lw=0.8)
a0.set_title(f"SPY log price (ADF p={adf_p[1]:.2f})"); a0.set_ylabel("log price")
a0b = a0.twinx(); a0b.plot(r16, color=ORANGE, lw=0.3, alpha=0.6); a0b.set_ylabel("log return", color=ORANGE)
a0b.spines["right"].set_visible(True); a0.tick_params(axis="x", rotation=45)
ax[1].plot(ds, stats, "o-", color=BLUE, ms=3, label="ADF statistic")
ax[1].axhline(crit, color=GREY, ls="--", lw=0.8, label="5% critical value")
ax1b = ax[1].twinx(); ax1b.plot(ds, corrs, "s-", color=ORANGE, ms=3, label="corr. with log price")
ax1b.spines["right"].set_visible(True); ax1b.set_ylabel("correlation", color=ORANGE)
ax[1].set_xlabel("differencing order d"); ax[1].set_title(f"Fractional differencing (d*={d_star:.1f})")
ax[1].legend(loc="lower left", frameon=False, fontsize=6.5)
lags = np.arange(1, 21)
ax[2].bar(lags - 0.2, acf_r[1:], width=0.4, color=BLUE, label="returns")
ax[2].bar(lags + 0.2, acf_a[1:], width=0.4, color=ORANGE, label="|returns|")
ax[2].axhline(1.96 / np.sqrt(len(r16)), color=GREY, ls="--", lw=0.6)
ax[2].axhline(-1.96 / np.sqrt(len(r16)), color=GREY, ls="--", lw=0.6)
ax[2].set_title("ACF of SPY returns"); ax[2].set_xlabel("lag (days)")
ax[2].legend(frameon=False, fontsize=6.5)
fig.tight_layout(); fig.savefig(FIG / "fig1_stationarity.pdf"); plt.close(fig)

# ---------- 2. Cross-sectional panel analysis ----------
p = pd.read_parquet(ROOT / "data" / "panel.parquet")
feat_cols = [c for c in p.columns if c not in ("date", "ticker", "ret_fwd", "y")]
out["panel"] = {"rows": len(p), "tickers": int(p.ticker.nunique()), "dates": int(p.date.nunique()),
                "n_features": len(feat_cols), "pos_rate": float(p.y.mean()),
                "pos_rate_by_year": p.groupby(p.date.dt.year)["y"].mean().round(4).to_dict(),
                "ret_kurtosis": float(p.ret_fwd.kurt()), "ret_std": float(p.ret_fwd.std())}
out["feature_cols"] = feat_cols

# daily Spearman rank information coefficient of each feature with next-day return
rk = p[["date"] + feat_cols + ["ret_fwd"]].copy()
rk[feat_cols + ["ret_fwd"]] = rk.groupby("date")[feat_cols + ["ret_fwd"]].rank(pct=True)
ic = rk.groupby("date").apply(lambda g: g[feat_cols].corrwith(g["ret_fwd"]))
ic_mean, ic_t = ic.mean(), ic.mean() / ic.std() * np.sqrt(ic.notna().sum())
ic_tab = pd.DataFrame({"ic": ic_mean, "t": ic_t}).sort_values("ic", key=abs, ascending=False)
out["rank_ic"] = ic_tab.round(5).to_dict(orient="index")
# market-timing information: correlation of feature with ret_fwd in pooled sample
out["pooled_corr"] = p[feat_cols].corrwith(p["ret_fwd"], method="spearman").round(5).to_dict()

# decile plots: short-term reversal and volatility
fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.1))
top = ic_tab.head(12)
ax[0].barh(top.index[::-1], top["ic"][::-1] * 100, color=[BLUE if v > 0 else ORANGE for v in top["ic"][::-1]])
ax[0].set_xlabel("mean daily rank IC (%)"); ax[0].set_title("Top-12 features by |rank IC|", fontsize=7.5)
ax[0].tick_params(axis="y", labelsize=6)
for i, (col, lab) in enumerate([("r_lag0", "today's return"), ("vol21", "21-day volatility")]):
    q = p.groupby("date")[col].transform(lambda s: pd.qcut(s.rank(method="first"), 10, labels=False))
    m = p.groupby(q)["ret_fwd"].agg(["mean", "std", "count"])
    se = m["std"] / np.sqrt(m["count"])
    ax[i + 1].bar(m.index + 1, m["mean"] * 1e4, yerr=1.96 * se * 1e4, color=BLUE, ecolor=GREY, capsize=1.5)
    ax[i + 1].set_xlabel(f"decile of {lab}"); ax[i + 1].set_ylabel("next-day return (bp)")
    ax[i + 1].set_xticks(range(1, 11)); ax[i + 1].set_title(f"Next-day return by {lab} decile", fontsize=7.5)
    out[f"decile_{col}_bp"] = (m["mean"] * 1e4).round(2).tolist()
fig.tight_layout(); fig.savefig(FIG / "fig2_features.pdf"); plt.close(fig)

# correlation structure among features (for the analysis text)
cm = p[feat_cols].sample(200000, random_state=0).corr(method="spearman")
pairs = cm.where(np.triu(np.ones(cm.shape, bool), 1)).stack().sort_values(key=abs, ascending=False)
out["top_corr_pairs"] = {f"{a}|{b}": round(v, 3) for (a, b), v in pairs.head(10).items()}
# FFD order check on constituents, training years only (2016-2018)
pv = []
for _, g in p[p["date"] < "2019-01-01"].groupby("ticker"):
    x = g["ffd_logp"].dropna()
    if len(x) > 500:
        pv.append(adfuller(x, maxlag=1, autolag=None)[1])
pv = np.array(pv)
out["ffd_constituent_check"] = {"d": 0.4, "n_tickers": int(len(pv)), "frac_adf_p_lt_0.05": float((pv < 0.05).mean()),
                                "window": "2016-2018"}
json.dump(out, open(RES / "eda.json", "w"), indent=1, default=float)
print(json.dumps({k: out[k] for k in ["adf_logprice", "adf_logret", "panel", "spy_ret_kurtosis"]}, indent=1, default=float))
print("d*", d_star, ic_tab.head(15))
print(out["decile_r_lag0_bp"], out["decile_vol21_bp"]); print(out["top_corr_pairs"])
