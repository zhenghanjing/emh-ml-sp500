"""Backtest daily-rebalanced portfolios formed from out-of-sample predictions (2019-2025).

Strategies, per model:
  LS  : long the top decile and short the bottom decile of predicted P(up), equal weights (dollar-neutral)
  LO  : long-only top decile, equal weights
Costs: c basis points per unit of one-way turnover, turnover_t = sum_i |w_i,t - w_i,t-1|.
Benchmarks: equal-weight point-in-time S&P 500 universe, SPY, and a 1-day reversal rule (rank by -r_t).
"""
import os, json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import RES, FIG, DATA, load_panel
from build_dataset import RAW

COST_BP = 5.0
TARGET = os.environ.get("TARGET", "dir")
SUF = "" if TARGET == "dir" else "_" + TARGET
MODELS = {"logreg": "Logistic (L2)", "arima": "ARIMA(1,0,1)", "rf": "Random Forest", "lgbm": "LightGBM", "lstm": "LSTM"}
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.dpi": 200})
COLORS = {"logreg": "#7a7a7a", "arima": "#b9b9b9", "rf": "#3d9970", "lgbm": "#2a6fb0", "lstm": "#d9822b",
          "reversal": "#9b59b6", "ens": "#c0392b", "ens_s5": "#000000", "ew": "#000000", "spy": "#555555"}
LABELS = {**MODELS, "reversal": "1-day reversal rule", "ens": "Ensemble (rank avg.)", "ens_s5": "Ensemble, 5-day smoothed"}


def weights(df, score, side):
    """Equal weights for the top (side=+1) or bottom (side=-1) decile of `score` each day."""
    q = df.groupby("date")[score].rank(pct=True)
    sel = q > 0.9 if side > 0 else q <= 0.1
    w = sel.astype(float)
    return w / w.groupby(df["date"]).transform("sum").replace(0, np.nan)


def run_strategy(df, score, long_short=True):
    R = np.expm1(df["ret_fwd"].astype(float))
    w = weights(df, score, +1).fillna(0)
    if long_short:
        w = w - weights(df, score, -1).fillna(0)
    W = pd.DataFrame({"date": df["date"], "ticker": df["ticker"], "w": w}).pivot(index="date", columns="ticker", values="w").fillna(0)
    gross = (w * R).groupby(df["date"]).sum()
    turnover = W.diff().abs().sum(axis=1)
    turnover.iloc[0] = W.iloc[0].abs().sum()
    net = gross - COST_BP * 1e-4 * turnover
    return gross, net, turnover


def perf(r, turnover=None):
    r = r.dropna()
    ann, vol = r.mean() * 252, r.std() * np.sqrt(252)
    sr = ann / vol if vol > 0 else np.nan
    sr_d = r.mean() / r.std()
    eq = (1 + r).cumprod()
    out = {"ann_ret": ann, "ann_vol": vol, "sharpe": sr,
           "sharpe_t": sr_d * np.sqrt(len(r)) / np.sqrt(1 + 0.5 * sr_d ** 2),     # Lo (2002), iid
           "max_dd": float((eq / eq.cummax() - 1).min()), "hit": float((r > 0).mean())}
    if turnover is not None:
        out["turnover"] = float(turnover.mean())
        out["breakeven_bp"] = float(r.mean() / turnover.mean() * 1e4) if turnover.mean() > 0 else np.nan
    return out


def main():
    p, _ = load_panel()
    base = p.loc[p["date"] >= "2019-01-01", ["date", "ticker", "ret_fwd", "r_lag0"]].copy()
    base["reversal"] = -base["r_lag0"]
    preds = {}
    for m in MODELS:
        o = pd.read_parquet(RES / (f"oos_{m}.parquet" if m == "arima" else f"oos_{m}{SUF}.parquet"))[["date", "ticker", "p"]].rename(columns={"p": m})
        base = base.merge(o, on=["date", "ticker"], how="left")
    base = base.sort_values(["date", "ticker"]).reset_index(drop=True)
    # rank-average ensemble of the non-linear models + ARIMA, and a turnover-reducing smoothed version:
    # exponential moving average (span 5) of each stock's own ensemble score, using past values only.
    ens_members = ["arima", "rf", "lgbm", "lstm"]
    base["ens"] = base.groupby("date")[ens_members].rank(pct=True).mean(axis=1)
    base = base.sort_values(["ticker", "date"])
    base["ens_s5"] = base.groupby("ticker")["ens"].transform(lambda x: x.ewm(span=5, adjust=False).mean())
    base = base.sort_values(["date", "ticker"]).reset_index(drop=True)
    STRATS = list(MODELS) + ["ens", "ens_s5", "reversal"]
    results, curves = {}, {}
    for s in STRATS:
        d = base.dropna(subset=[s])
        g, n, t = run_strategy(d, s, True)
        lg, ln, lt = run_strategy(d, s, False)
        results[s] = {"LS_gross": perf(g, t), "LS_net": perf(n, t), "LO_gross": perf(lg, lt), "LO_net": perf(ln, lt),
                      "LS_net_by_year": {int(y): perf(x)["sharpe"] for y, x in n.groupby(n.index.year)}}
        curves[s] = {"LS_net": n, "LS_gross": g, "LO_net": ln}
        print(s, {k: round(v, 3) for k, v in results[s]["LS_net"].items()}, "gross SR", round(results[s]["LS_gross"]["sharpe"], 2),
              "LO net SR", round(results[s]["LO_net"]["sharpe"], 2))
    ew = np.expm1(base["ret_fwd"].astype(float)).groupby(base["date"]).mean()
    spy = pd.read_parquet(RAW / "prices.parquet", columns=["date", "ticker", "adj_close"],
                          filters=[("ticker", "==", "SPY"), ("date", ">=", pd.Timestamp("2018-12-01"))]).set_index("date")["adj_close"]
    spy_r = spy.pct_change().shift(-1).reindex(ew.index)          # return from t to t+1, aligned like ret_fwd
    results["ew_universe"] = perf(ew); results["spy"] = perf(spy_r)
    # LO excess over EW benchmark
    for s in STRATS:
        ex = curves[s]["LO_net"] - ew.reindex(curves[s]["LO_net"].index)
        results[s]["LO_net_excess_vs_EW"] = perf(ex)
    json.dump(results, open(RES / f"backtest{SUF}.json", "w"), indent=1, default=float)

    # ---------- figure: cumulative net long-short returns + yearly Sharpe ----------
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.25), gridspec_kw={"width_ratios": [1.5, 1]})
    for s in STRATS:
        if s == "ens":
            continue
        c = (1 + curves[s]["LS_net"]).cumprod()
        ax[0].plot(c.index, c.values, color=COLORS[s], lw=1.4 if s in ("lgbm", "ens_s5") else 0.9,
                   ls="--" if s == "reversal" else "-", label=LABELS[s])
    ax[0].axhline(1, color="#999", lw=0.5)
    ax[0].set_title(f"Decile long-short, net of {COST_BP:.0f} bp/turnover"); ax[0].set_ylabel("growth of $1")
    ax[0].set_yscale("log"); lo, hi = ax[0].get_ylim(); ax[0].set_ylim(lo / 4, hi)
    ax[0].legend(frameon=False, fontsize=6, ncol=3, loc="lower left")
    years = sorted(results["lgbm"]["LS_net_by_year"])
    bars = ["logreg", "rf", "lgbm", "lstm", "ens_s5"]
    width = 0.8 / len(bars)
    for i, s in enumerate(bars):
        v = [results[s]["LS_net_by_year"][y] for y in years]
        ax[1].bar(np.arange(len(years)) + (i - 2) * width, v, width, color=COLORS[s], label=LABELS[s])
    ax[1].axhline(0, color="#999", lw=0.5); ax[1].set_xticks(range(len(years))); ax[1].set_xticklabels(years, rotation=45)
    ax[1].set_title("Net long-short Sharpe ratio by year"); ax[1].legend(frameon=False, fontsize=5.5, ncol=2, loc="lower left")
    lo, hi = ax[1].get_ylim(); ax[1].set_ylim(lo * 1.6, hi)
    fig.tight_layout(); fig.savefig(FIG / f"fig4_backtest{SUF}.pdf"); plt.close(fig)

    # gross vs net sensitivity to costs for LightGBM / LSTM / reversal
    sens = {}
    for s in STRATS:
        g = curves[s]["LS_gross"]; t = results[s]["LS_net"]["turnover"]
        sens[s] = {"turnover": t, **{c: float((g.mean() - c * 1e-4 * t) * 252 / (g.std() * np.sqrt(252))) for c in (0, 2, 5, 10)}}
    json.dump(sens, open(RES / f"cost_sensitivity{SUF}.json", "w"), indent=1)
    print(json.dumps(sens, indent=1))


if __name__ == "__main__":
    main()
