"""Summary tables and remaining figures (CV schematic, SHAP attribution, per-year rank IC)."""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import RES, FIG, load_panel, purged_walk_forward, clf_metrics, daily_rank_ic

plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.dpi": 200})
MODELS = {"logreg": "Logistic (L2)", "arima": "ARIMA(1,0,1)", "rf": "Random Forest", "lgbm": "LightGBM", "lstm": "LSTM"}
COLORS = {"logreg": "#7a7a7a", "arima": "#b9b9b9", "rf": "#3d9970", "lgbm": "#2a6fb0", "lstm": "#d9822b"}

rows = []
pxs, _ = load_panel("xs")
yxs = pxs.set_index(["date", "ticker"])["y"]
for target, suf in (("dir", ""), ("xs", "_xs")):
    bt = json.load(open(RES / f"backtest{suf}.json"))
    for m in MODELS:
        if m == "arima" and target == "xs":
            o = pd.read_parquet(RES / "oos_arima.parquet")
            o["y"] = yxs.reindex(pd.MultiIndex.from_frame(o[["date", "ticker"]])).values
            met = clf_metrics(o["y"].values, o["p"].values)
            met["rank_ic"], met["ic_t"] = daily_rank_ic(o, "p")
            met["majority_acc"] = max(o["y"].mean(), 1 - o["y"].mean())
            # per-year
            py = {}
            for y, g in o.groupby(o["date"].dt.year):
                mm = clf_metrics(g["y"].values, g["p"].values); mm["rank_ic"], mm["ic_t"] = daily_rank_ic(g, "p"); py[str(y)] = mm
            json.dump({"overall": met, "per_year": py}, open(RES / "metrics_arima_xs.json", "w"), indent=1, default=float)
        met = json.load(open(RES / f"metrics_{m}{suf}.json"))["overall"]
        b = bt[m]
        rows.append({"target": target, "model": MODELS[m], "auc": met["auc"], "acc": met["acc"],
                     "majority_acc": met["majority_acc"], "rank_ic": met["rank_ic"], "ic_t": met["ic_t"],
                     "ls_gross_sr": b["LS_gross"]["sharpe"], "ls_net_sr": b["LS_net"]["sharpe"],
                     "ls_net_ann": b["LS_net"]["ann_ret"], "ls_maxdd": b["LS_net"]["max_dd"],
                     "turnover": b["LS_net"]["turnover"], "breakeven_bp": b["LS_gross"]["breakeven_bp"],
                     "lo_net_sr": b["LO_net"]["sharpe"], "lo_net_ann": b["LO_net"]["ann_ret"],
                     "lo_ex_ann": b["LO_net_excess_vs_EW"]["ann_ret"]})
    r = bt["reversal"]
    rows.append({"target": target, "model": "1-day reversal rule", "ls_gross_sr": r["LS_gross"]["sharpe"],
                 "ls_net_sr": r["LS_net"]["sharpe"], "ls_net_ann": r["LS_net"]["ann_ret"], "ls_maxdd": r["LS_net"]["max_dd"],
                 "turnover": r["LS_net"]["turnover"], "breakeven_bp": r["LS_gross"]["breakeven_bp"],
                 "lo_net_sr": r["LO_net"]["sharpe"], "lo_net_ann": r["LO_net"]["ann_ret"], "lo_ex_ann": r["LO_net_excess_vs_EW"]["ann_ret"]})
summ = pd.DataFrame(rows)
summ.to_csv(RES / "summary_table.csv", index=False)
print(summ.round(4).to_string())

# ---------------- figure 3 ----------------
p, feats = load_panel()
fig = plt.figure(figsize=(7.2, 2.4))
gs = fig.add_gridspec(1, 3, width_ratios=[1.15, 1.0, 1.1])
ax = fig.add_subplot(gs[0])
ud = np.sort(p["date"].unique())
for i, (y, tr, te) in enumerate(purged_walk_forward(p["date"])):
    d_tr = p["date"].values[tr]; d_te = p["date"].values[te]
    ax.barh(i, (d_tr.max() - ud[0]) / np.timedelta64(1, "D"), left=0, color="#2a6fb0", height=0.6)
    gap0 = (d_tr.max() - ud[0]) / np.timedelta64(1, "D")
    t0 = (d_te.min() - ud[0]) / np.timedelta64(1, "D"); t1 = (d_te.max() - ud[0]) / np.timedelta64(1, "D")
    ax.barh(i, t0 - gap0, left=gap0, color="#e03c31", height=0.6)
    ax.barh(i, t1 - t0, left=t0, color="#d9822b", height=0.6)
ax.set_yticks(range(7)); ax.set_yticklabels([f"fold {k+1} ({y})" for k, y in enumerate(range(2019, 2026))], fontsize=6.5)
ax.invert_yaxis()
yrs = np.arange(2016, 2027)
ax.set_xticks([(np.datetime64(f"{y}-01-01") - ud[0]) / np.timedelta64(1, "D") for y in yrs[::2]]); ax.set_xticklabels(yrs[::2])
ax.set_title("Purged walk-forward CV")
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color="#2a6fb0", label="train"), Patch(color="#e03c31", label="purge+embargo"),
                   Patch(color="#d9822b", label="test")], frameon=False, fontsize=6, loc="upper center",
          bbox_to_anchor=(0.45, -0.13), ncol=3, handlelength=1, columnspacing=0.8)

ax = fig.add_subplot(gs[1])
sd = pd.read_csv(RES / "lgbm_shap.csv", index_col=0)["mean_abs_shap"]; sd = sd / sd.sum() * 100
sx = pd.read_csv(RES / "lgbm_shap_xs.csv", index_col=0)["mean_abs_shap"]; sx = sx / sx.sum() * 100
feat = list(dict.fromkeys(list(sx.head(7).index) + list(sd.head(5).index)))
yy = np.arange(len(feat))
ax.barh(yy - 0.2, sx[feat].values, 0.4, color="#2a6fb0", label="xs target")
ax.barh(yy + 0.2, sd[feat].values, 0.4, color="#d9822b", label="dir target")
ax.set_yticks(yy); ax.set_yticklabels(feat, fontsize=6); ax.invert_yaxis()
ax.set_xlabel("share of total mean |SHAP| (%)"); ax.set_title("LightGBM attribution (2025 fold)")
ax.legend(frameon=False, fontsize=6, loc="center right")

ax = fig.add_subplot(gs[2])
years = list(range(2019, 2026)); w = 0.8 / 5
for i, m in enumerate(MODELS):
    py = json.load(open(RES / f"metrics_{m}_xs.json"))["per_year"]
    ax.bar(np.arange(7) + (i - 2) * w, [py[str(y)]["rank_ic"] * 100 for y in years], w, color=COLORS[m], label=MODELS[m])
ax.axhline(0, color="#999", lw=0.5); ax.set_xticks(range(7)); ax.set_xticklabels(years, rotation=45)
ax.set_ylabel("mean daily rank IC (%)"); ax.set_title("Rank IC by test year (xs)")
lo, hi = ax.get_ylim(); ax.set_ylim(lo, hi * 1.45)
ax.legend(frameon=False, fontsize=5.5, ncol=3, loc="upper left", handlelength=1, columnspacing=0.6)
fig.tight_layout(); fig.savefig(FIG / "fig3_cv_shap_ic.pdf"); plt.close(fig)
print("done")
