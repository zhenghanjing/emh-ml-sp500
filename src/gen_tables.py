"""Write LaTeX tables for the report from results/*.json (so every number in the tables is generated)."""
import json
import pandas as pd
from common import RES, ROOT

OUT = ROOT / "report"
OUT.mkdir(exist_ok=True)
M = {"logreg": "Logistic reg. (L2)", "arima": "ARIMA(1,0,1)", "rf": "Random forest", "lgbm": "LightGBM", "lstm": "LSTM"}
f3 = lambda x: f"{x:.3f}"
pct = lambda x: f"{100 * x:.1f}"


def met(m, suf):
    return json.load(open(RES / f"metrics_{m}{suf}.json"))


# ---------------- Table: classification ----------------
lines = [r"\begin{tabular}{lcccccc}", r"\toprule",
         r" & \multicolumn{3}{c}{Raw direction (\texttt{dir})} & \multicolumn{3}{c}{Market-relative (\texttt{xs})}\\",
         r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
         r"Model & AUC & Acc.\,(\%) & IC\,(\%) [$t$] & AUC & Acc.\,(\%) & IC\,(\%) [$t$]\\", r"\midrule"]
best = {}
for suf in ("", "_xs"):
    best[suf] = max(M, key=lambda m: met(m, suf)["overall"]["auc"])
for m, name in M.items():
    row = [name]
    for suf in ("", "_xs"):
        o = met(m, suf)["overall"]
        a = f3(o["auc"]); a = rf"\textbf{{{a}}}" if m == best[suf] else a
        row += [a, pct(o["acc"]), f"{100 * o['rank_ic']:.2f} [{o['ic_t']:.1f}]"]
    lines.append(" & ".join(row) + r"\\")
lines.append(r"\midrule")
row = ["Majority class", "0.500", pct(met("lgbm", "")["overall"]["majority_acc"]), "--", "0.500",
       pct(met("lgbm", "_xs")["overall"]["majority_acc"]), "--"]
lines += [" & ".join(row) + r"\\", r"\bottomrule", r"\end{tabular}"]
(OUT / "tab_main.tex").write_text("\n".join(lines))

# ---------------- Table: backtest ----------------
def bt_table(suf, fname):
    b = json.load(open(RES / f"backtest{suf}.json"))
    S = {**M, "ens": "Ensemble (rank avg.)", "ens_s5": "Ensemble, 5-day EMA", "reversal": "1-day reversal rule"}
    L = [r"\begin{tabular}{lccccccc}", r"\toprule",
         r" & \multicolumn{5}{c}{Decile long--short} & \multicolumn{2}{c}{Long-only top decile}\\",
         r"\cmidrule(lr){2-6}\cmidrule(lr){7-8}",
         r"Strategy & SR$_{\text{gross}}$ & SR$_{\text{net}}$ & Ret$_{\text{net}}$\,(\%) & Turn. & BE (bp) & SR$_{\text{net}}$ & Ex.\,ret\,(\%)\\",
         r"\midrule"]
    for s, name in S.items():
        r = b[s]
        L.append(" & ".join([name, f"{r['LS_gross']['sharpe']:.2f}", f"{r['LS_net']['sharpe']:.2f}",
                             pct(r["LS_net"]["ann_ret"]), f"{r['LS_net']['turnover']:.2f}",
                             f"{r['LS_gross']['breakeven_bp']:.1f}", f"{r['LO_net']['sharpe']:.2f}",
                             pct(r["LO_net_excess_vs_EW"]["ann_ret"])]) + r"\\")
    L.append(r"\midrule")
    for k, name in (("ew_universe", "Equal-weight universe"), ("spy", "SPY buy-and-hold")):
        r = b[k]
        L.append(" & ".join([name, "--", "--", "--", "--", "--", f"{r['sharpe']:.2f}", f"({pct(r['ann_ret'])})"]) + r"\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    (OUT / fname).write_text("\n".join(L))


bt_table("_xs", "tab_bt_xs.tex")
bt_table("", "tab_bt_dir.tex")

# ---------------- Table: ablations ----------------
L = [r"\begin{tabular}{lcccc}", r"\toprule",
     r" & \multicolumn{2}{c}{\texttt{dir}} & \multicolumn{2}{c}{\texttt{xs}}\\", r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
     r"LightGBM variant & AUC & IC\,(\%) & AUC & IC\,(\%)\\", r"\midrule"]
A = {s: json.load(open(RES / f"ablation{s}.json")) for s in ("", "_xs")}
L.append(" & ".join(["Shuffled 5-fold CV (leaky)", f3(A[""]["lgbm_shuffled_kfold_auc"]), "--",
                     f3(A["_xs"]["lgbm_shuffled_kfold_auc"]), "--"]) + r"\\")
L.append(" & ".join(["Naive 80/20 split, logistic", f3(A[""]["naive8020_lr"]["auc"]), "--",
                     f3(A["_xs"]["naive8020_lr"]["auc"]), "--"]) + r"\\")
L.append(r"\midrule \multicolumn{5}{l}{\emph{Purged walk-forward, feature groups:}}\\")
for g, name in (("returns", "Returns/momentum only"), ("returns+technical", "+ technical indicators"),
                ("returns+technical+risk", "+ risk \\& liquidity"), ("all", "+ market context (all 39)")):
    L.append(" & ".join([name] + sum([[f3(A[s]["groups"][g]["auc"]), f"{100 * A[s]['groups'][g]['rank_ic']:.2f}"] for s in ("", "_xs")], [])) + r"\\")
L += [r"\bottomrule", r"\end{tabular}"]
(OUT / "tab_ablation.tex").write_text("\n".join(L))

# ---------------- Appendix: per-year table (xs) ----------------
years = [str(y) for y in range(2019, 2026)]
L = [r"\begin{tabular}{l" + "c" * 7 + "}", r"\toprule", "Model & " + " & ".join(years) + r"\\", r"\midrule"]
for suf, tname in (("", "dir"), ("_xs", "xs")):
    L.append(rf"\multicolumn{{8}}{{l}}{{\emph{{AUC, {tname} target}}}}\\")
    for m, name in M.items():
        py = met(m, suf)["per_year"]
        L.append(" & ".join([name] + [f3(py[y]["auc"]) for y in years]) + r"\\")
L.append(r"\multicolumn{8}{l}{\emph{Mean daily rank IC (\%), xs target}}\\")
for m, name in M.items():
    py = met(m, "_xs")["per_year"]
    L.append(" & ".join([name] + [f"{100 * py[y]['rank_ic']:.2f}" for y in years]) + r"\\")
L += [r"\bottomrule", r"\end{tabular}"]
(OUT / "tab_peryear.tex").write_text("\n".join(L))

# ---------------- Appendix: hyper-parameters ----------------
L = [r"\begin{tabular}{llp{9.6cm}}", r"\toprule", r"Target & Model & Selected hyper-parameters (inner-CV AUC)\\", r"\midrule"]
for suf, tname in (("", "dir"), ("_xs", "xs")):
    bp = json.load(open(RES / f"best_params{suf}.json"))
    for m in ("lr", "rf", "lgbm"):
        if m not in bp:
            L.append(rf"{tname} & {m.upper()} & same as \texttt{{dir}}\\"); continue
        pp = ", ".join(f"{k.replace('_', chr(92) + '_')}={v:.4g}" if isinstance(v, float) else f"{k.replace('_', chr(92) + '_')}={v}"
                       for k, v in bp[m]["params"].items())
        L.append(rf"{tname} & {m.upper()} & {pp} ({bp[m]['val_auc']:.4f})\\")
L += [r"\bottomrule", r"\end{tabular}"]
(OUT / "tab_hp.tex").write_text("\n".join(L))
print("tables written")
