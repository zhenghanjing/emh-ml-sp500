"""Train and evaluate every model with purged walk-forward CV.

usage: python models.py tune | lr | rf | lgbm | lstm | arima | ablation
Out-of-sample predictions -> results/oos_<model>.parquet, metrics -> results/metrics_<model>.json
"""
import os, sys, json, time, warnings
import numpy as np
import pandas as pd
import optuna
import lightgbm as lgb
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import KFold
from sklearn.metrics import roc_auc_score
from common import (load_panel, purged_walk_forward, inner_split, Preprocessor, clf_metrics,
                    daily_rank_ic, RES, SEED)

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)
rng = np.random.default_rng(SEED)
TARGET = os.environ.get("TARGET", "dir")
SUF = "" if TARGET == "dir" else "_" + TARGET
P, FEATS = load_panel(TARGET)
Y = P["y"].values
X_RAW = P[FEATS].values.astype(np.float32)
TUNE_SUB = 250_000          # rows sampled from the 2016-2017 tuning window (speed)


def subsample(mask, n):
    idx = np.flatnonzero(mask)
    return idx if len(idx) <= n else np.sort(rng.choice(idx, n, replace=False))


# --------------------------------------------------------------------------------------------
# model factories
def make_lr(hp):
    return LogisticRegression(C=hp["C"], penalty="l2", max_iter=300, solver="lbfgs")


def make_rf(hp):
    return RandomForestClassifier(n_estimators=hp.get("n_estimators", 200), max_depth=hp["max_depth"],
                                  min_samples_leaf=hp["min_samples_leaf"], max_features=hp["max_features"],
                                  max_samples=hp.get("max_samples", 60_000), n_jobs=2, random_state=SEED)


def lgb_params(hp):
    return dict(objective="binary", learning_rate=hp["learning_rate"], num_leaves=hp["num_leaves"],
                min_child_samples=hp["min_child_samples"], feature_fraction=hp["feature_fraction"],
                bagging_fraction=hp["bagging_fraction"], bagging_freq=1, lambda_l2=hp["lambda_l2"],
                verbose=-1, num_threads=2, seed=SEED)


# --------------------------------------------------------------------------------------------
def tune():
    """Bayesian (TPE) hyper-parameter search with two chronological inner folds that lie strictly
    before the first test year: (2016 -> 2017) and (2016-2017 -> 2018). Objective = mean validation AUC."""
    folds = []
    for vy in (2017, 2018):
        tr, va = inner_split(P["date"], vy)
        itr, iva = subsample(tr, TUNE_SUB), subsample(va, 120_000)
        pre = Preprocessor().fit(X_RAW[itr])
        folds.append(dict(itr=itr, iva=iva, Xtr=pre.transform(X_RAW[itr]), Xva=pre.transform(X_RAW[iva]),
                          dtr=lgb.Dataset(X_RAW[itr], Y[itr], params={"feature_pre_filter": False}, free_raw_data=False)))
    best = {}

    def cv(make):
        return float(np.mean([roc_auc_score(Y[f["iva"]], make().fit(f["Xtr"], Y[f["itr"]]).predict_proba(f["Xva"])[:, 1])
                              for f in folds]))

    def obj_lr(t):
        C = t.suggest_float("C", 1e-4, 10, log=True)
        return cv(lambda: make_lr({"C": C}))

    def obj_rf(t):
        hp = {"max_depth": t.suggest_int("max_depth", 3, 14), "min_samples_leaf": t.suggest_int("min_samples_leaf", 50, 2000, log=True),
              "max_features": t.suggest_float("max_features", 0.1, 0.6), "n_estimators": 80}
        return cv(lambda: make_rf(hp))

    def obj_lgb(t):
        hp = {"learning_rate": t.suggest_float("learning_rate", 0.005, 0.1, log=True),
              "num_leaves": t.suggest_int("num_leaves", 4, 128, log=True),
              "min_child_samples": t.suggest_int("min_child_samples", 50, 5000, log=True),
              "feature_fraction": t.suggest_float("feature_fraction", 0.3, 1.0),
              "bagging_fraction": t.suggest_float("bagging_fraction", 0.3, 1.0),
              "lambda_l2": t.suggest_float("lambda_l2", 1e-3, 100, log=True)}
        aucs, its = [], []
        for f in folds:
            dva = lgb.Dataset(X_RAW[f["iva"]], Y[f["iva"]], reference=f["dtr"])
            b = lgb.train({**lgb_params(hp), "metric": "auc"}, f["dtr"], 1000, valid_sets=[dva],
                          callbacks=[lgb.early_stopping(100, verbose=False)])
            aucs.append(b.best_score["valid_0"]["auc"]); its.append(max(b.best_iteration, 20))
        t.set_user_attr("n_rounds", int(np.mean(its)))
        return float(np.mean(aucs))

    todo = os.environ.get("TUNE", "lr,lgbm,rf").split(",")
    for name, obj, n in [(a, b, c) for a, b, c in [("lr", obj_lr, 12), ("lgbm", obj_lgb, 30), ("rf", obj_rf, 12)] if a in todo]:
        t0 = time.time()
        st = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEED))
        st.optimize(obj, n_trials=n)
        hp = dict(st.best_params)
        if name == "lgbm":
            hp["n_rounds"] = int(st.best_trial.user_attrs["n_rounds"])
        best[name] = {"params": hp, "val_auc": st.best_value, "n_trials": n, "secs": time.time() - t0}
        print(name, best[name], flush=True)
        json.dump(best, open(RES / f"best_params{SUF}.json", "w"), indent=1)


def hp_of(name):
    """Tuned hyper-parameters for the current target; falls back to the raw-direction search."""
    f = RES / f"best_params{SUF}.json"
    d = json.load(open(f)) if f.exists() else {}
    return (d.get(name) or json.load(open(RES / "best_params.json"))[name])["params"]


# --------------------------------------------------------------------------------------------
def evaluate(name, fit_predict, max_train=None):
    """Run the outer purged walk-forward loop. fit_predict(train_idx, test_idx) -> probabilities."""
    out, per_year = [], {}
    for year, tr, te in purged_walk_forward(P["date"]):
        t0 = time.time()
        itr = subsample(tr, max_train) if max_train else np.flatnonzero(tr)
        ite = np.flatnonzero(te)
        prob = fit_predict(itr, ite)
        df = P.iloc[ite][["date", "ticker", "ret_fwd", "y"]].copy()
        df["p"] = prob
        m = clf_metrics(df["y"].values, prob)
        m["rank_ic"], m["ic_t"] = daily_rank_ic(df, "p")
        m["n_train"], m["n_test"], m["secs"] = len(itr), len(ite), time.time() - t0
        per_year[year] = m
        out.append(df)
        print(name, year, {k: round(v, 4) for k, v in m.items()}, flush=True)
    oos = pd.concat(out)
    tot = clf_metrics(oos["y"].values, oos["p"].values)
    tot["rank_ic"], tot["ic_t"] = daily_rank_ic(oos, "p")
    tot["majority_acc"] = float(max(oos["y"].mean(), 1 - oos["y"].mean()))
    oos.to_parquet(RES / f"oos_{name}{SUF}.parquet", index=False)
    json.dump({"overall": tot, "per_year": per_year}, open(RES / f"metrics_{name}{SUF}.json", "w"), indent=1)
    print(name, "OVERALL", tot, flush=True)
    return oos


def run_lr():
    hp = hp_of("lr")
    def fp(itr, ite):
        pre = Preprocessor().fit(X_RAW[itr])
        m = make_lr(hp).fit(pre.transform(X_RAW[itr]), Y[itr])
        return m.predict_proba(pre.transform(X_RAW[ite]))[:, 1]
    evaluate("logreg", fp)


def run_rf():
    hp = hp_of("rf"); hp["n_estimators"] = 300
    def fp(itr, ite):
        pre = Preprocessor().fit(X_RAW[itr])
        m = make_rf(hp).fit(pre.transform(X_RAW[itr]), Y[itr])
        return m.predict_proba(pre.transform(X_RAW[ite]))[:, 1]
    evaluate("rf", fp)


def run_lgbm():
    hp = hp_of("lgbm")
    boosters = {}
    def fp(itr, ite):
        b = lgb.train(lgb_params(hp), lgb.Dataset(X_RAW[itr], Y[itr]), hp["n_rounds"])
        boosters["last"] = b
        return b.predict(X_RAW[ite])
    oos = evaluate("lgbm", fp)
    b = boosters["last"]          # model trained for the 2025 fold
    b.save_model(str(RES / f"lgbm_2025{SUF}.txt"))
    # SHAP values (TreeSHAP, native LightGBM) on a sample of the 2025 test year
    te = np.flatnonzero((P["date"] >= "2025-01-01").values)
    s = np.sort(rng.choice(te, 50_000, replace=False))
    contrib = b.predict(X_RAW[s], pred_contrib=True)[:, :-1]
    shap = pd.DataFrame({"mean_abs_shap": np.abs(contrib).mean(0),
                         "gain": b.feature_importance("gain") / b.feature_importance("gain").sum()}, index=FEATS)
    shap.sort_values("mean_abs_shap", ascending=False).to_csv(RES / f"lgbm_shap{SUF}.csv")
    np.save(RES / f"shap_sample{SUF}.npy", contrib); np.save(RES / f"shap_sample_idx{SUF}.npy", s)


# --------------------------------------------------------------------------------------------
def run_lstm():
    import torch, torch.nn as nn
    torch.manual_seed(SEED); torch.set_num_threads(2)
    L, H, EPOCHS, BS, MAX_TRAIN = 20, 64, 5, 1024, 600_000
    # order rows by (ticker, date) so each sample's window is a contiguous slice
    order = np.lexsort((P["date"].values, P["ticker"].values))
    inv = np.empty_like(order); inv[order] = np.arange(len(order))
    tick_sorted = P["ticker"].values[order]
    start = np.zeros(len(order), dtype=np.int64)
    newt = np.r_[True, tick_sorted[1:] != tick_sorted[:-1]]
    start = np.maximum.accumulate(np.where(newt, np.arange(len(order)), 0))

    class Net(nn.Module):
        def __init__(self, d):
            super().__init__()
            self.lstm = nn.LSTM(d, H, batch_first=True)
            self.head = nn.Sequential(nn.Dropout(0.2), nn.Linear(H, 32), nn.ReLU(), nn.Linear(32, 1))
        def forward(self, x):
            o, _ = self.lstm(x)
            return self.head(o[:, -1]).squeeze(-1)

    def windows(Z_sorted, rows):
        pos = inv[rows]                                        # position in ticker-sorted array
        idx = pos[:, None] + np.arange(-L + 1, 1)[None, :]
        idx = np.maximum(idx, start[pos][:, None])             # repeat first row at series start
        return torch.from_numpy(Z_sorted[idx])

    def fp(itr, ite):
        pre = Preprocessor().fit(X_RAW[itr])
        Zs = pre.transform(X_RAW)[order]                       # stats from train rows only
        # chronological 90/10 split of the training rows for early stopping
        d = P["date"].values[itr]; cut = np.sort(d)[int(0.9 * len(d))]
        fit_rows = itr[d < cut]; val_rows = itr[d >= cut]
        fit_rows = np.sort(rng.choice(fit_rows, min(MAX_TRAIN, len(fit_rows)), replace=False))
        val_rows = np.sort(rng.choice(val_rows, min(60_000, len(val_rows)), replace=False))
        net = Net(Zs.shape[1]); opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-5)
        lossf = nn.BCEWithLogitsLoss()
        Xv, yv = windows(Zs, val_rows), Y[val_rows]
        best, best_state = -1, None
        for ep in range(EPOCHS):
            net.train(); perm = rng.permutation(fit_rows)
            for b in range(0, len(perm), BS):
                r = perm[b:b + BS]
                opt.zero_grad()
                loss = lossf(net(windows(Zs, r)), torch.from_numpy(Y[r].astype(np.float32)))
                loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
            net.eval()
            with torch.no_grad():
                pv = torch.sigmoid(torch.cat([net(Xv[i:i + 8192]) for i in range(0, len(Xv), 8192)])).numpy()
            auc = roc_auc_score(yv, pv)
            print(f"   epoch {ep} val auc {auc:.4f}", flush=True)
            if auc > best:
                best, best_state = auc, {k: v.clone() for k, v in net.state_dict().items()}
        net.load_state_dict(best_state); net.eval()
        preds = []
        with torch.no_grad():
            for i in range(0, len(ite), 8192):
                preds.append(torch.sigmoid(net(windows(Zs, ite[i:i + 8192]))).numpy())
        return np.concatenate(preds)
    evaluate("lstm", fp)


# --------------------------------------------------------------------------------------------
def run_arima():
    """Per-ticker ARIMA(1,0,1) on daily log returns; parameters estimated on the last 3 training years,
    then filtered (fixed parameters) through the test year to produce one-step-ahead forecasts."""
    from statsmodels.tsa.arima.model import ARIMA
    from joblib import Parallel, delayed

    def one(r_tr, r_te):
        try:
            res = ARIMA(r_tr, order=(1, 0, 1)).fit()
            full = res.apply(np.r_[r_tr, r_te])
            return full.fittedvalues[len(r_tr):]                # one-step-ahead predictions
        except Exception:
            return np.full(len(r_te), np.nan)

    def fp(itr, ite):
        tr, te = P.iloc[itr], P.iloc[ite]
        tr = tr[tr["date"] >= tr["date"].max() - pd.Timedelta(days=3 * 365)]
        # forecast of r_{t+1} made at t uses returns up to t (r_lag0 column)
        jobs, keys = [], []
        for tk, g in te.groupby("ticker"):
            h = tr.loc[tr["ticker"] == tk, "r_lag0"].dropna().values
            if len(h) < 250:
                continue
            g = g.sort_values("date")
            jobs.append(delayed(one)(h, g["r_lag0"].fillna(0).values)); keys.append(g.index.values)
        preds = Parallel(n_jobs=2)(jobs)
        s = pd.Series(np.nan, index=te.index)
        for k, v in zip(keys, preds):
            # fittedvalues[j] is the forecast of r_te[j] made at j-1; shift so the forecast made at t
            # (after observing r_te[t]) targets r_{t+1}: use next element
            s.loc[k] = np.r_[v[1:], np.nan]
        # the last forecast needs one more step; fill remaining NaN with 0 (no view)
        f = s.fillna(0).values
        return 1 / (1 + np.exp(-f / 0.01))                      # monotone squash -> score in (0,1)
    evaluate("arima", fp)


# --------------------------------------------------------------------------------------------
def run_ablation():
    """(a) leakage demo: shuffled K-fold vs purged walk-forward; (b) naive chronological 80/20 split;
    (c) LightGBM feature-group ablation under purged walk-forward."""
    hp = hp_of("lgbm"); res = {}
    # (a) shuffled 5-fold CV on all data
    idx = subsample(np.ones(len(P), bool), 600_000)
    aucs = []
    for k, (a, b) in enumerate(KFold(5, shuffle=True, random_state=SEED).split(idx)):
        bst = lgb.train(lgb_params(hp), lgb.Dataset(X_RAW[idx[a]], Y[idx[a]]), hp["n_rounds"])
        aucs.append(roc_auc_score(Y[idx[b]], bst.predict(X_RAW[idx[b]])))
    res["lgbm_shuffled_kfold_auc"] = float(np.mean(aucs))
    print(res, flush=True)
    # (b) naive chronological 80/20 split (the proposal's preliminary baseline) - LR and LGBM
    d = P["date"].values; cut = np.sort(np.unique(d))[int(0.8 * len(np.unique(d)))]
    tr, te = d < cut, d >= cut
    pre = Preprocessor().fit(X_RAW[tr])
    lr = make_lr(hp_of("lr")).fit(pre.transform(X_RAW[tr]), Y[tr])
    res["naive8020_lr"] = clf_metrics(Y[te], lr.predict_proba(pre.transform(X_RAW[te]))[:, 1])
    res["naive8020_cut"] = str(cut)[:10]
    print(res, flush=True)
    # (c) feature groups
    groups = {
        "returns": ["r_lag0", "r_lag1", "r_lag2", "r_lag3", "r_lag4", "mom5", "mom10", "mom21", "mom63", "mom252_21", "rel_r"],
        "technical": ["rsi14", "macd_n", "macd_sig_n", "macd_hist_n", "bb_pctb", "bb_width", "dist_ma50",
                      "dist_52w_high", "dist_52w_low", "ffd_logp", "gap", "intraday", "hl_range"],
        "risk_volume": ["vol5", "vol21", "vol63", "vol_ratio", "park_vol21", "atr14_n", "skew63", "beta63",
                        "vol_z21", "log_dvol21", "amihud21"],
        "market": ["mkt_r", "mkt_vol21", "mkt_mom21", "breadth"],
    }
    assert sorted(sum(groups.values(), [])) == sorted(FEATS), set(FEATS) - set(sum(groups.values(), []))
    json.dump(groups, open(RES / "feature_groups.json", "w"), indent=1)
    combos = {"returns": ["returns"], "returns+technical": ["returns", "technical"],
              "returns+technical+risk": ["returns", "technical", "risk_volume"],
              "all": ["returns", "technical", "risk_volume", "market"], "no_market": ["returns", "technical", "risk_volume"]}
    res["groups"] = {}
    for cname, gs in list(combos.items())[:4]:
        cols = [FEATS.index(c) for c in sum((groups[g] for g in gs), [])]
        allp = []
        for year, tr, te in purged_walk_forward(P["date"]):
            b = lgb.train(lgb_params(hp), lgb.Dataset(X_RAW[tr][:, cols], Y[tr]), hp["n_rounds"])
            df = P.loc[te, ["date", "ret_fwd", "y"]].copy(); df["p"] = b.predict(X_RAW[te][:, cols]); allp.append(df)
        o = pd.concat(allp)
        m = clf_metrics(o["y"].values, o["p"].values); m["rank_ic"], m["ic_t"] = daily_rank_ic(o, "p")
        res["groups"][cname] = m
        print(cname, m, flush=True)
    json.dump(res, open(RES / f"ablation{SUF}.json", "w"), indent=1, default=float)


if __name__ == "__main__":
    {"tune": tune, "lr": run_lr, "rf": run_rf, "lgbm": run_lgbm, "lstm": run_lstm,
     "arima": run_arima, "ablation": run_ablation}[sys.argv[1]]()
