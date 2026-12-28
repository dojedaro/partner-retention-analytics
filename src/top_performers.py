"""Top-performer (TP) profile and a simple explainable model.

TP = partners whose mean monthly personal volume over tenure months 4..12 is at or above the 90th percentile
of the TRAIN cohorts (join month <= 5), among partners still active at month 12 (survivors; stated limitation).
Predictors use tenure months 1..3 only. The evaluation is a COHORT HOLDOUT (train join <= 5, test join >= 8),
not a forward-in-time test: outcome windows of train and test cohorts overlap in calendar time.
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

from src import config
from src.labels import feature as nice_feature
from src.churn import top_k_metrics
from src.features import snapshot_features

SEED = 42
TP_FRAC = 0.10
MAX_JOIN_TP = 12           # needs 12 observed months
TRAIN_MAX_JOIN, TEST_MIN_JOIN = 5, 8
BEHAVIOURS = ["autoship_m3", "seminars_per_month", "training_modules_m3", "team_size_m3"]
CONTROLS = ["sponsor_depth", "random_noise"]    # planted as irrelevant
PLANTED = BEHAVIOURS


def build(p, m):
    f = snapshot_features(p, m)
    f = f[f.join_month <= MAX_JOIN_TP].copy()
    mm = m[(m.tenure >= 4) & (m.tenure <= 12)]
    surv = m[m.tenure == 12].partner_id
    outcome = mm.groupby("partner_id").pv.mean().rename("pv_mean_m4_12")
    f = f[f.partner_id.isin(surv)].merge(outcome, on="partner_id").reset_index(drop=True)
    # the cutoff is set on the TRAIN cohorts only and then applied to everyone (no test information in the label rule)
    cut = f.loc[f.join_month <= TRAIN_MAX_JOIN, "pv_mean_m4_12"].quantile(1 - TP_FRAC)
    f["is_tp"] = (f.pv_mean_m4_12 >= cut).astype(int)
    return f


def cohens_d(a, b):
    na, nb = len(a), len(b)
    sp = np.sqrt(((na - 1) * a.var(ddof=1) + (nb - 1) * b.var(ddof=1)) / (na + nb - 2))
    return float((a.mean() - b.mean()) / sp) if sp > 0 else 0.0


def profile(f, n_boot=1000, seed=SEED):
    rng = np.random.default_rng(seed)
    tp, rest = f[f.is_tp == 1], f[f.is_tp == 0]
    rows = []
    for col in BEHAVIOURS + CONTROLS + ["pv_mean_m1_3"]:
        a, b = tp[col].to_numpy(float), rest[col].to_numpy(float)
        ds = [cohens_d(a[rng.integers(0, len(a), len(a))], b[rng.integers(0, len(b), len(b))]) for _ in range(n_boot)]
        lo, hi = np.percentile(ds, [2.5, 97.5])
        rows.append({"feature": col, "tp_mean": float(a.mean()), "other_mean": float(b.mean()),
                     "cohens_d": cohens_d(a, b), "ci_low": float(lo), "ci_high": float(hi),
                     "ci_excludes_zero": bool(lo > 0 or hi < 0),
                     "planted_driver": col in PLANTED})
    return pd.DataFrame(rows)


def fit_lr(X, y):
    sc = StandardScaler().fit(X)
    lr = LogisticRegression(max_iter=1000).fit(sc.transform(X), y)
    return sc, lr


def run():
    p = pd.read_csv(config.processed("partners.csv"))
    m = pd.read_csv(config.processed("monthly.csv"))
    f = build(p, m)
    prof = profile(f)
    tr = f.join_month <= TRAIN_MAX_JOIN
    te = f.join_month >= TEST_MIN_JOIN
    ytr, yte = f.loc[tr, "is_tp"].to_numpy(), f.loc[te, "is_tp"].to_numpy()
    feats_a = BEHAVIOURS + CONTROLS
    feats_b = BEHAVIOURS + CONTROLS + ["pv_mean_m1_3"]
    scores, models = {}, {}
    scores["majority_baseline"] = np.full(te.sum(), ytr.mean())
    scores["rule_autoship"] = f.loc[te, "autoship_m3"].to_numpy(float)
    for name, feats in [("lr_behaviours", feats_a), ("lr_behaviours_plus_early_sales", feats_b)]:
        sc, lr = fit_lr(f.loc[tr, feats], ytr)
        scores[name] = lr.predict_proba(sc.transform(f.loc[te, feats]))[:, 1]
        models[name] = (feats, sc, lr)
    metrics = {}
    for k, s in scores.items():
        prec, rec, lift = top_k_metrics(yte, s)
        metrics[k] = {"roc_auc": float(roc_auc_score(yte, s)), "pr_auc": float(average_precision_score(yte, s)),
                      "precision_at_top10pct": prec, "recall_at_top10pct": rec, "lift_at_top10pct": lift}
    # odds ratio per +1 SD for the behaviours-only model, bootstrap CI over the training set
    feats, sc, lr = models["lr_behaviours"]
    rng = np.random.default_rng(SEED)
    Xtr = f.loc[tr, feats].reset_index(drop=True)
    boots = []
    for _ in range(300):
        i = rng.integers(0, len(Xtr), len(Xtr))
        if ytr[i].min() == ytr[i].max():
            continue
        s2, l2 = fit_lr(Xtr.iloc[i], ytr[i])
        boots.append(np.exp(l2.coef_[0]))
    boots = np.array(boots)
    orr = [{"feature": c, "odds_ratio_per_sd": float(np.exp(lr.coef_[0][i])),
            "ci_low": float(np.percentile(boots[:, i], 2.5)), "ci_high": float(np.percentile(boots[:, i], 97.5)),
            "planted_driver": c in PLANTED} for i, c in enumerate(feats)]
    recovery = {
        "planted_with_ci_excluding_zero_profile": int(prof[prof.planted_driver].ci_excludes_zero.sum()),
        "planted_total": len(PLANTED),
        "controls_with_ci_excluding_zero_profile": prof[prof.feature.isin(CONTROLS)].feature[
            prof[prof.feature.isin(CONTROLS)].ci_excludes_zero].tolist(),
        "planted_or_ci_above_one_in_model": int(sum(o["ci_low"] > 1 for o in orr if o["planted_driver"])),
        "controls_or_ci_excludes_one_in_model": [o["feature"] for o in orr
                                                 if not o["planted_driver"] and (o["ci_low"] > 1 or o["ci_high"] < 1)],
    }
    out = {"definition": "TP = mean PV in tenure months 4-12 at or above the train-cohort 90th percentile, survivors to month 12; cohort holdout, not forward-in-time",
           "n": int(len(f)), "n_tp": int(f.is_tp.sum()),
           "split": {"type": "cohort holdout (not forward-in-time)", "train": f"join_month <= {TRAIN_MAX_JOIN}", "test": f"join_month >= {TEST_MIN_JOIN}",
                     "n_train": int(tr.sum()), "n_test": int(te.sum()),
                     "test_tp_rate": float(yte.mean())},
           "profile": prof.round(4).to_dict(orient="records"), "metrics": metrics,
           "odds_ratios_behaviours_model": orr, "recovery": recovery}
    with open(config.result("tp_results.json"), "w") as fh:
        json.dump(out, fh, indent=2)
    plot(prof)
    print(json.dumps({k: out[k] for k in ("n", "n_tp", "split", "metrics", "recovery")}, indent=2))
    print(prof.round(3).to_string())
    return out


def plot(prof):
    import os
    d = prof.sort_values("cohens_d")
    fig, ax = plt.subplots(figsize=(7, 4))
    colors = ["#d1495b" if x else "#8d99ae" for x in d.planted_driver]
    ax.barh([nice_feature(f_) for f_ in d.feature], d.cohens_d, color=colors)
    ax.errorbar(d.cohens_d, np.arange(len(d)), xerr=[d.cohens_d - d.ci_low, d.ci_high - d.cohens_d],
                fmt="none", ecolor="black", capsize=3, lw=1)
    ax.axvline(0, color="black", lw=0.8)
    ax.set(title="Top performers vs others, months 1-3 (synthetic)",
           xlabel="Cohen's d, 95% bootstrap CI (red = planted driver)")
    plt.tight_layout()
    plt.savefig(os.path.join("docs" if config.RESULTS == "results" else config.RESULTS, "tp_profile.png"), dpi=130)
    plt.close()


if __name__ == "__main__":
    run()
