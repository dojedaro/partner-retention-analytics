"""Round 2, question 2: does a longer behaviour window help?

Setups (all use the same models and scorer as src/churn.py):
  A  3-month features, label = last active month in 3..5, original split (train cohorts 0-8, test 12-17)
  B  3-month features, same label, matched cohorts (train 0-5, gap 6-8, test 9-14)
  C  6-month features, label = last active month in 6..8 (inactive months 7-9), matched cohorts
Train labels are known before the first test snapshot in every setup (asserted in code).
Note: B and C differ in label window and in how much history is used; churn base rates differ.
"""
import json

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from src import config
from src.churn import SEED, make_models, top_k_metrics
from src.features import CATEGORICAL, NUMERIC, snapshot_features

SETUPS = {
    "A_3m_original_split": dict(snap=3, train_max=8, test_min=12, test_max=17),
    "B_3m_matched_cohorts": dict(snap=3, train_max=5, test_min=9, test_max=14),
    "C_6m_matched_cohorts": dict(snap=6, train_max=5, test_min=9, test_max=14),
}


def labels(partners, f, snap):
    p = partners.set_index("partner_id")
    q = (p.quit_month - p.join_month).reindex(f.partner_id).to_numpy()
    return pd.Series(((q >= snap) & (q <= snap + 2)).astype(int), index=f.index)


def dataset(p, m, snap, max_join):
    f = snapshot_features(p, m, snap=snap)
    f = f[f.join_month <= max_join].reset_index(drop=True)
    return f, labels(p, f, snap)


def assert_label_safe(snap, train_max, test_min):
    # train labels are known by calendar month train_max + snap + 3; first test snapshot is at test_min + snap
    assert train_max + snap + 3 <= test_min + snap, "train labels would not be known before test snapshot"


def boot_ci(y, s, fn, n=500, seed=SEED):
    rng = np.random.default_rng(seed)
    y = np.asarray(y)
    s = np.asarray(s, dtype=float)
    vals = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() == y[i].max():
            continue
        vals.append(fn(y[i], s[i]))
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def run():
    p = pd.read_csv(config.processed("partners.csv"))
    m = pd.read_csv(config.processed("monthly.csv"))
    cols = NUMERIC + CATEGORICAL
    out = {}
    for name, c in SETUPS.items():
        assert_label_safe(c["snap"], c["train_max"], c["test_min"])
        max_join = 23 - (c["snap"] + 6)
        f, y = dataset(p, m, c["snap"], max(max_join, c["test_max"]) if c["snap"] == 3 else max_join)
        tr = (f.join_month <= c["train_max"]).to_numpy()
        te = ((f.join_month >= c["test_min"]) & (f.join_month <= c["test_max"])).to_numpy()
        ytr, yte = y[tr].to_numpy(), y[te].to_numpy()
        res = {"n_train": int(tr.sum()), "n_test": int(te.sum()), "train_churn": float(ytr.mean()),
               "test_churn": float(yte.mean())}
        scores = {"rule_no_autoship": (1 - f[te].autoship_m3.to_numpy()).astype(float)}
        for k, model in make_models().items():
            model.fit(f[tr][cols], ytr)
            scores[k] = model.predict_proba(f[te][cols])[:, 1]
        for k, s in scores.items():
            pr = lambda yy, ss: top_k_metrics(yy, ss, draws=1)[0]
            res[k] = {"roc_auc": float(roc_auc_score(yte, s)), "roc_auc_ci95": boot_ci(yte, s, roc_auc_score),
                      "pr_auc": float(average_precision_score(yte, s)),
                      "precision_top10": top_k_metrics(yte, s)[0],
                      "precision_top10_ci95": boot_ci(yte, s, pr)}
        out[name] = res
    with open(config.result("window_results.json"), "w") as fh:
        json.dump(out, fh, indent=2)
    for n, r in out.items():
        print(n, r["n_train"], r["n_test"], round(r["test_churn"], 3),
              {k: (round(v["roc_auc"], 3), [round(x, 3) for x in v["roc_auc_ci95"]], round(v["precision_top10"], 3))
               for k, v in r.items() if isinstance(v, dict)})
    return out


if __name__ == "__main__":
    run()
