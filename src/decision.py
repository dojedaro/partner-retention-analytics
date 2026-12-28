"""Round 2, question 1: decision value at a fixed outreach budget.

Policies (test cohorts 12-17, 3-month churn): random, the "no auto-ship" rule, logistic regression.
Budget = top 10% or top 20% of partners are called. Metric = churners reached per 100 calls.
Ties (the rule flags 78% of partners) are broken at random inside each bootstrap draw.
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import config
from src.churn import SEED, build_dataset, load, make_models, time_split
from src.features import CATEGORICAL, NUMERIC

BUDGETS = (0.10, 0.20)


def reached_per_100(y, score, frac, rng):
    k = max(1, int(round(frac * len(y))))
    order = np.lexsort((rng.random(len(y)), -score))[:k]
    return 100.0 * y[order].mean()


def evaluate(y, scores, n_boot=1000, seed=SEED):
    """scores: dict policy -> score array. Returns per budget: point estimate, CI, paired differences."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y)
    n = len(y)
    res = {}
    for frac in BUDGETS:
        draws = {k: [] for k in scores}
        for _ in range(n_boot):
            i = rng.integers(0, n, n)
            for k, s in scores.items():
                draws[k].append(reached_per_100(y[i], s[i], frac, rng))
        d = {k: np.array(v) for k, v in draws.items()}
        ci = lambda a: [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]
        point = {k: reached_per_100(y, s, frac, np.random.default_rng(seed + 1)) for k, s in scores.items()}
        # point estimate for tied scores: average over random tie-breaks
        for k, s in scores.items():
            if len(np.unique(s)) < n:
                r2 = np.random.default_rng(seed + 2)
                point[k] = float(np.mean([reached_per_100(y, s, frac, r2) for _ in range(300)]))
        res[f"top_{int(frac * 100)}pct"] = {
            "calls_per_100_partners": int(round(frac * 100)),
            "policies": {k: {"churners_per_100_calls": point[k], "ci95": ci(d[k]),
                             "calls_per_churner_reached": 100.0 / point[k]} for k in scores},
            "paired_diff_logreg_minus_rule": {"mean": float(np.mean(d["logistic_regression"] - d["rule_no_autoship"])),
                                              "ci95": ci(d["logistic_regression"] - d["rule_no_autoship"])},
            "paired_diff_logreg_minus_random": {"mean": float(np.mean(d["logistic_regression"] - d["random"])),
                                                "ci95": ci(d["logistic_regression"] - d["random"])},
            "paired_diff_rule_minus_random": {"mean": float(np.mean(d["rule_no_autoship"] - d["random"])),
                                              "ci95": ci(d["rule_no_autoship"] - d["random"])},
        }
    return res


def run():
    p, m = load()
    f, y = build_dataset(p, m)
    tr, te = time_split(f)
    cols = NUMERIC + CATEGORICAL
    model = make_models()["logistic_regression"].fit(f[tr][cols], y[tr].to_numpy())
    yte = y[te].to_numpy()
    scores = {"random": np.zeros(len(yte)),     # constant score -> random tie-break = random calling
              "rule_no_autoship": (1 - f[te].autoship_m3.to_numpy()).astype(float),
              "logistic_regression": model.predict_proba(f[te][cols])[:, 1]}
    res = evaluate(yte, scores)
    res["n_test"] = int(len(yte))
    res["test_churn_rate"] = float(yte.mean())
    rule_ties = all(res[b]["paired_diff_logreg_minus_rule"]["ci95"][0] <= 0 <= res[b]["paired_diff_logreg_minus_rule"]["ci95"][1]
                    for b in ("top_10pct", "top_20pct"))
    res["rule_ties_model_at_both_budgets"] = bool(rule_ties)
    with open(config.result("decision_results.json"), "w") as fh:
        json.dump(res, fh, indent=2)
    plot(res)
    print(json.dumps(res, indent=2))
    return res


def plot(res):
    import os
    d = "docs" if config.RESULTS == "results" else config.RESULTS
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
    names = ["random", "rule_no_autoship", "logistic_regression"]
    cols = ["#8d99ae", "#d1495b", "#1b6ca8"]
    w = 0.25
    for j, b in enumerate(("top_10pct", "top_20pct")):
        for i, k in enumerate(names):
            v = res[b]["policies"][k]
            ax[0].bar(j + (i - 1) * w, v["churners_per_100_calls"], w, color=cols[i], label=k if j == 0 else None,
                      yerr=[[v["churners_per_100_calls"] - v["ci95"][0]], [v["ci95"][1] - v["churners_per_100_calls"]]],
                      capsize=3)
    ax[0].set_xticks([0, 1])
    ax[0].set_xticklabels(["Call top 10%", "Call top 20%"])
    ax[0].set(ylabel="Churners reached per 100 calls", title="Outreach policies at a fixed budget (test cohorts)")
    ax[0].legend(fontsize=8)
    wp = os.path.join(config.RESULTS, "window_results.json")
    if os.path.exists(wp):
        w_ = json.load(open(wp))
        labs = {"B_3m_matched_cohorts": "3-month\nfeatures", "C_6m_matched_cohorts": "6-month\nfeatures"}
        for j, (k, lab) in enumerate(labs.items()):
            for i, mdl in enumerate(["rule_no_autoship", "logistic_regression", "gradient_boosting"]):
                v = w_[k][mdl]
                ax[1].bar(j + (i - 1) * 0.25, v["roc_auc"], 0.25, color=["#d1495b", "#1b6ca8", "#2a9d8f"][i],
                          label=mdl if j == 0 else None,
                          yerr=[[v["roc_auc"] - v["roc_auc_ci95"][0]], [v["roc_auc_ci95"][1] - v["roc_auc"]]], capsize=3)
        ax[1].axhline(0.5, color="black", ls=":", lw=1)
        ax[1].set_xticks([0, 1])
        ax[1].set_xticklabels(list(labs.values()))
        ax[1].set(ylim=(0.4, 0.8), ylabel="ROC-AUC (95% CI)", title="Does a longer window help? (same cohorts)")
        ax[1].legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(d, "decision_value.png"), dpi=130)
    plt.close()


if __name__ == "__main__":
    run()
