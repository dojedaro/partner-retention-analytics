"""Round 2, question 1: decision value at a fixed outreach budget.

Policies (test cohorts 12-17, 3-month churn): random, the "no auto-ship" rule, logistic regression.
Budget = top 10% or top 20% of partners are called. Metric = churners reached per 100 calls.
Random = base rate (expected value). The rule's ties (it flags 78% of partners) are averaged exactly.
All differences are PAIRED: every arm is evaluated on the same bootstrap resample.
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import config
from src.labels import model as nice_model
from src.churn import SEED, build_dataset, load, make_models, time_split
from src.features import CATEGORICAL, NUMERIC

BUDGETS = (0.10, 0.20)


def reached_per_100(y, score, frac, rng=None):
    """Expected churners reached per 100 calls when the top `frac` of partners by score are called.
    Ties are averaged exactly (every tie-break order equally likely), so a constant score gives the base
    rate and the rule gets its expected value with no sampling noise. `rng` is accepted for compatibility."""
    y = np.asarray(y, dtype=float)
    score = np.asarray(score, dtype=float)
    n = len(y)
    k = max(1, int(round(frac * n)))
    order = np.argsort(-score, kind="stable")
    ys, ss = y[order], score[order]
    expected, taken, start = 0.0, 0, 0
    while start < n and taken < k:
        end = start
        while end < n and ss[end] == ss[start]:
            end += 1
        size = end - start
        take = min(size, k - taken)
        expected += ys[start:end].mean() * take      # expected positives from this tie group
        taken += take
        start = end
    return 100.0 * expected / k


def evaluate(y, scores, n_boot=1000, seed=SEED):
    """scores: dict policy -> score array ("random" should be a constant array).
    All arms use the SAME bootstrap resample in every draw, so differences are paired."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y)
    n = len(y)
    res = {}
    ci = lambda a: [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]
    for frac in BUDGETS:
        draws = {k: [] for k in scores}
        for _ in range(n_boot):
            i = rng.integers(0, n, n)
            for k, s in scores.items():
                draws[k].append(reached_per_100(y[i], s[i], frac))
        d = {k: np.array(v) for k, v in draws.items()}
        point = {k: reached_per_100(y, s, frac) for k, s in scores.items()}

        def diff(a, b):
            x = d[a] - d[b]
            return {"point": point[a] - point[b], "mean": float(x.mean()), "ci95": ci(x)}

        res[f"top_{int(frac * 100)}pct"] = {
            "calls_per_100_partners": int(round(frac * 100)),
            "policies": {k: {"churners_per_100_calls": point[k], "ci95": ci(d[k]),
                             "calls_per_churner_reached": 100.0 / point[k]} for k in scores},
            "paired_diff_logreg_minus_rule": diff("logistic_regression", "rule_no_autoship"),
            "paired_diff_logreg_minus_random": diff("logistic_regression", "random"),
            "paired_diff_rule_minus_random": diff("rule_no_autoship", "random"),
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
    ex = lambda b, k: res[b][k]["ci95"][0] <= 0 <= res[b][k]["ci95"][1]
    res["rule_ties_model_at_both_budgets"] = bool(all(ex(b, "paired_diff_logreg_minus_rule") for b in ("top_10pct", "top_20pct")))
    res["rule_beats_random_at_both_budgets"] = bool(all(res[b]["paired_diff_rule_minus_random"]["ci95"][0] > 0 for b in ("top_10pct", "top_20pct")))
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
            ax[0].bar(j + (i - 1) * w, v["churners_per_100_calls"], w, color=cols[i], label=nice_model(k) if j == 0 else None,
                      yerr=[[v["churners_per_100_calls"] - v["ci95"][0]], [v["ci95"][1] - v["churners_per_100_calls"]]],
                      capsize=3)
    ax[0].set_xticks([0, 1])
    ax[0].set_xticklabels(["Call top 10%", "Call top 20%"])
    ax[0].set(ylabel="Churners reached per 100 calls", title="Outreach policies, fixed budget (synthetic)")
    ax[0].legend(fontsize=8)
    wp = os.path.join(config.RESULTS, "window_results.json")
    if os.path.exists(wp):
        w_ = json.load(open(wp))
        labs = {"B_3m_same_join_cohorts": "3-month\nfeatures", "C_6m_same_join_cohorts": "6-month\nfeatures"}
        for j, (k, lab) in enumerate(labs.items()):
            for i, mdl in enumerate(["rule_no_autoship", "logistic_regression", "gradient_boosting"]):
                v = w_[k][mdl]
                ax[1].bar(j + (i - 1) * 0.25, v["roc_auc"], 0.25, color=["#d1495b", "#1b6ca8", "#2a9d8f"][i],
                          label=nice_model(mdl) if j == 0 else None,
                          yerr=[[v["roc_auc"] - v["roc_auc_ci95"][0]], [v["roc_auc_ci95"][1] - v["roc_auc"]]], capsize=3)
        ax[1].axhline(0.5, color="black", ls=":", lw=1)
        ax[1].set_xticks([0, 1])
        ax[1].set_xticklabels(list(labs.values()))
        ax[1].set(ylim=(0.4, 0.8), ylabel="ROC-AUC (95% CI)", title="Longer window? same join cohorts 9-11 (synthetic)")
        ax[1].legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(d, "decision_value.png"), dpi=130)
    plt.close()


if __name__ == "__main__":
    run()
