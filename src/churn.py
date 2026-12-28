"""3-month churn prediction with a time-based split.

Split by join cohort: train on cohorts 0..8, drop cohorts 9..11 (gap), test on cohorts 12..17.
Train labels are fully known by calendar month 14, test snapshots start at month 14+, so
nothing from the test period is used to build or label training rows.
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src import config
from src.labels import feature as nice_feature, model as nice_model
from src.features import CATEGORICAL, MAX_JOIN, NUMERIC, churn_labels, snapshot_features

TRAIN_MAX_JOIN = 8
TEST_MIN_JOIN = 12
TOP_FRAC = 0.10
SEED = 42

# planted churn drivers (feature -> expected sign of the coefficient on churn)
PLANTED_SIGN = {"autoship_m3": -1, "seminars_per_month": -1, "training_modules_m3": -1,
                "team_size_m3": -1, "pv_last_change": -1}
IRRELEVANT = ["sponsor_depth", "region", "signup_channel", "age_band", "random_noise"]


def load():
    p = pd.read_csv(config.processed("partners.csv"))
    m = pd.read_csv(config.processed("monthly.csv"))
    return p, m


def build_dataset(p, m):
    f = snapshot_features(p, m)
    f = f[f.join_month <= MAX_JOIN].reset_index(drop=True)
    y = churn_labels(p, f)
    return f, y


def time_split(f):
    tr = (f.join_month <= TRAIN_MAX_JOIN).to_numpy()
    te = (f.join_month >= TEST_MIN_JOIN).to_numpy()
    return tr, te


def make_preprocessor():
    return ColumnTransformer([("num", StandardScaler(), NUMERIC),
                              ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL)])


def make_models():
    return {
        "logistic_regression": Pipeline([("pre", make_preprocessor()),
                                         ("clf", LogisticRegression(max_iter=1000, C=1.0))]),
        "gradient_boosting": Pipeline([("pre", make_preprocessor()),
                                       ("clf", GradientBoostingClassifier(
                                           n_estimators=150, max_depth=3, learning_rate=0.05,
                                           subsample=0.8, random_state=SEED))]),
    }


def top_k_metrics(y, score, frac=TOP_FRAC, draws=200, seed=SEED):
    """Precision / recall / lift in the top `frac` of partners by score.
    Ties are broken at random (averaged over `draws`), so a constant score gets the base rate."""
    y = np.asarray(y)
    score = np.asarray(score, dtype=float)
    k = max(1, int(round(frac * len(y))))
    rng = np.random.default_rng(seed)
    n_draws = draws if len(np.unique(score)) < len(y) else 1
    tps = []
    for _ in range(n_draws):
        order = np.lexsort((rng.random(len(y)), -score))[:k]
        tps.append(y[order].sum())
    tp = float(np.mean(tps))
    prec = tp / k
    rec = tp / max(1, int(y.sum()))
    return prec, rec, prec / max(y.mean(), 1e-9)


def calibration_table(y, score, bins=5):
    df = pd.DataFrame({"y": y, "s": score})
    df["bin"] = pd.qcut(df.s.rank(method="first"), bins, labels=False)
    t = df.groupby("bin").agg(mean_predicted=("s", "mean"), observed_rate=("y", "mean"), n=("y", "size"))
    ece = float((t.n * (t.mean_predicted - t.observed_rate).abs()).sum() / t.n.sum())
    return t.reset_index(), ece


def score_all(y, score, prevalence_train=None):
    prec, rec, lift = top_k_metrics(y, score)
    return {"roc_auc": float(roc_auc_score(y, score)), "pr_auc": float(average_precision_score(y, score)),
            "precision_at_top10pct": prec, "recall_at_top10pct": rec, "lift_at_top10pct": lift,
            "brier": float(brier_score_loss(y, np.clip(score, 0, 1)))}


def bootstrap_auc(y, score, n=500, seed=SEED):
    rng = np.random.default_rng(seed)
    y = np.asarray(y)
    out = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() == y[i].max():
            continue
        out.append(roc_auc_score(y[i], score[i]))
    return [float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))]


def run():
    p, m = load()
    f, y = build_dataset(p, m)
    tr, te = time_split(f)
    Xtr, ytr, Xte, yte = f[tr], y[tr].to_numpy(), f[te], y[te].to_numpy()
    cols = NUMERIC + CATEGORICAL

    scores = {}
    scores["majority_baseline"] = np.full(len(yte), ytr.mean())
    # single rule: partners without auto-ship are flagged (ties broken by a stable order)
    scores["rule_no_autoship"] = (1 - Xte.autoship_m3.to_numpy()).astype(float)
    fitted = {}
    for name, model in make_models().items():
        model.fit(Xtr[cols], ytr)
        fitted[name] = model
        scores[name] = model.predict_proba(Xte[cols])[:, 1]

    metrics = {k: score_all(yte, v) for k, v in scores.items()}
    flagged = scores["rule_no_autoship"] == 1
    metrics["rule_no_autoship"]["flagged_share"] = float(flagged.mean())
    metrics["rule_no_autoship"]["precision_of_flagged_group"] = float(yte[flagged].mean())
    metrics["rule_no_autoship"]["recall_of_flagged_group"] = float(yte[flagged].sum() / max(1, yte.sum()))
    for k in ("logistic_regression", "gradient_boosting"):
        metrics[k]["roc_auc_ci95"] = bootstrap_auc(yte, scores[k])

    calib = {}
    for k in ("logistic_regression", "gradient_boosting"):
        t, ece = calibration_table(yte, scores[k])
        calib[k] = {"ece": ece, "bins": t.round(4).to_dict(orient="records")}

    # permutation importance (drop in ROC-AUC on the test cohorts)
    imp_out = {}
    for k, model in fitted.items():
        r = permutation_importance(model, Xte[cols], yte, scoring="roc_auc", n_repeats=20, random_state=SEED)
        imp = pd.DataFrame({"feature": cols, "mean_auc_drop": r.importances_mean, "std": r.importances_std})
        imp = imp.sort_values("mean_auc_drop", ascending=False).reset_index(drop=True)
        imp["rank"] = np.arange(1, len(imp) + 1)
        imp_out[k] = imp
    # coefficient signs from logistic regression (standardised numerics)
    lr = fitted["logistic_regression"]
    names = lr.named_steps["pre"].get_feature_names_out()
    coefs = dict(zip([n.split("__", 1)[1] for n in names], lr.named_steps["clf"].coef_[0].round(4)))

    recovery = {}
    for k, imp in imp_out.items():
        top5 = imp.feature.head(5).tolist()
        planted_in_top5 = [f_ for f_ in PLANTED_SIGN if f_ in top5]
        irr_rows = imp[imp.feature.isin(IRRELEVANT)]
        recovery[k] = {
            "top5_features": top5,
            "planted_drivers_in_top5": planted_in_top5,
            "n_planted_in_top5": len(planted_in_top5),
            "max_irrelevant_auc_drop": float(irr_rows.mean_auc_drop.max()),
            "irrelevant_ranks": {r.feature: int(r["rank"]) for _, r in irr_rows.iterrows()},
        }
    recovery["lr_sign_matches_planted"] = {f_: bool(np.sign(coefs[f_]) == s) for f_, s in PLANTED_SIGN.items()}
    recovery["lr_coefficients"] = {f_: float(coefs[f_]) for f_ in NUMERIC}

    out = {
        "split": {"train_cohorts": f"join_month <= {TRAIN_MAX_JOIN}", "gap": "join_month 9..11 dropped",
                  "test_cohorts": f"join_month {TEST_MIN_JOIN}..{MAX_JOIN}",
                  "n_train": int(tr.sum()), "n_test": int(te.sum()),
                  "train_churn_rate": float(ytr.mean()), "test_churn_rate": float(yte.mean())},
        "metrics": metrics, "calibration": calib, "recovery": recovery,
        "permutation_importance": {k: v.round(5).to_dict(orient="records") for k, v in imp_out.items()},
    }
    with open(config.result("churn_results.json"), "w") as fh:
        json.dump(out, fh, indent=2)
    plot(yte, scores, calib, imp_out)
    # save test-set risk scores for the dashboard
    sc = Xte[["partner_id", "join_month"]].copy()
    sc["risk_gb"] = scores["gradient_boosting"]
    sc["risk_lr"] = scores["logistic_regression"]
    sc["churned_3m"] = yte
    sc.to_csv(config.result("churn_test_scores.csv"), index=False)
    print(json.dumps({"split": out["split"], "metrics": metrics, "recovery": recovery}, indent=2))
    return out


def plot(yte, scores, calib, imp_out):
    from sklearn.metrics import roc_curve
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.6))
    for k, c in [("logistic_regression", "#1b6ca8"), ("gradient_boosting", "#d1495b"), ("rule_no_autoship", "#8d99ae")]:
        fpr, tpr, _ = roc_curve(yte, scores[k])
        ax[0].plot(fpr, tpr, color=c, label=f"{nice_model(k)} (AUC {roc_auc_score(yte, scores[k]):.2f})")
    ax[0].plot([0, 1], [0, 1], "k:", lw=1)
    ax[0].set(title="ROC, later cohorts (synthetic)", xlabel="False positive rate", ylabel="True positive rate")
    ax[0].legend(fontsize=8)
    for k, c in [("logistic_regression", "#1b6ca8"), ("gradient_boosting", "#d1495b")]:
        t = pd.DataFrame(calib[k]["bins"])
        ax[1].plot(t.mean_predicted, t.observed_rate, "o-", color=c, label=nice_model(k))
    mx = max(ax[1].get_xlim()[1], ax[1].get_ylim()[1])
    ax[1].plot([0, mx], [0, mx], "k:", lw=1)
    ax[1].set(title="Calibration, 5 bins (synthetic)", xlabel="Mean predicted risk", ylabel="Observed churn rate")
    ax[1].legend(fontsize=8)
    imp = imp_out["gradient_boosting"].sort_values("mean_auc_drop")
    colors = ["#d1495b" if f in PLANTED_SIGN else "#8d99ae" for f in imp.feature]
    ax[2].barh([nice_feature(f_) for f_ in imp.feature], imp.mean_auc_drop, xerr=imp["std"], color=colors)
    ax[2].set(title="Permutation importance (synthetic)", xlabel="Drop in test ROC-AUC (red = planted driver)")
    plt.tight_layout()
    import os
    os.makedirs("docs", exist_ok=True)
    plt.savefig(os.path.join("docs" if config.RESULTS == "results" else config.RESULTS, "churn_model.png"), dpi=130)
    plt.close()


if __name__ == "__main__":
    run()
