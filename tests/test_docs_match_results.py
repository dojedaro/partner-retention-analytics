"""Every number in README.md and reports/executive_memo.md that comes from results/ must match the JSON.
Checks key numbers: formatted values from results/*.json must appear in the documents."""
import json
import os

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load(name):
    return json.load(open(os.path.join(ROOT, "results", name)))


def text(path):
    return open(os.path.join(ROOT, path), encoding="utf-8").read()


@pytest.fixture(scope="module")
def docs():
    return {"README.md": text("README.md"), "memo": text("reports/executive_memo.md")}


def pct1(x):
    """Percent with one decimal, rounding half up (the docs round that way)."""
    return f"{int(x * 1000 + 0.5 + 1e-9) / 10:.1f}%"


def has(doc, s):
    assert s in doc, f"missing in doc: {s!r}"


def test_decision_numbers(docs):
    d = load("decision_results.json")
    for b in ("top_10pct", "top_20pct"):
        for k, v in d[b]["policies"].items():
            s = f"{v['churners_per_100_calls']:.1f} ({v['ci95'][0]:.1f}-{v['ci95'][1]:.1f})"
            has(docs["README.md"], s)
        for k in ("paired_diff_rule_minus_random", "paired_diff_logreg_minus_rule", "paired_diff_logreg_minus_random"):
            x = d[b][k]
            has(docs["README.md"], f"{x['point']:+.1f} ({x['ci95'][0]:.1f} to {x['ci95'][1]:.1f})")
    r = d["top_10pct"]["policies"]["rule_no_autoship"]
    has(docs["memo"], f"{r['churners_per_100_calls']:.1f} churners per 100 calls (95% CI {r['ci95'][0]:.1f} to {r['ci95'][1]:.1f})")
    x = d["top_10pct"]["paired_diff_rule_minus_random"]
    has(docs["memo"], f"{x['point']:.1f} churners per 100 calls ({x['ci95'][0]:.1f} to {x['ci95'][1]:.1f})")


def test_window_numbers(docs):
    w = load("window_results.json")
    for setup, r in w.items():
        models = ("logistic_regression",) if setup.startswith("A_") else ("logistic_regression", "gradient_boosting", "rule_no_autoship")
        for mdl in models:
            v = r[mdl]
            s = (f"{v['roc_auc']:.3f} ({v['roc_auc_ci95'][0]:.3f}-{v['roc_auc_ci95'][1]:.3f}) | "
                 f"{v['precision_top10']:.3f} ({v['precision_top10_ci95'][0]:.3f}-{v['precision_top10_ci95'][1]:.3f})")
            has(docs["README.md"], s)
        has(docs["README.md"], f"{r['n_train']:,} / {r['n_test']:,}")


def test_top_performer_numbers(docs):
    t = load("tp_results.json")
    for r in t["profile"]:
        if r["feature"] in ("team_size_m3", "training_modules_m3", "seminars_per_month", "sponsor_depth", "random_noise"):
            has(docs["README.md"], f"{r['cohens_d']:.2f} | {r['ci_low']:.2f} to {r['ci_high']:.2f}")
    for k, v in t["metrics"].items():
        has(docs["README.md"], f"{v['roc_auc']:.3f} | {v['pr_auc']:.3f} | {v['precision_at_top10pct']:.3f}")
    for o in t["odds_ratios_behaviours_model"]:
        if o["planted_driver"]:
            has(docs["README.md"], f"{o['odds_ratio_per_sd']:.2f} ({o['ci_low']:.2f}-{o['ci_high']:.2f})")
    d = {r["feature"]: r for r in t["profile"]}
    has(docs["memo"], f"effect sizes {d['seminars_per_month']['cohens_d']:.2f} and {d['training_modules_m3']['cohens_d']:.2f}")
    has(docs["README.md"], f"{t['n']:,} partners, {t['n_tp']} TP")


def test_churn_numbers(docs):
    c = load("churn_results.json")
    for k in ("logistic_regression", "gradient_boosting"):
        v = c["metrics"][k]
        has(docs["README.md"], f"{v['roc_auc']:.3f} (CI {v['roc_auc_ci95'][0]:.3f}-{v['roc_auc_ci95'][1]:.3f})")
        has(docs["README.md"], f"{v['pr_auc']:.3f} | {v['precision_at_top10pct']:.3f} | {v['recall_at_top10pct']:.3f}")
    has(docs["README.md"], f"{pct1(c['split']['test_churn_rate'])}")
    has(docs["README.md"], f"{c['calibration']['logistic_regression']['ece']:.2f} logistic")
    has(docs["memo"], f"ROC-AUC {c['metrics']['logistic_regression']['roc_auc']:.2f} on later cohorts")
    pi = {r["feature"]: r["mean_auc_drop"] for r in c["permutation_importance"]["logistic_regression"]}
    has(docs["README.md"], f"auto-ship (AUC drop {pi['autoship_m3']:.3f})")
    has(docs["README.md"], f"team size ({pi['team_size_m3']:.3f})")


def test_memo_numbers_and_autoship(docs):
    m = load("memo_numbers.json")
    a = {r["autoship_m3"]: r for r in m["churn_by_autoship"]}
    t = {r["autoship_m3"]: r for r in m["churn_by_autoship_test_cohorts"]}
    for doc in ("README.md", "memo"):
        has(docs[doc], f"{pct1(a[1]['mean'])}")
        has(docs[doc], f"{pct1(a[0]['mean'])}")
    has(docs["README.md"], f"{pct1(t[1]['mean'])}")
    has(docs["README.md"], f"{pct1(t[0]['mean'])}")
    has(docs["README.md"], f"{m['n_eligible']:,}")
    has(docs["memo"], f"{pct1(m['overall_3m_churn'])}")
    ret = m["retention_month_12_by_autoship_m3"]
    has(docs["memo"], f"{ret['autoship']:.0%}")
    has(docs["memo"], f"{ret['no_autoship']:.0%}")
    s = {r["sem_group"]: r["mean"] for r in m["churn_by_seminars"]}
    has(docs["memo"], f"{pct1(s['none'])}")
    has(docs["memo"], f"{pct1(s['more_than_1'])}")


def test_nlp_numbers(docs):
    n = load("nlp_results.json")
    names = {"income_worries": "Income worries", "recruiting_pressure": "Recruiting pressure",
             "logistics_complaints": "Logistics complaints", "product_knowledge": "Product knowledge",
             "success_stories": "Success stories", "community_mentoring": "Community and mentoring"}
    for r in n["churn_by_topic"]:
        s = (f"| {names[r['best_match_theme']]} | {r['n_partners']} | {r['quits_per_100_partner_months']:.1f} | "
             f"{r['rate_ratio_vs_rest']:.2f} ({r['rr_ci_low']:.2f}-{r['rr_ci_high']:.2f}) |")
        has(docs["README.md"], s)
    inc = [r for r in n["churn_by_topic"] if r["best_match_theme"] == "income_worries"][0]
    has(docs["memo"], f"(95% interval {inc['rr_ci_low']:.1f} to {inc['rr_ci_high']:.1f})")
    has(docs["README.md"], f"{n['sentiment_vs_quit']['mean_sentiment_quit']:.2f} for partners who quit")


def test_holdout_numbers(docs):
    h = load("nlp_holdout_results.json")
    has(docs["README.md"], f"{h['nmf_k6']['ari']:.3f} | {h['nmf_k6']['best_match_accuracy']:.3f}")
    has(docs["README.md"], f"{h['kmeans_tfidf']['ari']:.3f} | {h['kmeans_tfidf']['best_match_accuracy']:.3f}")
    has(docs["README.md"], f"{h['supervised_tfidf_logreg_5fold_accuracy']:.3f}")
    has(docs["README.md"], f"{h['random_baseline']['best_match_accuracy_mean']:.3f} (95th percentile {h['random_baseline']['best_match_accuracy_p95']:.3f})")
    has(docs["memo"], f"{h['nmf_k6']['best_match_accuracy']:.2f} accuracy")
