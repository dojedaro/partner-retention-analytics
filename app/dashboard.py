"""Streamlit dashboard over the saved results. Run: streamlit run app/dashboard.py
All data is SYNTHETIC. Run `python -m src.run_all` first to create results/ and data/processed/."""
import json
import os
import sys

import pandas as pd
import streamlit as st

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src.figures import retention_curves  # noqa: E402
from src.labels import feature as nice_feature, model as nice_model  # noqa: E402

R = os.path.join(ROOT, "results")
D = os.path.join(ROOT, "data", "processed")

NICE = {"roc_auc": "ROC-AUC", "pr_auc": "PR-AUC", "precision_at_top10pct": "Precision, top 10%",
        "recall_at_top10pct": "Recall, top 10%", "lift_at_top10pct": "Lift, top 10%", "brier": "Brier score",
        "model": "Model", "feature": "Feature", "tp_mean": "Top performers: mean", "other_mean": "Others: mean",
        "cohens_d": "Effect size (Cohen's d)", "ci_low": "CI low", "ci_high": "CI high",
        "odds_ratio_per_sd": "Odds ratio per +1 SD", "n_partners": "Partners", "top_words": "Top words",
        "quits_per_100_partner_months": "Quits per 100 partner-months", "rate_ratio_vs_rest": "Rate ratio vs rest",
        "rr_ci_low": "Ratio CI low", "rr_ci_high": "Ratio CI high", "group": "Topic", "text": "Text",
        "sentiment": "Sentiment", "quit": "Quit (1 = yes)"}


def show(df, **kw):
    df = df.rename(columns=NICE).copy()
    for c in df.columns:
        if df[c].dtype == object:
            df[c] = df[c].fillna("")
    st.dataframe(df, hide_index=True, width="stretch", **kw)


st.set_page_config(page_title="Partner retention analytics (synthetic data)", layout="wide")
st.title("Partner retention analytics")
st.warning("All data in this dashboard is SYNTHETIC. It is a portfolio exercise, not real member or company data.")

if not os.path.exists(os.path.join(R, "churn_results.json")):
    st.error("No results found. Run `python -m src.run_all` first.")
    st.stop()

churn = json.load(open(os.path.join(R, "churn_results.json")))
tp = json.load(open(os.path.join(R, "tp_results.json")))
nl = json.load(open(os.path.join(R, "nlp_results.json")))

# Top Performers leads (the strongest result). PRA_TAB_ORDER=retention only serves to screenshot the other tab.
if os.environ.get("PRA_TAB_ORDER") == "retention":
    t1, t2, t3 = st.tabs(["Retention", "Top Performers", "Seminar Voice"])
else:
    t2, t1, t3 = st.tabs(["Top Performers", "Retention", "Seminar Voice"])

with t1:
    st.subheader("3-month churn prediction (train on early cohorts, test on later cohorts)")
    sp = churn["split"]
    c = st.columns(3)
    c[0].metric("Train / test partners", f"{sp['n_train']} / {sp['n_test']}")
    c[1].metric("Test churn rate", f"{sp['test_churn_rate']:.1%}")
    c[2].metric("Best ROC-AUC (test)", f"{max(v['roc_auc'] for v in churn['metrics'].values()):.3f}")
    keep = ["roc_auc", "pr_auc", "precision_at_top10pct", "recall_at_top10pct", "lift_at_top10pct", "brier"]
    rows = [{"model": nice_model(k), **{kk: round(v[kk], 3) for kk in keep}} for k, v in churn["metrics"].items()]
    df_m = pd.DataFrame(rows).astype({"brier": object})
    df_m.loc[df_m.model == nice_model("rule_no_autoship"), "brier"] = "n/a"
    show(df_m)
    st.caption("Brier score is n/a for the rule (a 0/1 flag is not a probability). For the rule, top-10% figures are an "
               "average over random draws from the 78% of partners it flags.")
    dec_path = os.path.join(R, "decision_results.json")
    if os.path.exists(dec_path):
        dec = json.load(open(dec_path))
        st.markdown("**Decision value: churners reached per 100 calls (95% CI)**")
        drows = []
        for b, lab in (("top_10pct", "Call top 10%"), ("top_20pct", "Call top 20%")):
            for k, v in dec[b]["policies"].items():
                drows.append({"Budget": lab, "Policy": nice_model(k),
                              "Churners per 100 calls": round(v["churners_per_100_calls"], 1),
                              "CI low": round(v["ci95"][0], 1), "CI high": round(v["ci95"][1], 1)})
        st.dataframe(pd.DataFrame(drows), hide_index=True, width="stretch")
        st.image(os.path.join(ROOT, "docs", "decision_value.png"))
    p = pd.read_csv(os.path.join(D, "partners.csv"))
    m = pd.read_csv(os.path.join(D, "monthly.csv"))
    curves = retention_curves(p, m, group_col=True)
    st.markdown("**Retention by tenure month (synthetic)**")
    st.line_chart(pd.DataFrame({"Auto-ship by month 3": curves[1], "No auto-ship by month 3": curves[0]},
                               index=pd.Index(range(1, 13), name="Tenure month")),
                  x_label="Tenure month", y_label="Share of partners still active")
    img = os.path.join(ROOT, "docs", "churn_model.png")
    if os.path.exists(img):
        st.image(img, caption="ROC, calibration and permutation importance on the test cohorts (synthetic)")
    sc = pd.read_csv(os.path.join(R, "churn_test_scores.csv")).sort_values("risk_lr", ascending=False)
    top = sc.head(max(1, int(0.1 * len(sc))))[["partner_id", "join_month", "risk_lr", "churned_3m"]]
    st.markdown("**Highest-risk 10% of test partners (logistic regression score)**")
    show(top.rename(columns={"partner_id": "Partner", "join_month": "Join month", "risk_lr": "Risk score",
                             "churned_3m": "Quit within 3 months (1 = yes)"}).round(3))
    st.caption(f"Share of these who really quit: {top.churned_3m.mean():.1%} (all test partners: "
               f"{sc.churned_3m.mean():.1%}). The one-line rule 'no auto-ship' does about as well.")

with t2:
    st.subheader("Top performers (TP) vs everyone else, first 3 months of tenure")
    st.write(tp["definition"])
    prof = pd.DataFrame(tp["profile"]).drop(columns=["ci_excludes_zero", "planted_driver"])
    prof["feature"] = prof.feature.map(nice_feature)
    show(prof.round(3))
    img = os.path.join(ROOT, "docs", "tp_profile.png")
    if os.path.exists(img):
        st.image(img)
    st.markdown("**Explainable model (logistic regression), odds ratio per +1 SD**")
    orr = pd.DataFrame(tp["odds_ratios_behaviours_model"]).drop(columns=["planted_driver"])
    orr["feature"] = orr.feature.map(nice_feature)
    show(orr.round(3))
    st.markdown("**Test metrics vs baselines**")
    mt = pd.DataFrame(tp["metrics"]).T.round(3).reset_index().rename(columns={"index": "model"})
    mt["model"] = mt.model.map(nice_model)
    mt = mt.rename(columns={"roc_auc": "ROC-AUC", "pr_auc": "PR-AUC", "precision_at_top10pct": "Precision, top 10%",
                            "recall_at_top10pct": "Recall, top 10%", "lift_at_top10pct": "Lift, top 10%"})
    show(mt)

with t3:
    st.subheader("Seminar and feedback texts: topics, sentiment, churn")
    s = nl["topic_scores"]
    hp = os.path.join(R, "nlp_holdout_results.json")
    hacc = json.load(open(hp))["nmf_k6"]["best_match_accuracy"] if os.path.exists(hp) else None
    st.write(f"Topic recovery on the project's own templated texts: ARI {s['ari']:.2f}, best-match accuracy "
             f"{s['best_match_accuracy']:.2f} (random {nl['random_baseline']['best_match_accuracy_mean']:.2f}). "
             + (f"On 360 harder independent texts the same pipeline gets accuracy {hacc:.2f} (see README), so treat "
                "these theme-quit ratios as a test of the method on easy text." if hacc is not None else ""))
    by = pd.DataFrame(nl["churn_by_topic"])
    show(by[["group", "top_words", "n_partners", "quits_per_100_partner_months",
             "rate_ratio_vs_rest", "rr_ci_low", "rr_ci_high"]].round(2))
    img = os.path.join(ROOT, "docs", "nlp_topics_churn.png")
    if os.path.exists(img):
        st.image(img)
    texts = pd.read_csv(os.path.join(R, "text_topics.csv"))
    topic = st.selectbox("Browse texts in topic", sorted(texts.topic.unique()))
    show(texts[texts.topic == topic][["text", "sentiment", "quit"]].head(25).round(2))
