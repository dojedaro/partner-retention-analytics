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

R = os.path.join(ROOT, "results")
D = os.path.join(ROOT, "data", "processed")

st.set_page_config(page_title="Partner retention analytics (synthetic data)", layout="wide")
st.title("Partner retention analytics")
st.warning("All data in this dashboard is SYNTHETIC. It is a portfolio exercise, not real member or company data.")

if not os.path.exists(os.path.join(R, "churn_results.json")):
    st.error("No results found. Run `python -m src.run_all` first.")
    st.stop()

churn = json.load(open(os.path.join(R, "churn_results.json")))
tp = json.load(open(os.path.join(R, "tp_results.json")))
nl = json.load(open(os.path.join(R, "nlp_results.json")))

t1, t2, t3 = st.tabs(["Retention", "Top Performers", "Seminar Voice"])

with t1:
    st.subheader("3-month churn prediction (train on early cohorts, test on later cohorts)")
    sp = churn["split"]
    c = st.columns(3)
    c[0].metric("Train / test partners", f"{sp['n_train']} / {sp['n_test']}")
    c[1].metric("Test churn rate", f"{sp['test_churn_rate']:.1%}")
    c[2].metric("Best ROC-AUC (test)", f"{max(v['roc_auc'] for v in churn['metrics'].values()):.3f}")
    rows = [{"model": k, **{kk: round(vv, 3) for kk, vv in v.items() if isinstance(vv, float)}}
            for k, v in churn["metrics"].items()]
    st.dataframe(pd.DataFrame(rows), use_container_width=True)
    dec_path = os.path.join(R, "decision_results.json")
    if os.path.exists(dec_path):
        dec = json.load(open(dec_path))
        st.markdown("**Decision value: churners reached per 100 calls (95% CI)**")
        drows = []
        for b in ("top_10pct", "top_20pct"):
            for k, v in dec[b]["policies"].items():
                drows.append({"budget": b, "policy": k, "churners_per_100_calls": round(v["churners_per_100_calls"], 1),
                              "ci_low": round(v["ci95"][0], 1), "ci_high": round(v["ci95"][1], 1)})
        st.dataframe(pd.DataFrame(drows), use_container_width=True)
        st.image(os.path.join(ROOT, "docs", "decision_value.png"))
    p = pd.read_csv(os.path.join(D, "partners.csv"))
    m = pd.read_csv(os.path.join(D, "monthly.csv"))
    curves = retention_curves(p, m, group_col=True)
    st.line_chart(pd.DataFrame({"Auto-ship by month 3": curves[1], "No auto-ship by month 3": curves[0]},
                               index=range(1, 13)))
    img = os.path.join(ROOT, "docs", "churn_model.png")
    if os.path.exists(img):
        st.image(img, caption="ROC, calibration and permutation importance on the test cohorts")
    sc = pd.read_csv(os.path.join(R, "churn_test_scores.csv")).sort_values("risk_gb", ascending=False)
    st.markdown("**Highest-risk 10% of test partners (gradient boosting score)**")
    top = sc.head(max(1, int(0.1 * len(sc))))
    st.dataframe(top, use_container_width=True)
    st.caption(f"Share of these who really quit in months 4-6: {top.churned_3m.mean():.1%}")

with t2:
    st.subheader("Top performers (TP) vs everyone else, first 3 months of tenure")
    st.write(tp["definition"])
    prof = pd.DataFrame(tp["profile"])
    st.dataframe(prof.round(3), use_container_width=True)
    img = os.path.join(ROOT, "docs", "tp_profile.png")
    if os.path.exists(img):
        st.image(img)
    st.markdown("**Explainable model (logistic regression), odds ratio per +1 SD**")
    st.dataframe(pd.DataFrame(tp["odds_ratios_behaviours_model"]).round(3), use_container_width=True)
    st.markdown("**Test metrics vs baselines**")
    st.dataframe(pd.DataFrame(tp["metrics"]).T.round(3), use_container_width=True)

with t3:
    st.subheader("Seminar and feedback texts: topics, sentiment, churn")
    s = nl["topic_scores"]
    st.write(f"Topic recovery vs hidden themes: ARI {s['ari']:.3f}, best-match accuracy {s['best_match_accuracy']:.3f} "
             f"(random baseline accuracy {nl['random_baseline']['best_match_accuracy_mean']:.3f}).")
    by = pd.DataFrame(nl["churn_by_topic"])
    st.dataframe(by[["group", "top_words", "n_partners", "quits_per_100_partner_months",
                     "rate_ratio_vs_rest", "rr_ci_low", "rr_ci_high"]].round(2), use_container_width=True)
    img = os.path.join(ROOT, "docs", "nlp_topics_churn.png")
    if os.path.exists(img):
        st.image(img)
    texts = pd.read_csv(os.path.join(R, "text_topics.csv"))
    topic = st.selectbox("Browse texts in topic", sorted(texts.topic.unique()))
    st.dataframe(texts[texts.topic == topic][["text", "sentiment", "quit"]].head(25), use_container_width=True)
