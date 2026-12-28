"""TF-IDF + NMF topic modelling of the seminar texts, crude lexicon sentiment, and the link to churn.

Fitting uses ONLY the text. Hidden theme labels are loaded after the topics are fixed, and only for
scoring (score_topics) and for the 'what if the topics were perfect' reference row.
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from sklearn.decomposition import NMF
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

from src import config

K_TOPICS = 6          # fixed in advance: the business expects roughly six recurring themes
SEED = 42

POSITIVE = {"good", "glad", "excited", "inspired", "love", "friendly", "supportive", "confidence", "motivated",
            "growing", "stable", "helped", "useful", "encouragement", "friends", "success", "patiently",
            "steadily", "belonging", "referred", "happy", "great"}
NEGATIVE = {"worried", "frustrated", "disappointing", "pressure", "uncomfortable", "dread", "exhausting",
            "late", "damaged", "crashed", "slow", "headache", "confusing", "lower", "barely", "quitting",
            "unrealistic", "hurting", "complaint", "stock", "twice", "unstable", "problem", "worry"}


def fit_topics(texts, k=K_TOPICS, seed=SEED):
    vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), min_df=3, max_df=0.5, sublinear_tf=True)
    X = vec.fit_transform(texts)
    nmf = NMF(n_components=k, init="nndsvda", random_state=seed, max_iter=500)
    W = nmf.fit_transform(X)
    words = np.array(vec.get_feature_names_out())
    top = [words[np.argsort(-row)[:8]].tolist() for row in nmf.components_]
    return W.argmax(axis=1), W, top, X


def sentiment(text):
    toks = [t.strip(".,;!?").lower() for t in text.split()]
    if not toks:
        return 0.0
    pos = sum(t in POSITIVE for t in toks)
    neg = sum(t in NEGATIVE for t in toks)
    return (pos - neg) / np.sqrt(len(toks))


def score_topics(assign, labels, k=K_TOPICS, seed=SEED):
    """Compare topic assignments with hidden themes. Labels are used ONLY here."""
    labels = np.asarray(labels)
    classes = sorted(set(labels))
    ct = np.zeros((k, len(classes)))
    for a, l in zip(assign, labels):
        ct[a, classes.index(l)] += 1
    r, c = linear_sum_assignment(-ct)
    acc = ct[r, c].sum() / len(labels)
    mapping = {int(a): classes[b] for a, b in zip(r, c)}
    return {"ari": float(adjusted_rand_score(labels, assign)),
            "nmi": float(normalized_mutual_info_score(labels, assign)),
            "best_match_accuracy": float(acc)}, mapping, ct, classes


def random_baseline(labels, k=K_TOPICS, n=1000, seed=SEED):
    rng = np.random.default_rng(seed)
    labels = np.asarray(labels)
    ari, acc = [], []
    for _ in range(n):
        a = rng.integers(0, k, len(labels))
        s, _, _, _ = score_topics(a, labels, k)
        ari.append(s["ari"])
        acc.append(s["best_match_accuracy"])
    return {"ari_mean": float(np.mean(ari)), "ari_p95": float(np.percentile(ari, 95)),
            "best_match_accuracy_mean": float(np.mean(acc)), "best_match_accuracy_p95": float(np.percentile(acc, 95))}


def rate_table(df, group, n_boot=500, seed=SEED):
    """Quits per 100 partner-months by group, bootstrap 95% CI over partners; rate ratio vs everyone else."""
    rng = np.random.default_rng(seed)
    base = df.assign(g=df[group])
    rows = []
    for g, d in base.groupby("g"):
        rate = 100 * d.quit.sum() / d.months.sum()
        rest = base[base.g != g]
        rr = (d.quit.sum() / d.months.sum()) / (rest.quit.sum() / rest.months.sum())
        bs = []
        for _ in range(n_boot):
            i = rng.integers(0, len(d), len(d))
            j = rng.integers(0, len(rest), len(rest))
            bs.append((d.quit.to_numpy()[i].sum() / d.months.to_numpy()[i].sum()) /
                      (rest.quit.to_numpy()[j].sum() / rest.months.to_numpy()[j].sum()))
        rows.append({"group": g, "n_partners": len(d), "quits": int(d.quit.sum()), "partner_months": int(d.months.sum()),
                     "quits_per_100_partner_months": float(rate), "rate_ratio_vs_rest": float(rr),
                     "rr_ci_low": float(np.percentile(bs, 2.5)), "rr_ci_high": float(np.percentile(bs, 97.5))})
    return pd.DataFrame(rows)


def run():
    texts = pd.read_csv(config.processed("seminar_texts.csv"))
    p = pd.read_csv(config.processed("partners.csv"))
    m = pd.read_csv(config.processed("monthly.csv"))
    assign, W, top, X = fit_topics(texts.text.tolist())          # <- text only
    texts["topic"] = assign
    texts["sentiment"] = texts.text.map(sentiment)

    # ---- labels enter here, for scoring only ----
    lab = pd.read_csv(config.raw("seminar_labels.csv")).drop_duplicates("text_id")
    texts = texts.merge(lab, on="text_id", how="left")
    scores, mapping, ct, classes = score_topics(texts.topic, texts.theme)
    rand = random_baseline(texts.theme)
    km = KMeans(n_clusters=K_TOPICS, n_init=10, random_state=SEED).fit_predict(X)
    km_scores, _, _, _ = score_topics(km, texts.theme)
    sens = {}
    for k in (4, 5, 6, 7, 8):
        a, _, _, _ = fit_topics(texts.text.tolist(), k=k)
        sens[k] = float(adjusted_rand_score(texts.theme, a))
    majority_acc = float(texts.theme.value_counts(normalize=True).iloc[0])

    exposure = m.groupby("partner_id").size().rename("months")
    d = texts.merge(p[["partner_id", "quit_month"]], on="partner_id").merge(exposure, on="partner_id")
    d["quit"] = d.quit_month.notna().astype(int)
    d["topic_name"] = d.topic.map(lambda t: f"topic_{t}")
    by_topic = rate_table(d, "topic_name")
    by_topic["top_words"] = by_topic.group.map(lambda s: ", ".join(top[int(s.split("_")[1])][:6]))
    by_topic["best_match_theme"] = by_topic.group.map(lambda s: mapping[int(s.split("_")[1])])
    by_theme = rate_table(d, "theme")      # reference: what a perfect topic model would show
    sent_q = {"mean_sentiment_quit": float(d[d.quit == 1].sentiment.mean()),
              "mean_sentiment_stay": float(d[d.quit == 0].sentiment.mean()),
              "n_quit": int((d.quit == 1).sum()), "n_stay": int((d.quit == 0).sum())}
    by_theme_sent = d.groupby("theme").sentiment.mean().round(3).to_dict()

    planted_order_ok = {
        "income_worries_and_recruiting_pressure_above_average":
            bool(by_theme.set_index("group").loc[["income_worries", "recruiting_pressure"], "rate_ratio_vs_rest"].gt(1).all()),
        "community_mentoring_below_average":
            bool(by_theme.set_index("group").loc["community_mentoring", "rate_ratio_vs_rest"] < 1),
    }
    out = {"n_texts": int(len(texts)), "k_topics": K_TOPICS, "topic_scores": scores, "random_baseline": rand,
           "kmeans_tfidf_baseline": km_scores, "majority_theme_share": majority_acc,
           "ari_sensitivity_to_k": sens, "topic_top_words": {f"topic_{i}": w for i, w in enumerate(top)},
           "topic_to_best_matching_theme": {f"topic_{k}": v for k, v in mapping.items()},
           "confusion_rows_topic_cols_theme": {"themes": classes, "matrix": ct.astype(int).tolist()},
           "churn_by_topic": by_topic.round(4).to_dict(orient="records"),
           "churn_by_true_theme_reference": by_theme.round(4).to_dict(orient="records"),
           "sentiment_vs_quit": sent_q, "sentiment_by_theme": by_theme_sent,
           "planted_theme_effects_visible_in_true_themes": planted_order_ok}
    with open(config.result("nlp_results.json"), "w") as fh:
        json.dump(out, fh, indent=2)
    d[["text_id", "partner_id", "text", "topic", "sentiment", "quit", "months"]].to_csv(
        config.result("text_topics.csv"), index=False)
    plot(by_topic, top)
    print(json.dumps({k: out[k] for k in ("n_texts", "topic_scores", "random_baseline", "kmeans_tfidf_baseline",
                                           "ari_sensitivity_to_k", "topic_to_best_matching_theme",
                                           "sentiment_vs_quit", "planted_theme_effects_visible_in_true_themes")}, indent=2))
    print(by_topic.round(3).to_string())
    print(by_theme.round(3).to_string())
    return out


def plot(by_topic, top):
    import os
    t = by_topic.sort_values("quits_per_100_partner_months")
    fig, ax = plt.subplots(figsize=(9, 4))
    lab = [f"{g}: " + ", ".join(top[int(g.split('_')[1])][:3]) for g in t.group]
    ax.barh(lab, t.quits_per_100_partner_months, color="#1b6ca8")
    ax.set(title="Quits per 100 partner-months by seminar topic", xlabel="Quits per 100 partner-months")
    plt.tight_layout()
    plt.savefig(os.path.join("docs" if config.RESULTS == "results" else config.RESULTS, "nlp_topics_churn.png"), dpi=130)
    plt.close()


if __name__ == "__main__":
    run()
