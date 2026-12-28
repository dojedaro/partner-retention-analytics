"""Run the FROZEN round-1 NMF pipeline (k=6, src/nlp.py fit_topics) on an independently written text set.

Input: data/holdout_texts_independent.csv with columns id,text,theme. Nothing here changes the pipeline
parameters. Labels are used only for scoring. A TF-IDF + logistic regression with 5-fold CV is added as a
supervised upper reference, and K-means and random assignment as baselines.
"""
import json
import sys

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline

from src import config
from src.nlp import K_TOPICS, SEED, fit_topics, random_baseline, score_topics

PATH = "data/holdout_texts_independent.csv"


def run(path=PATH):
    df = pd.read_csv(path)
    df["text"] = df.text.fillna("").astype(str).str.strip()
    df = df[df.text != ""].drop_duplicates("id").reset_index(drop=True)
    assign, W, top, X = fit_topics(df.text.tolist())            # text only
    s, mapping, ct, classes = score_topics(assign, df.theme)
    km = KMeans(n_clusters=K_TOPICS, n_init=10, random_state=SEED).fit_predict(X)
    ks, _, _, _ = score_topics(km, df.theme)
    rb = random_baseline(df.theme)
    clf = make_pipeline(TfidfVectorizer(stop_words="english", ngram_range=(1, 2), min_df=2, sublinear_tf=True),
                        LogisticRegression(max_iter=2000))
    pred = cross_val_predict(clf, df.text, df.theme, cv=StratifiedKFold(5, shuffle=True, random_state=SEED))
    out = {"n_texts": int(len(df)), "n_themes": int(df.theme.nunique()),
           "nmf_k6": s, "kmeans_tfidf": ks, "random_baseline": rb,
           "supervised_tfidf_logreg_5fold_accuracy": float(accuracy_score(df.theme, pred)),
           "majority_share": float(df.theme.value_counts(normalize=True).iloc[0]),
           "topic_top_words": {f"topic_{i}": w for i, w in enumerate(top)},
           "topic_to_best_matching_theme": {f"topic_{k}": v for k, v in mapping.items()},
           "confusion_rows_topic_cols_theme": {"themes": classes, "matrix": ct.astype(int).tolist()}}
    with open(config.result("nlp_holdout_results.json"), "w") as fh:
        json.dump(out, fh, indent=2)
    print(json.dumps({k: out[k] for k in out if k not in ("confusion_rows_topic_cols_theme",)}, indent=2))
    return out


if __name__ == "__main__":
    run(sys.argv[1] if len(sys.argv) > 1 else PATH)
