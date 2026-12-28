import os
import re

import numpy as np
import pandas as pd
import pytest

import generate as gen
from seminar_templates import CORE, THEMES, render
from src import churn, clean, features, nlp


@pytest.fixture(scope="module")
def sim():
    p, m, t = gen.simulate(seed=3, n=1500, n_texts=200)
    return p, m, t


@pytest.fixture(scope="module")
def dirty(sim, tmp_path_factory):
    p, m, t = sim
    dp, dm, dt, labels = gen.add_dirt(p, m, t, seed=3)
    d = tmp_path_factory.mktemp("raw")
    dp.to_csv(d / "p.csv", index=False)
    dm.to_csv(d / "m.csv", index=False)
    dt.to_csv(d / "t.csv", index=False)
    return pd.read_csv(d / "p.csv"), pd.read_csv(d / "m.csv"), pd.read_csv(d / "t.csv")


@pytest.fixture(scope="module")
def cleaned(dirty):
    log = {}
    p = clean.clean_partners(dirty[0], log)
    m = clean.clean_monthly(dirty[1], p, log)
    t = clean.clean_texts(dirty[2], log)
    return p, m, t, log


def test_generation_reproducible_with_seed():
    a = gen.simulate(seed=5, n=300, n_texts=40)
    b = gen.simulate(seed=5, n=300, n_texts=40)
    c = gen.simulate(seed=6, n=300, n_texts=40)
    for x, y in zip(a, b):
        pd.testing.assert_frame_equal(x, y)
    assert not a[1].pv.equals(c[1].pv)


def test_dirt_is_present_in_raw(dirty):
    p, m, t = dirty
    assert p.partner_id.duplicated().sum() > 0
    assert m.duplicated(["partner_id", "period"]).sum() > 0
    assert (m.pv < 0).sum() > 0 and (m.pv > clean.PV_MAX).sum() > 0
    assert m.pv.isna().sum() > 0


def test_cleaning_fixes_duplicates_ranges_and_codes(cleaned, sim):
    p, m, t, log = cleaned
    assert not p.partner_id.duplicated().any()
    assert len(p) == len(sim[0])
    assert not m.duplicated(["partner_id", "cal_month"]).any()
    assert m.pv.between(0, clean.PV_MAX).all()
    assert m.drop(columns=[]).isna().sum().sum() == 0
    assert set(m.autoship.unique()) <= {0, 1}
    assert set(p["rank"]) <= set(clean.RANKS)
    assert set(p.region) <= {"Seoul", "Busan", "Gyeonggi", "Daegu", "Incheon"}
    assert log["monthly_pv_negative_set_missing"] > 0 and log["partners_duplicates_removed"] > 0
    assert (t.text.str.strip() != "").all()


def test_cleaning_recovers_join_month(cleaned, sim):
    p, _, _, _ = cleaned
    truth = sim[0].set_index("partner_id").join_month
    got = p.set_index("partner_id").join_month
    assert (got.sort_index() == truth.sort_index()).all()


def test_cleaning_is_causal(dirty):
    """Blanking everything after tenure month 3 must not change cleaned tenure 1-3 values."""
    p = clean.clean_partners(dirty[0], {})
    base = clean.clean_monthly(dirty[1], p, {})
    mod = dirty[1].copy()
    cal = clean._month_index(mod.period + "-01")
    jm = p.set_index("partner_id").join_month.reindex(mod.partner_id).to_numpy()
    late = ((cal - jm + 1) > 3).to_numpy()
    mod.loc[late, ["pv", "autoship", "team_size", "training_modules"]] = np.nan
    alt = clean.clean_monthly(mod, p, {})
    k = base.merge(alt, on=["partner_id", "cal_month"], suffixes=("_a", "_b"))
    early = k[k.tenure_a <= 3]
    for c in ["pv", "autoship", "team_size", "training_modules"]:
        assert (early[c + "_a"] == early[c + "_b"]).all(), c


def test_snapshot_features_do_not_use_future(cleaned):
    p, m, _, _ = cleaned
    f1 = features.snapshot_features(p, m)
    m2 = m.copy()
    rng = np.random.default_rng(0)
    late = m2.tenure > features.SNAP
    m2.loc[late, "pv"] = rng.uniform(1, 4000, late.sum())
    m2.loc[late, "autoship"] = 1 - m2.loc[late, "autoship"]
    m2.loc[late, "seminars"] = 99
    f2 = features.snapshot_features(p, m2)
    pd.testing.assert_frame_equal(f1, f2)


def test_labels_match_quit_months(cleaned):
    p, m, _, _ = cleaned
    f = features.snapshot_features(p, m)
    y = features.churn_labels(p, f)
    q = (p.set_index("partner_id").quit_month - p.set_index("partner_id").join_month).reindex(f.partner_id).to_numpy()
    expect = ((q >= 3) & (q <= 5)).astype(int)
    assert (y.to_numpy() == expect).all()
    assert y.sum() > 0


def test_time_split_is_strictly_ordered_and_label_safe():
    # train labels run until join+6 (= month 14); the first test snapshot is at month TEST_MIN_JOIN+3
    assert churn.TRAIN_MAX_JOIN < churn.TEST_MIN_JOIN
    assert churn.TRAIN_MAX_JOIN + 6 <= churn.TEST_MIN_JOIN + features.SNAP
    p, m, _ = gen.simulate(seed=3, n=1500, n_texts=10)
    f = features.snapshot_features(p, m)
    tr, te = churn.time_split(f.assign(join_month=f.join_month))
    assert f.join_month[tr].max() < f.join_month[te].min()


def test_top_k_metrics():
    y = np.array([1] * 10 + [0] * 90)
    perfect = np.r_[np.ones(10), np.zeros(90)] + np.random.default_rng(0).random(100) * 1e-3
    prec, rec, lift = churn.top_k_metrics(y, perfect)
    assert prec == 1.0 and rec == 1.0 and lift == pytest.approx(10.0)
    prec, rec, lift = churn.top_k_metrics(y, np.zeros(100))
    assert prec == pytest.approx(0.10, abs=0.03)   # constant score = base rate


def test_calibration_of_calibrated_scores():
    rng = np.random.default_rng(1)
    s = rng.uniform(0.02, 0.5, 20000)
    y = (rng.random(20000) < s).astype(int)
    t, ece = churn.calibration_table(y, s)
    assert ece < 0.02 and len(t) == 5


def test_models_beat_chance_on_later_cohorts():
    p, m, _ = gen.simulate(seed=11, n=3000, n_texts=10)
    f = features.snapshot_features(p, m)
    f = f[f.join_month <= features.MAX_JOIN].reset_index(drop=True)
    y = features.churn_labels(p, f)
    tr, te = churn.time_split(f)
    from sklearn.metrics import roc_auc_score
    model = churn.make_models()["logistic_regression"]
    model.fit(f[tr][features.NUMERIC + features.CATEGORICAL], y[tr])
    s = model.predict_proba(f[te][features.NUMERIC + features.CATEGORICAL])[:, 1]
    assert roc_auc_score(y[te], s) > 0.55


def test_topic_scoring_permutation_invariant_and_random_near_zero():
    labels = np.repeat(np.arange(6), 30)
    perm = np.array([3, 0, 5, 1, 2, 4])[labels]
    s, mapping, _, _ = nlp.score_topics(perm, labels)
    assert s["ari"] == pytest.approx(1.0) and s["best_match_accuracy"] == pytest.approx(1.0)
    r = nlp.random_baseline(labels, n=50)
    assert abs(r["ari_mean"]) < 0.02


def test_topic_fit_uses_text_only_and_finds_structure():
    rng = np.random.default_rng(0)
    texts, labels = [], []
    for i in range(240):
        th = THEMES[i % 6]
        texts.append(render(th, rng))
        labels.append(th)
    assign, W, top, _ = nlp.fit_topics(texts, k=6)
    s, _, _, _ = nlp.score_topics(assign, labels)
    assert s["ari"] > 0.5
    assert len(top) == 6


def test_sentiment_lexicon_sign():
    assert nlp.sentiment("I love the supportive community and I am excited") > 0
    assert nlp.sentiment("I am worried and frustrated about the late damaged order") < 0
    assert nlp.sentiment("") == 0.0


def test_templates_have_six_themes_and_are_deterministic():
    assert len(THEMES) == 6 and all(len(CORE[t]) >= 6 for t in THEMES)
    a = render("income_worries", np.random.default_rng(1))
    b = render("income_worries", np.random.default_rng(1))
    assert a == b and len(a) > 20


def test_no_real_company_names_in_repository():
    """Scans text files for 1- and 2-word sequences whose SHA-256 (lowercased, letters and digits only) is on a
    blocklist. The blocklist stores hashes only, so no name appears in the repository."""
    import hashlib
    blocked = {
        "690b341416ce8731e497286ed094e0f031aacadac92632ef407a8c50b41a054f",
        "4b4b835fab6f1101006bfec1e67c301beb7b9bad4779d9b996bf2051b9cd23f1",
        "83821188faa547834fda4e6e97caa2d38eb7da76eb6464851eaf588c05a5621c",
        "1b360937648dd4bf96950488fca5e24d105d4788343429de1ef70f856070a375",
        "7c686116d63d2110a245eb21b2af781be847b017bb6b03b220c0839e3cf1f8e4",
    }
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    for dp, dn, fn in os.walk(root):
        dn[:] = [d for d in dn if d not in {".git", "__pycache__", ".pytest_cache", "data_dev", "results_dev"}]
        for f in fn:
            if f.endswith((".py", ".md", ".yml", ".csv", ".json", ".txt")):
                txt = open(os.path.join(dp, f), encoding="utf-8", errors="ignore").read().lower()
                words = re.findall(r"[a-z0-9]+", txt)
                grams = set(words) | {" ".join(words[i:i + 2]) for i in range(len(words) - 1)} \
                    | {"".join(words[i:i + 2]) for i in range(len(words) - 1)}
                for g in grams:
                    assert hashlib.sha256(g.encode()).hexdigest() not in blocked, f


# ---------------- round 2 ----------------
from src import decision, window  # noqa: E402


def test_six_month_features_do_not_use_future(cleaned):
    p, m, _, _ = cleaned
    f1 = features.snapshot_features(p, m, snap=6)
    m2 = m.copy()
    late = m2.tenure > 6
    rng = np.random.default_rng(1)
    m2.loc[late, "pv"] = rng.uniform(1, 4000, late.sum())
    m2.loc[late, "seminars"] = 50
    m2.loc[late, "team_size"] = 999
    f2 = features.snapshot_features(p, m2, snap=6)
    pd.testing.assert_frame_equal(f1, f2)
    assert len(f1) < len(features.snapshot_features(p, m, snap=3))   # fewer partners survive to month 6


def test_window_setups_are_label_safe_and_bad_split_is_caught():
    for c in window.SETUPS.values():
        window.assert_label_safe(c["snap"], c["train_max"], c["test_min"])
    with pytest.raises(AssertionError):
        window.assert_label_safe(6, 8, 9)


def test_window_labels_use_correct_horizon(cleaned):
    p, m, _, _ = cleaned
    f = features.snapshot_features(p, m, snap=6)
    y = window.labels(p, f, 6)
    q = (p.set_index("partner_id").quit_month - p.set_index("partner_id").join_month).reindex(f.partner_id).to_numpy()
    assert (y.to_numpy() == ((q >= 6) & (q <= 8)).astype(int)).all()


def test_decision_reached_per_100_and_random_policy():
    rng = np.random.default_rng(0)
    y = np.array([1] * 20 + [0] * 180)
    perfect = y + rng.random(200) * 1e-3
    assert decision.reached_per_100(y, perfect, 0.10, rng) == pytest.approx(100.0)
    res = decision.evaluate(y, {"random": np.zeros(200), "rule_no_autoship": np.zeros(200),
                                "logistic_regression": perfect}, n_boot=100)
    b = res["top_10pct"]
    assert b["policies"]["random"]["churners_per_100_calls"] == pytest.approx(10.0, abs=3)
    assert b["policies"]["logistic_regression"]["churners_per_100_calls"] == pytest.approx(100.0)
    lo, hi = b["policies"]["random"]["ci95"]
    assert lo <= 10.0 + 3 and hi >= 10.0 - 3
    assert b["paired_diff_logreg_minus_random"]["ci95"][0] > 0     # a perfect policy clearly beats random
