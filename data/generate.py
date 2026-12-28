"""Seeded SYNTHETIC data generator for partner retention analytics.

Everything here is made up. No real company, member or sales data is used.
Planted effects are documented in data/README.md and exposed as PLANTED so the
analysis can be checked against them.

Writes (raw, deliberately dirty):
  data/raw/partners.csv, data/raw/monthly.csv,
  data/raw/seminar_texts.csv (text only), data/raw/seminar_labels.csv (labels, scoring only)
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from seminar_templates import THEMES, render  # noqa: E402

N_MONTHS = 24            # calendar months 0..23  (2023-01 .. 2024-12)
START = pd.Timestamp("2023-01-01")

# Planted effects (log-odds of quitting in a given tenure month, and on sales).
PLANTED = {
    "churn": {
        "no_autoship": +0.9,
        "seminars_per_month_so_far": -0.35,
        "training_3plus_modules": -0.5,
        "log_team_size": -0.25,
        "sales_drop_per_log_unit": -0.8,   # a fall in log sales raises churn
        "theme_income_worries": +0.9,
        "theme_recruiting_pressure": +0.7,
        "theme_logistics_complaints": +0.3,
        "theme_community_mentoring": -0.6,
        "theme_success_stories": -0.3,
        "theme_product_knowledge": 0.0,
        "cohort_drift_per_month": +0.02,
    },
    "irrelevant_for_churn_and_tp": ["sponsor_depth", "region", "signup_channel", "age_band"],
    "sales": {"autoship": 0.40, "seminar": 0.10, "training_module": 0.12, "log_team": 0.15, "skill_latent": 0.5},
}
THEME_EFFECT = {t: PLANTED["churn"]["theme_" + t] for t in THEMES}


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def simulate(seed=42, n=5000, n_texts=600):
    rng = np.random.default_rng(seed)
    c = PLANTED["churn"]
    s_ = PLANTED["sales"]
    text_pids = set(rng.choice(n, size=n_texts, replace=False).tolist())
    text_theme = {p: THEMES[int(rng.integers(0, len(THEMES)))] for p in sorted(text_pids)}

    partners, rows = [], []
    for pid in range(n):
        j = int(rng.integers(0, N_MONTHS))
        e = rng.normal()             # engagement (latent)
        skill = rng.normal()         # unobserved skill (latent)
        depth = int(rng.integers(1, 7))
        region = str(rng.choice(["Seoul", "Busan", "Gyeonggi", "Daegu", "Incheon"]))
        channel = str(rng.choice(["event", "friend", "online", "other"]))
        age_band = str(rng.choice(["20s", "30s", "40s", "50s+"]))
        adopts = rng.random() < _sigmoid(0.2 + 0.6 * e)
        adopt_k = int(rng.integers(1, 9)) if adopts else 99
        sem_lambda = float(np.exp(-0.8 + 0.45 * e))
        train_rate = float(np.clip(0.25 + 0.10 * e, 0.05, 0.7))
        theme = text_theme.get(pid)
        theme_eff = THEME_EFFECT[theme] if theme else 0.0

        team, mods, sem_cum, prev_lpv = 0, 0, 0, None
        quit_k = None
        last_pvs = []
        for k in range(1, N_MONTHS - j + 1):
            auto = int(k >= adopt_k)
            sem = int(min(rng.poisson(sem_lambda), 6))
            sem_cum += sem
            mods = min(5, mods + int(rng.random() < train_rate))
            team += int(rng.poisson(np.exp(-1.6 + 0.5 * skill + 0.3 * e)))
            lpv = (4.0 + s_["autoship"] * auto + s_["seminar"] * sem + s_["training_module"] * mods
                   + s_["log_team"] * np.log1p(team) + s_["skill_latent"] * skill + 0.02 * k
                   + rng.normal(0, 0.35))
            pv = float(np.exp(lpv))
            rows.append((pid, j + k - 1, k, pv, auto, sem, mods, team))
            last_pvs.append(pv)
            diff = 0.0 if prev_lpv is None else float(np.clip(lpv - prev_lpv, -1.5, 1.5))
            prev_lpv = lpv
            if j + k <= N_MONTHS - 1:   # quit month must fall inside the window
                logit = (-3.75 + 0.4 * (k <= 6) + c["cohort_drift_per_month"] * j
                         + c["no_autoship"] * (1 - auto)
                         + c["seminars_per_month_so_far"] * (sem_cum / k)
                         + c["training_3plus_modules"] * (mods >= 3)
                         + c["log_team_size"] * np.log1p(team)
                         + c["sales_drop_per_log_unit"] * diff + theme_eff)
                if rng.random() < _sigmoid(logit):
                    quit_k = k
                    break
        mean_last = float(np.mean(last_pvs[-3:]))
        rank = ("Member" if mean_last < 100 else "Bronze" if mean_last < 200 else
                "Silver" if mean_last < 400 else "Gold" if mean_last < 800 else "Platinum")
        partners.append(dict(partner_id=pid, join_month=j, sponsor_depth=depth, region=region,
                             signup_channel=channel, age_band=age_band, rank=rank,
                             quit_month=(j + quit_k) if quit_k else np.nan,
                             _theme=theme))
    monthly = pd.DataFrame(rows, columns=["partner_id", "cal_month", "tenure", "pv", "autoship",
                                          "seminars", "training_modules", "team_size"])
    partners = pd.DataFrame(partners)
    texts = []
    for i, (pid, th) in enumerate(sorted(text_theme.items())):
        texts.append(dict(text_id=i, partner_id=pid, text=render(th, rng), theme=th))
    texts = pd.DataFrame(texts)
    texts = texts.sample(frac=1, random_state=seed).reset_index(drop=True)
    return partners.drop(columns="_theme"), monthly, texts


def _ym(m):
    return (START + pd.DateOffset(months=int(m))).strftime("%Y-%m")


def add_dirt(partners, monthly, texts, seed=42):
    """Apply realistic data-entry problems. Returns dirty copies."""
    rng = np.random.default_rng(seed + 1)
    p = partners.copy()
    m = monthly.copy()
    t = texts.copy()

    p["join_date"] = [(START + pd.DateOffset(months=int(x))).strftime("%Y-%m-01") for x in p.join_month]
    slash = rng.random(len(p)) < 0.03
    p.loc[slash, "join_date"] = p.loc[slash, "join_date"].str.replace("-", "/")
    p["quit_date"] = [(_ym(x) + "-01") if pd.notna(x) else "" for x in p.quit_month]
    p = p.drop(columns=["join_month", "quit_month"])
    region_var = {"Seoul": ["Seoul", "seoul", "SEOUL ", "Seoul"], "Busan": ["Busan", "busan", "Pusan"],
                  "Gyeonggi": ["Gyeonggi", "gyeonggi-do", "Gyeonggi "], "Daegu": ["Daegu", "daegu"],
                  "Incheon": ["Incheon", "incheon", "INCHEON"]}
    p["region"] = [region_var[r][int(rng.integers(0, len(region_var[r])))] if rng.random() < 0.15 else r
                   for r in p.region]
    rank_var = {"Member": ["member", "MEMBER "], "Bronze": ["bronze", "BRZ"], "Silver": ["silver ", "SLV"],
                "Gold": ["gold", " GOLD"], "Platinum": ["platinum", "PLAT"]}
    p["rank"] = [rank_var[r][int(rng.integers(0, 2))] if rng.random() < 0.12 else r for r in p["rank"]]
    p["sponsor_depth"] = p.sponsor_depth.astype(float)
    p.loc[rng.random(len(p)) < 0.02, "sponsor_depth"] = np.nan
    dup = p.sample(frac=0.02, random_state=seed)
    p = pd.concat([p, dup]).sample(frac=1, random_state=seed + 2).reset_index(drop=True)

    m["period"] = [_ym(x) for x in m.cal_month]
    m = m.drop(columns=["cal_month"])
    codes = {1: ["Y", "yes", "1", "TRUE"], 0: ["N", "no", "0", "FALSE"]}
    m["autoship"] = [codes[a][int(rng.integers(0, 4))] if rng.random() < 0.5 else a for a in m.autoship]
    m["autoship"] = m.autoship.astype(object)
    n = len(m)
    r = rng.random(n)
    m.loc[r < 0.02, "pv"] = np.nan
    m.loc[(r >= 0.02) & (r < 0.024), "pv"] *= -1
    m.loc[(r >= 0.024) & (r < 0.027), "pv"] *= 1000
    for col, pr in [("seminars", 0.02), ("training_modules", 0.02), ("team_size", 0.015), ("autoship", 0.02)]:
        m.loc[rng.random(n) < pr, col] = np.nan
    dup_m = m.sample(frac=0.015, random_state=seed + 3)
    m = pd.concat([m, dup_m]).sample(frac=1, random_state=seed + 4).reset_index(drop=True)

    labels = t[["text_id", "theme"]].copy()
    t = t.drop(columns="theme")
    t["text"] = t.text.astype(object)
    blank = rng.random(len(t)) < 0.02
    t.loc[blank, "text"] = ["  " if rng.random() < 0.5 else "" for _ in range(blank.sum())]
    t["text"] = [("  " + x + " ") if (isinstance(x, str) and rng.random() < 0.1) else x for x in t.text]
    t = pd.concat([t, t.sample(frac=0.015, random_state=seed + 5)]).reset_index(drop=True)
    return p, m, t, labels


def main(seed=42, out=None):
    out = out or os.path.join(os.environ.get("PRA_DATA", "data"), "raw")
    partners, monthly, texts = simulate(seed)
    p, m, t, labels = add_dirt(partners, monthly, texts, seed)
    os.makedirs(out, exist_ok=True)
    p.to_csv(f"{out}/partners.csv", index=False)
    m.to_csv(f"{out}/monthly.csv", index=False)
    t.to_csv(f"{out}/seminar_texts.csv", index=False)
    labels.to_csv(f"{out}/seminar_labels.csv", index=False)
    print(f"partners {len(p)} rows, monthly {len(m)} rows, texts {len(t)} rows -> {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    main(a.seed, a.out)
