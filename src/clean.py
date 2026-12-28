"""Cleaning of the raw (dirty) synthetic tables. Every fix is counted and logged.

Fills are causal (forward-looking information is never used to repair a past
value) so that cleaning cannot leak the future into early-tenure features.
"""
import json
import os

import numpy as np
import pandas as pd

from src import config

START = pd.Timestamp("2023-01-01")
PV_MAX = 5000.0   # documented valid range of monthly personal volume: 0..5000
RANKS = ["Member", "Bronze", "Silver", "Gold", "Platinum"]
RANK_MAP = {"member": "Member", "bronze": "Bronze", "brz": "Bronze", "silver": "Silver", "slv": "Silver",
            "gold": "Gold", "platinum": "Platinum", "plat": "Platinum"}
REGION_MAP = {"seoul": "Seoul", "busan": "Busan", "pusan": "Busan", "gyeonggi": "Gyeonggi",
              "gyeonggi-do": "Gyeonggi", "daegu": "Daegu", "incheon": "Incheon"}
AUTO_MAP = {"y": 1, "yes": 1, "1": 1, "1.0": 1, "true": 1, "n": 0, "no": 0, "0": 0, "0.0": 0, "false": 0}


def _month_index(series):
    d = pd.to_datetime(series.astype(str).str.replace("/", "-"), errors="coerce")
    return (d.dt.year - START.year) * 12 + (d.dt.month - START.month)


def clean_partners(df, log):
    n0 = len(df)
    df = df.drop_duplicates(subset="partner_id", keep="first").copy()
    log["partners_duplicates_removed"] = n0 - len(df)
    slashes = int(df.join_date.astype(str).str.contains("/").sum())
    log["partners_join_dates_reformatted"] = slashes
    df["join_month"] = _month_index(df.join_date)
    df["quit_month"] = _month_index(df.quit_date.replace("", np.nan).dropna()).reindex(df.index)
    raw_region = df.region.astype(str)
    df["region"] = raw_region.str.strip().str.lower().map(REGION_MAP)
    log["partners_region_codes_normalised"] = int((df.region != raw_region).sum())
    raw_rank = df["rank"].astype(str)
    df["rank"] = raw_rank.str.strip().str.lower().map(RANK_MAP)
    log["partners_rank_codes_normalised"] = int((df["rank"] != raw_rank).sum())
    log["partners_unmapped_region_or_rank"] = int(df.region.isna().sum() + df["rank"].isna().sum())
    log["partners_sponsor_depth_missing_filled_median"] = int(df.sponsor_depth.isna().sum())
    df["sponsor_depth"] = df.sponsor_depth.fillna(df.sponsor_depth.median())
    return df.drop(columns=["join_date", "quit_date"]).reset_index(drop=True)


def clean_monthly(df, partners, log):
    n0 = len(df)
    df = df.copy()
    df["cal_month"] = _month_index(df.period + "-01")
    df = df.drop_duplicates(subset=["partner_id", "cal_month"], keep="first")
    log["monthly_duplicates_removed"] = n0 - len(df)
    df = df.merge(partners[["partner_id", "join_month"]], on="partner_id", how="inner")
    df["tenure"] = df.cal_month - df.join_month + 1
    df = df.sort_values(["partner_id", "tenure"]).reset_index(drop=True)

    raw = df.autoship.astype(str).str.strip().str.lower()
    df["autoship"] = raw.map(AUTO_MAP)
    log["monthly_autoship_codes_normalised"] = int((~raw.isin(["0", "1", "0.0", "1.0", "nan"])).sum())

    neg = df.pv < 0
    big = df.pv > PV_MAX
    log["monthly_pv_negative_set_missing"] = int(neg.sum())
    log["monthly_pv_above_range_set_missing"] = int(big.sum())
    df.loc[neg | big, "pv"] = np.nan

    log["monthly_missing_before"] = {c: int(df[c].isna().sum())
                                     for c in ["pv", "autoship", "seminars", "training_modules", "team_size"]}
    g = df.groupby("partner_id")
    # causal repairs: only past values of the same partner are used
    df["pv"] = g.pv.ffill()
    first_med = df.loc[df.tenure == 1, "pv"].median()
    df["pv"] = df.pv.fillna(first_med)
    df["autoship"] = df.groupby("partner_id").autoship.ffill().fillna(0).astype(int)
    df["autoship"] = df.groupby("partner_id").autoship.cummax()   # adoption is sticky in this business model
    df["training_modules"] = df.groupby("partner_id").training_modules.ffill().fillna(0)
    df["training_modules"] = df.groupby("partner_id").training_modules.cummax().astype(int)
    df["team_size"] = df.groupby("partner_id").team_size.ffill().fillna(0)
    df["team_size"] = df.groupby("partner_id").team_size.cummax().astype(int)
    df["seminars"] = df.seminars.fillna(0).astype(int)
    log["monthly_missing_after"] = {c: int(df[c].isna().sum()) for c in log["monthly_missing_before"]}
    return df[["partner_id", "cal_month", "tenure", "pv", "autoship", "seminars",
               "training_modules", "team_size"]]


def clean_texts(df, log):
    n0 = len(df)
    df = df.drop_duplicates(subset="text_id").copy()
    log["texts_duplicates_removed"] = n0 - len(df)
    df["text"] = df.text.fillna("").astype(str).str.strip()
    blank = df.text == ""
    log["texts_blank_removed"] = int(blank.sum())
    return df[~blank].reset_index(drop=True)


def run(raw=None, out=None, log_path=None):
    raw = raw or os.path.join(config.DATA, "raw")
    out = out or os.path.join(config.DATA, "processed")
    log_path = log_path or config.result("cleaning_log.json")
    log = {}
    p = clean_partners(pd.read_csv(raw + "/partners.csv"), log)
    m = clean_monthly(pd.read_csv(raw + "/monthly.csv"), p, log)
    t = clean_texts(pd.read_csv(raw + "/seminar_texts.csv"), log)
    log["rows_after"] = {"partners": len(p), "monthly": len(m), "texts": len(t)}
    os.makedirs(out, exist_ok=True)
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    p.to_csv(out + "/partners.csv", index=False)
    m.to_csv(out + "/monthly.csv", index=False)
    t.to_csv(out + "/seminar_texts.csv", index=False)
    with open(log_path, "w") as f:
        json.dump(log, f, indent=2)
    print(json.dumps(log, indent=2))
    return p, m, t, log


if __name__ == "__main__":
    run()
