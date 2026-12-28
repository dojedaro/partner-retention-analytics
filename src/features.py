"""Leak-free feature snapshot: only the first SNAP months of tenure are used."""
import numpy as np
import pandas as pd

SNAP = 3            # features use tenure months 1..3
HORIZON = (3, 5)    # label: last active month in 3..5, i.e. quits within the next 3 months
MAX_JOIN = 17       # later joiners have not been observed for 6 months

BEHAVIOUR = ["autoship_m3", "seminars_per_month", "training_modules_m3", "team_size_m3"]
SALES = ["pv_mean_m1_3", "pv_log_trend", "pv_last_change"]
IRRELEVANT = ["sponsor_depth", "region", "signup_channel", "age_band", "random_noise"]
NUMERIC = BEHAVIOUR + SALES + ["sponsor_depth", "random_noise"]
CATEGORICAL = ["region", "signup_channel", "age_band"]


def snapshot_features(partners, monthly, snap=SNAP, seed=42):
    """One row per partner who has a row at tenure == snap. Uses monthly rows with tenure <= snap only."""
    m = monthly[monthly.tenure <= snap]
    g = m.groupby("partner_id")
    n_rows = g.tenure.max()
    keep = n_rows[n_rows >= snap].index
    m = m[m.partner_id.isin(keep)].sort_values(["partner_id", "tenure"])
    last = m[m.tenure == snap].set_index("partner_id")
    first = m[m.tenure == 1].set_index("partner_id")
    prev = m[m.tenure == snap - 1].set_index("partner_id")
    gg = m.groupby("partner_id")
    f = pd.DataFrame({
        "autoship_m3": last.autoship,
        "seminars_per_month": gg.seminars.sum() / snap,
        "training_modules_m3": last.training_modules,
        "team_size_m3": last.team_size,
        "pv_mean_m1_3": gg.pv.mean(),
        "pv_log_trend": np.log(last.pv) - np.log(first.pv),
        "pv_last_change": np.log(last.pv) - np.log(prev.pv),
    }).loc[keep]
    f = f.join(partners.set_index("partner_id")[["join_month", "sponsor_depth", "region", "signup_channel", "age_band"]])
    rng = np.random.default_rng(seed)
    f["random_noise"] = rng.normal(size=len(f))   # control column: should not matter
    return f.reset_index()


def churn_labels(partners, features):
    """3-month churn label: partner quits (last active month) in tenure 3..5. Returns Series aligned to features."""
    p = partners.set_index("partner_id")
    q = (p.quit_month - p.join_month).reindex(features.partner_id).to_numpy()
    y = ((q >= HORIZON[0]) & (q <= HORIZON[1])).astype(int)
    return pd.Series(y, index=features.index, name="churn_3m")
