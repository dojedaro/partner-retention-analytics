"""Descriptive numbers quoted in reports/executive_memo.md (all computed from the saved pipeline output)."""
import json

import pandas as pd

from src import config
from src.churn import build_dataset, load
from src.figures import retention_curves


def run():
    p, m = load()
    f, y = build_dataset(p, m)
    f = f.assign(y=y)
    out = {"n_eligible": int(len(f)), "overall_3m_churn": float(f.y.mean())}
    out["churn_by_autoship"] = f.groupby("autoship_m3").y.agg(["mean", "size"]).round(4).reset_index().to_dict("records")
    f["sem_group"] = pd.cut(f.seminars_per_month, [-1, 0.01, 1.01, 99], labels=["none", "up_to_1_per_month", "more_than_1"])
    out["churn_by_seminars"] = f.groupby("sem_group", observed=True).y.agg(["mean", "size"]).round(4).reset_index().astype({"sem_group": str}).to_dict("records")
    f["train_group"] = (f.training_modules_m3 >= 3).map({True: "3_plus_modules", False: "under_3_modules"})
    out["churn_by_training"] = f.groupby("train_group").y.agg(["mean", "size"]).round(4).reset_index().to_dict("records")
    from src.churn import time_split
    _, te = time_split(f)
    out["churn_by_autoship_test_cohorts"] = f[te].groupby("autoship_m3").y.agg(["mean", "size"]).round(4).reset_index().to_dict("records")
    c = retention_curves(p, m, group_col=True)
    out["retention_month_12_by_autoship_m3"] = {"autoship": round(c[1][11], 4), "no_autoship": round(c[0][11], 4)}
    out["share_without_autoship_m3"] = float((f.autoship_m3 == 0).mean())
    with open(config.result("memo_numbers.json"), "w") as fh:
        json.dump(out, fh, indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    run()
