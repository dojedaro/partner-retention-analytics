"""Retention overview figure (matplotlib) and Kaplan-Meier style retention curves."""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import config


def retention_curves(p, m, group_col=None, max_tenure=12):
    """Share of partners still active after each tenure month (Kaplan-Meier, quits only).
    group_col: a per-partner 0/1 column in `m`-derived frame; None for everyone."""
    last = m.groupby("partner_id").tenure.max().rename("last")
    d = p.set_index("partner_id")[["quit_month", "join_month"]].join(last, how="inner")
    d["quit"] = d.quit_month.notna()
    if group_col:
        a = m[m.tenure == 3].set_index("partner_id").autoship.rename("g")
        d = d.join(a, how="left")
    else:
        d["g"] = 0
    out = {}
    for g, dd in d.dropna(subset=["g"]).groupby("g"):
        s, curve = 1.0, []
        for k in range(1, max_tenure + 1):
            at_risk = (dd["last"] >= k).sum()
            events = ((dd["last"] == k) & dd.quit).sum()
            s *= 1 - (events / at_risk if at_risk else 0)
            curve.append(s)
        out[int(g)] = curve
    return out


def make_overview(p, m, out_png):
    curves = retention_curves(p, m, group_col=True)
    f = p.copy()
    last = m.groupby("partner_id").tenure.max()
    f = f[f.partner_id.isin(last.index)]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    x = np.arange(1, 13)
    ax[0].plot(x, curves[1], color="#1b6ca8", label="Auto-ship by month 3")
    ax[0].plot(x, curves[0], color="#d1495b", label="No auto-ship by month 3")
    ax[0].set(title="Retention by tenure month (synthetic data)", xlabel="Tenure month",
              ylabel="Share still active", ylim=(0, 1.02))
    ax[0].legend()
    cohort = f.groupby("join_month").quit_month.apply(lambda s: s.notna().mean())
    ax[1].bar(cohort.index, cohort.values, color="#8d99ae")
    ax[1].set(title="Share who quit within the window, by join cohort",
              xlabel="Join month (0 = Jan 2023)", ylabel="Share quit (older cohorts have longer exposure)")
    plt.tight_layout()
    os.makedirs(os.path.dirname(out_png) or ".", exist_ok=True)
    plt.savefig(out_png, dpi=130)
    plt.close()
    return curves


def run():
    p = pd.read_csv(config.processed("partners.csv"))
    m = pd.read_csv(config.processed("monthly.csv"))
    d = "docs" if config.RESULTS == "results" else config.RESULTS
    make_overview(p, m, os.path.join(d, "retention_overview.png"))


if __name__ == "__main__":
    run()
