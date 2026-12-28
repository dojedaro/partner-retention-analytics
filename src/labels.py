"""Human-readable names for models, policies and features (charts and dashboard)."""
MODEL = {
    "majority_baseline": "Majority baseline", "random": "Random", "rule_no_autoship": "Rule: no auto-ship",
    "rule_autoship": "Rule: auto-ship", "logistic_regression": "Logistic regression",
    "gradient_boosting": "Gradient boosting", "lr_behaviours": "Logistic regression (behaviours)",
    "lr_behaviours_plus_early_sales": "Logistic regression (behaviours + early sales)",
}
FEATURE = {
    "autoship_m3": "Auto-ship by month 3", "seminars_per_month": "Seminars per month",
    "training_modules_m3": "Training modules (m3)", "team_size_m3": "Team size (m3)",
    "pv_mean_m1_3": "Mean sales, months 1-3", "pv_log_trend": "Sales trend, months 1-3",
    "pv_last_change": "Sales change, last month", "sponsor_depth": "Sponsor depth",
    "random_noise": "Random noise", "region": "Region", "signup_channel": "Signup channel", "age_band": "Age band",
}


def model(k):
    return MODEL.get(k, k)


def feature(k):
    return FEATURE.get(k, k)
