# 3 actions to cut partner churn

Note: this memo is based on SYNTHETIC data from a portfolio exercise. It shows how an analysis would be reported, not facts about any real organisation.

## Bottom line
In the synthetic data, 17.4% of partners who reach month 3 quit within the next 3 months (3,268 partners, `results/memo_numbers.json`).
Predictive models are only modestly better than a coin flip at picking who will quit (ROC-AUC 0.57 on later cohorts, against 0.57 for the simple rule "no auto-ship"; `results/churn_results.json`).

**Decision value:** if the team can phone only 10% of new partners, calling those without auto-ship reaches 21.6 churners per 100 calls (95% CI 18.9 to 24.3), logistic regression 20.5 (13.4 to 29.5), and random calling 18.9 (16.7 to 21.2) (`results/decision_results.json`). The rule beats random by 2.7 churners per 100 calls (1.6 to 3.8); the model is not distinguishable from the rule. So a one-line rule is as good as the model, and the saving is that no model needs to be built, run or maintained for this purpose. Using 6 months of behaviour instead of 3 did not clearly improve prediction (`results/window_results.json`). We therefore recommend acting on the broad patterns below, not on a model-driven call list.

## Action 1. Get new partners onto auto-ship in their first 3 months
3-month churn is 9.5% for partners on auto-ship by month 3 and 19.5% for those who are not (all cohorts, 3,268 partners). At month 12, 82% of the auto-ship group is still active versus 66% of the others. 79% of partners have not adopted auto-ship by month 3, so the reachable group is large. Caution: auto-ship partners may also be the more engaged ones, so a pilot with a control group is needed before we count on the full gap.

## Action 2. Make the first 3 months a seminar-and-training path
Churn falls with seminars attended: 18.9% with none, 17.3% with up to one a month, 13.6% with more than one a month. Partners with 3 or more training modules done churn at 8.6% against 17.6% (only 81 partners, so treat as a signal, not a measure). Among top performers, early seminar attendance and training completion are both higher than among others (effect sizes 0.50 and 0.59, `results/tp_results.json`).

## Action 3. Listen to what partners write after seminars, and make income expectations clear
Topic analysis of 589 seminar texts finds six themes. Partners whose text is about income worries quit at 11.9 per 100 partner-months, and about recruiting pressure at 9.7, against 2.7 for community and mentoring and 2.9 for success stories (`results/nlp_results.json`). Income-worries texts have 2.6 times the quit rate of everyone else (95% interval 1.9 to 3.7). Caution: this text is simple and self-written; on 360 harder independent texts the topic model reached only 0.37 accuracy (random 0.22), so real text would give noisier themes. Suggested steps: clearer income examples at seminars, a clear message on what is expected from partners in team calls, and a mentor for every new partner.

## What we do not know
- The prediction models are weak; they should not be used to single out partners.
- These are associations in simulated data. Real data would need a controlled pilot, and checks for self-selection.
- One test period (6 join cohorts), and results move with the split.
