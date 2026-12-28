"""Run the whole pipeline end to end: generate -> clean -> churn -> top performers -> nlp -> figures."""
import os
import sys

sys.path.insert(0, "data")
import generate  # noqa: E402

from src import churn, clean, config, decision, figures, memo_numbers, nlp, top_performers, window  # noqa: E402


def main(seed=42):
    generate.main(seed)
    clean.run()
    churn.run()
    top_performers.run()
    nlp.run()
    figures.run()
    window.run()
    decision.run()
    memo_numbers.run()
    # the independent holdout text test is run separately: python -m src.nlp_holdout


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 42)
