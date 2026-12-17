"""Reproduce the 10,000 synthetic rows from the assignment PDF."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

RANDOM_STATE = 42
N_SAMPLES = 10_000


def generate():
    # RandomState keeps the ordering and samples from the supplied np.random.seed code.
    rng = np.random.RandomState(RANDOM_STATE)
    frame = pd.DataFrame({
        "age": rng.randint(20, 70, N_SAMPLES),
        "annual_income": rng.normal(5000, 2000, N_SAMPLES).round(0),
        "spending_score": rng.randint(1, 100, N_SAMPLES),
        "debt_ratio": rng.uniform(0, 1, N_SAMPLES).round(2),
        "credit_card_count": rng.randint(1, 10, N_SAMPLES),
        "overdue_count_6m": rng.poisson(0.5, N_SAMPLES),
    })
    frame["annual_income"] = frame["annual_income"].clip(lower=1500)
    frame["credit_score"] = (
        300 + (frame["annual_income"] / 100) * 3 - frame["overdue_count_6m"] * 50
        - frame["debt_ratio"] * 100 + rng.normal(0, 30, N_SAMPLES)
    ).clip(0, 1000).round(0)
    threshold = frame["credit_score"].quantile(0.15)
    frame["is_overdue"] = np.where((frame["credit_score"] < threshold) & (rng.rand(N_SAMPLES) > 0.2), 1, 0)
    return frame.sample(frac=1, random_state=RANDOM_STATE).reset_index(drop=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("finance_data.csv"))
    args = parser.parse_args()
    frame = generate()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.output, index=False)
    print(f"{len(frame):,} rows, positive rate {frame.is_overdue.mean():.2%} → {args.output}")
