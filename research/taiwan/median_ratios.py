"""Exploratory monthly bill and payment amounts relative to prior medians."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px

from research.feature_eda import fold_diagnostics
from research.taiwan.eda import _validate
from research.taiwan.features import (
    BILL_COLUMNS, PAYMENT_COLUMNS, RAW_COLUMNS, TRAILING_MONTHS, build_features, raw_view,
)


MEDIAN_RATIO_COLUMNS = tuple(
    f"{family}_ratio_to_prior3_median_{month}"
    for family in ("bill", "payment")
    for month in TRAILING_MONTHS
)


def _trailing_amounts(frame):
    raw = raw_view(frame)
    measures = {}
    for family, columns in (("bill", BILL_COLUMNS), ("payment", PAYMENT_COLUMNS)):
        amounts = raw.loc[:, list(columns)]
        for offset, month in enumerate(TRAILING_MONTHS):
            name = f"{family}_ratio_to_prior3_median_{month}"
            trailing = amounts.iloc[:, offset + 1:offset + 4]
            measures[name] = (
                amounts.iloc[:, offset], trailing.median(axis=1, skipna=False),
            )
    return measures


def _ratios(measures, index):
    ratios = pd.DataFrame({
        name: current.div(reference.where(reference > 0))
        for name, (current, reference) in measures.items()
    }, index=index)
    return ratios.where(np.isfinite(ratios))


def median_ratios(frame):
    """Return six ratios preserving signed bills and requiring positive medians."""
    return _ratios(_trailing_amounts(frame), frame.index)


def run(path, out):
    dev = pd.read_csv(
        path, usecols=["id", "group", "fold", "y", *RAW_COLUMNS],
        dtype={"id": str, "group": str},
    ).sort_values("id").reset_index(drop=True)
    _validate(dev)
    out.mkdir(parents=True, exist_ok=True)
    measures = _trailing_amounts(dev)
    ratios = _ratios(measures, dev.index)
    data = pd.concat([dev[["id", "group", "fold"]], raw_view(dev), build_features(dev), ratios], axis=1)
    data.to_csv(out / "median_ratio_dev_x.csv", index=False)
    availability = []
    for name, (current, reference) in measures.items():
        value = ratios[name]
        available = value.notna()
        availability.append({
            "feature": name, "n": len(dev), "events": int(dev["y"].sum()),
            "available_n": value.count(), "available_events": int(dev.loc[available, "y"].sum()),
            "missing_current_n": int(current.isna().sum()),
            "missing_reference_n": int(reference.isna().sum()),
            "zero_reference_n": int(reference.eq(0).sum()),
            "negative_reference_n": int(reference.lt(0).sum()),
            "negative_ratio_n": int(value.lt(0).sum()), "zero_ratio_n": int(value.eq(0).sum()),
            "p01": value.quantile(.01), "median": value.median(),
            "p99": value.quantile(.99), "max": value.max(),
        })
    summary = pd.DataFrame(availability)
    summary["coverage"] = summary["available_n"] / summary["n"]
    summary.to_csv(out / "median_ratio_availability.csv", index=False)
    # A higher bill relative to its own history is a candidate stress signal.
    # Both liquid funds and outstanding balance can raise a payment amount.
    directions = {name: 1 for name in MEDIAN_RATIO_COLUMNS if name.startswith("bill_")}
    scores, profiles = fold_diagnostics(ratios, dev["y"], dev["fold"], directions)
    scores.to_csv(out / "median_ratio_factor_folds.csv", index=False)
    profiles.to_csv(out / "median_ratio_woe_folds.csv", index=False)
    chart = px.scatter(
        profiles, x="woe_train", y="bad_rate_valid", color="feature", size="valid_n",
        hover_data=["fold", "bin", "train_n", "valid_n", "valid_events"],
        title="Prior-median ratios: validation event rate vs training WOE",
    )
    chart.write_html(out / "median_ratio_diagnostics.html", include_plotlyjs=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dev", type=Path, default=Path("data/taiwan/dev.csv"))
    parser.add_argument("--out", type=Path, default=Path("results/taiwan/features"))
    args = parser.parse_args()
    run(args.dev, args.out)
