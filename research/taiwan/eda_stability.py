"""Development-only fold PSI and profiles conditional on positive-delay recency."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px

from research.feature_eda import auc
from research.taiwan.eda import _validate
from research.taiwan.features import (
    FEATURE_GROUPS, RAW_COLUMNS, STATUS_COLUMNS, build_features, expert_score, raw_view,
)


RECENCY_LEVELS = ["September", "August", "July", "June", "May", "April", "No positive code"]


def _bin_counts(train, test, categorical):
    observed = train.dropna()
    if categorical:
        labels = sorted(observed.unique())
        train_count = observed.value_counts().reindex(labels, fill_value=0).to_numpy()
        test_count = test.value_counts().reindex(labels, fill_value=0).to_numpy()
        return (
            [*map(str, labels), "unseen", "missing"],
            np.r_[train_count, 0, train.isna().sum()],
            np.r_[test_count, test.notna().sum() - test_count.sum(), test.isna().sum()],
        )
    train_values = observed.to_numpy()
    test_values = test.dropna().to_numpy()
    if 0 < observed.nunique() <= 12:
        unique = np.sort(observed.unique())
        inner = unique[:-1] + np.diff(unique) / 2
    elif len(observed):
        inner = np.unique(observed.quantile(np.arange(1, 10) / 10).to_numpy())
    else:
        inner = np.array([])
    edges = np.r_[-np.inf, inner, np.inf]
    intervals = [f"({a:.12g}, {b:.12g}]" for a, b in zip(edges[:-1], edges[1:])]
    size = len(inner) + 1
    train_count = np.bincount(np.searchsorted(inner, train_values, side="left"), minlength=size)
    test_count = np.bincount(np.searchsorted(inner, test_values, side="left"), minlength=size)
    return [*intervals, "missing"], np.r_[train_count, train.isna().sum()], np.r_[test_count, test.isna().sum()]


def fold_psi(data, folds):
    tables = []
    for column, values in data.items():
        for fold in sorted(folds.unique()):
            test = folds.eq(fold)
            bins, n_train, n_valid = _bin_counts(values[~test], values[test], column in STATUS_COLUMNS)
            train_share = (n_train + 0.5) / (n_train.sum() + 0.5 * len(bins))
            valid_share = (n_valid + 0.5) / (n_valid.sum() + 0.5 * len(bins))
            tables.append(pd.DataFrame({
                "feature": column, "fold": fold, "bin": bins,
                "train_n": n_train, "valid_n": n_valid,
                "train_share_smoothed": train_share, "valid_share_smoothed": valid_share,
                "psi_component": (valid_share - train_share) * np.log(valid_share / train_share),
            }))
    return pd.concat(tables, ignore_index=True)


def recency_profiles(dev, features, scores):
    days = features["delay_recency_6m"].map(dict(enumerate(RECENCY_LEVELS))).fillna("Unknown")
    keys = [days.rename("last_positive_code"), "fold"]
    profile = []
    for (level, fold), part in dev.groupby(keys):
        frame = features.loc[part.index]
        labels = part["y"]
        rule = scores.loc[part.index]
        coverage = frame["coverage_pooled_5m"]
        util = frame["util_sep"]
        profile.append({
            "last_positive_code": level, "fold": fold, "n": len(part), "events": int(labels.sum()),
            "event_rate": labels.mean(), "groups": part["group"].nunique(),
            "expert_auc": auc(labels, rule), "util_sep_auc": auc(labels, util),
            "coverage_pooled_auc": auc(labels, -coverage), "coverage_observed_n": int(coverage.count()),
            "coverage_observed_events": int(labels[coverage.notna()].sum()),
            "median_util_sep": util.median(), "median_coverage_pooled": coverage.median(),
        })
    return pd.DataFrame(profile)


def run(path, out):
    dev = pd.read_csv(path, usecols=["id", "group", "fold", "y", *RAW_COLUMNS])
    _validate(dev)
    raw = raw_view(dev)
    features = build_features(dev)
    expert = expert_score(features)
    data = pd.concat([raw, features, expert], axis=1)
    out.mkdir(parents=True, exist_ok=True)
    bins = fold_psi(data, dev["fold"])
    bins.to_csv(out / "psi_bins.csv", index=False)
    metrics = bins.groupby(["feature", "fold"], as_index=False)["psi_component"].sum().rename(
        columns={"psi_component": "psi"},
    )
    family = {
        **dict.fromkeys(RAW_COLUMNS, "raw"),
        **{column: family for family, columns in FEATURE_GROUPS.items() for column in columns},
        "expert_score": "expert",
    }
    metrics["family"] = metrics["feature"].map(family)
    metrics.to_csv(out / "psi_folds.csv", index=False)
    summary = metrics.groupby(["feature", "family"])["psi"].agg(["min", "mean", "max"]).reset_index()
    summary.sort_values("max", ascending=False).to_csv(out / "psi_summary.csv", index=False)
    recency = recency_profiles(dev, features, expert)
    recency.to_csv(out / "recency_folds.csv", index=False)
    recency_summary = recency.groupby("last_positive_code").agg(
        n=("n", "sum"), events=("events", "sum"), groups=("groups", "sum"),
        event_rate_min=("event_rate", "min"), event_rate_max=("event_rate", "max"),
        expert_auc_mean=("expert_auc", "mean"), expert_auc_min=("expert_auc", "min"),
        expert_auc_max=("expert_auc", "max"), util_sep_auc_mean=("util_sep_auc", "mean"),
        coverage_pooled_auc_mean=("coverage_pooled_auc", "mean"),
        coverage_observed_n=("coverage_observed_n", "sum"),
        coverage_observed_events=("coverage_observed_events", "sum"),
    )
    recency_summary["event_rate"] = recency_summary["events"] / recency_summary["n"]
    order = [level for level in (*RECENCY_LEVELS, "Unknown") if level in recency_summary.index]
    recency_summary.loc[order].to_csv(out / "recency_summary.csv")
    chart = px.scatter(
        metrics, x="fold", y="psi", color="family", hover_name="feature", title="Train vs validation fold PSI",
    )
    recency_chart = px.scatter(
        recency, x="last_positive_code", y="event_rate", color=recency["fold"].astype(str), size="n",
        hover_data=["n", "events", "expert_auc", "coverage_pooled_auc", "util_sep_auc"],
        category_orders={"last_positive_code": RECENCY_LEVELS + ["Unknown"]},
        title="Event rate by most recent recorded positive-delay code",
    )
    with (out / "stability_diagnostics.html").open("w", encoding="utf-8") as file:
        file.write("<!doctype html><meta charset='utf-8'><title>Taiwan grouped development stability</title>")
        file.write(chart.to_html(full_html=False, include_plotlyjs=True))
        file.write(recency_chart.to_html(full_html=False, include_plotlyjs=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dev", type=Path, default=Path("data/taiwan/dev.csv"))
    parser.add_argument("--out", type=Path, default=Path("results/taiwan/features"))
    args = parser.parse_args()
    run(args.dev, args.out)
