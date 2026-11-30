"""Reproduce development-only feature diagnostics: python -m research.feature_eda."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import seaborn as sns
from sklearn.metrics import roc_auc_score

from research.features import (
    LOCAL_SCORE_COLUMNS, RAW_COLUMNS, RISK_DIRECTIONS, build_features, expert_score,
    local_raw_view, raw_view,
)


def auc(labels, scores):
    observed = scores.notna()
    if labels[observed].nunique() != 2:
        return np.nan
    return roc_auc_score(labels[observed], scores[observed])


def bin_fold(train, valid):
    if pd.api.types.is_numeric_dtype(train):
        finite = train.dropna()
        inner = np.unique(finite.quantile(np.arange(1, 10) / 10).dropna())
        edges = [-np.inf, *inner, np.inf]
        bins = pd.IntervalIndex.from_breaks(edges)
        train_bin = pd.cut(train, bins).astype("string").fillna("missing")
        valid_bin = pd.cut(valid, bins).astype("string").fillna("missing")
        return train_bin, valid_bin, [*map(str, bins), "missing"]
    categories = sorted(train.dropna().unique())
    return (
        train.astype("string").fillna("missing"),
        valid.where(valid.isin(categories) | valid.isna(), "unseen").astype("string").fillna("missing"),
        [*categories, "missing", "unseen"],
    )


def woe(counts, active):
    # Jeffreys smoothing on supported train bins only. Unseen bins get neutral WOE.
    event = counts.loc[active, "events"] + 0.5
    nonevent = counts.loc[active, "n"] - counts.loc[active, "events"] + 0.5
    event_share = event / event.sum()
    nonevent_share = nonevent / nonevent.sum()
    weight = np.log(event_share / nonevent_share)
    return weight.reindex(counts.index, fill_value=0), (
        (event_share - nonevent_share) * weight
    ).sum()


def fold_diagnostics(data, labels, folds, directions):
    metrics, profiles = [], []
    for column, values in data.items():
        for fold in sorted(folds.unique()):
            valid = folds.eq(fold)
            train = ~valid
            train_bin, valid_bin, bins = bin_fold(values[train], values[valid])
            train_counts = labels[train].groupby(train_bin).agg(n="size", events="sum").reindex(bins, fill_value=0)
            valid_counts = labels[valid].groupby(valid_bin).agg(n="size", events="sum").reindex(bins, fill_value=0)
            active = train_counts["n"].gt(0)
            weights, train_iv = woe(train_counts, active)
            valid_event = (valid_counts["events"] + 0.5) / (valid_counts["events"].sum() + 0.5 * len(bins))
            valid_nonevent_count = valid_counts["n"] - valid_counts["events"]
            valid_nonevent = (valid_nonevent_count + 0.5) / (valid_nonevent_count.sum() + 0.5 * len(bins))
            valid_iv_fixed_woe = ((valid_event - valid_nonevent) * weights).sum()
            direction = directions.get(column)
            observed = valid & values.notna()
            metrics.append({
                "feature": column, "fold": fold, "n": int(valid.sum()),
                "events": int(labels[valid].sum()), "n_observed": int(observed.sum()),
                "events_observed": int(labels[observed].sum()), "direction": direction,
                "auc_fixed_direction": auc(labels[valid], direction * values[valid]) if direction else np.nan,
                "auc_train_woe": auc(labels[valid], valid_bin.map(weights)),
                "iv_train": train_iv, "iv_valid_fixed_train_woe": valid_iv_fixed_woe,
            })
            detail = train_counts.add_prefix("train_").join(valid_counts.add_prefix("valid_"))
            detail["woe_train"] = weights
            detail["bad_rate_valid"] = detail["valid_events"] / detail["valid_n"].replace(0, np.nan)
            profiles.append(detail.assign(feature=column, fold=fold).rename_axis("bin").reset_index())
    return pd.DataFrame(metrics), pd.concat(profiles, ignore_index=True)


def run(path, out):
    dev = pd.read_csv(path)
    if dev["id"].duplicated().any() or dev[["id", "y", "fold"]].isna().any().any():
        raise ValueError("Expected unique development IDs and complete outcome/fold columns")
    if set(dev["y"].unique()) != {0, 1} or dev["fold"].nunique() < 2:
        raise ValueError("Expected a binary outcome and common development folds")
    out.mkdir(parents=True, exist_ok=True)
    raw = local_raw_view(dev) if set(LOCAL_SCORE_COLUMNS).issubset(dev.columns) else raw_view(dev)
    features = build_features(dev)
    data = pd.concat([raw, features, expert_score(features)], axis=1)
    y = dev["y"]
    numeric = data.select_dtypes(include="number")
    case_quantiles = numeric.assign(y=y).groupby("y").quantile([.001, .01, .5, .99, .999])
    case_quantiles.to_csv(out / "quantiles_by_outcome.csv")
    summary = numeric.describe(percentiles=[.001, .01, .5, .99, .999]).T
    summary["above_p999_n"] = numeric.gt(numeric.quantile(.999)).sum()
    summary["below_p001_n"] = numeric.lt(numeric.quantile(.001)).sum()
    summary.to_csv(out / "numeric_summary.csv")
    data.isna().sum().rename("canonical_missing").to_frame().join(
        dev.loc[:, raw.columns].isna().sum().rename("source_missing")
    ).to_csv(out / "missing.csv")
    directions = {
        **RISK_DIRECTIONS, **dict.fromkeys(LOCAL_SCORE_COLUMNS, -1), "expert_score": 1,
        "AMT_INCOME_TOTAL": -1, "AMT_CREDIT": 1, "AMT_ANNUITY": 1,
        "DAYS_EMPLOYED": 1, "CNT_FAM_MEMBERS": 1,
    }
    metrics, profiles = fold_diagnostics(data, y, dev["fold"], directions)
    metrics.to_csv(out / "factor_folds.csv", index=False)
    profiles.to_csv(out / "woe_folds.csv", index=False)
    columns = ["auc_fixed_direction", "auc_train_woe", "iv_train", "iv_valid_fixed_train_woe"]
    metrics.groupby("feature")[columns].agg(["mean", "min", "max"]).to_csv(out / "factor_summary.csv")
    segment_results = []
    for name in ["contract_type", "employment_available"]:
        segments = features["contract_type"].fillna("missing") if name == "contract_type" else features[
            "employment_tenure_years"
        ].notna()
        for level, ids in segments.groupby(segments).groups.items():
            for fold, rows in dev.loc[ids].groupby("fold"):
                for feature, direction in directions.items():
                    if feature in data:
                        scores = direction * data.loc[rows.index, feature]
                        observed = scores.notna()
                        segment_results.append({
                            "segment": name, "level": level, "fold": fold, "feature": feature,
                            "n": len(rows), "events": int(rows["y"].sum()),
                            "n_observed": int(observed.sum()), "events_observed": int(rows.loc[observed, "y"].sum()),
                            "auc_fixed_direction": auc(rows["y"], scores),
                        })
    pd.DataFrame(segment_results).to_csv(out / "segment_folds.csv", index=False)
    correlation = numeric.corr(method="spearman")
    correlation.to_csv(out / "spearman.csv")
    fig, axis = plt.subplots(figsize=(12, 10))
    sns.heatmap(correlation, vmin=-1, vmax=1, center=0, cmap="vlag", ax=axis, annot=True, fmt=".2f")
    fig.tight_layout()
    fig.savefig(out / "spearman.png", dpi=150)
    plt.close(fig)
    chart = px.scatter(
        profiles, x="woe_train", y="bad_rate_valid", color="feature", size="valid_n",
        hover_data=["fold", "bin", "train_n", "valid_n", "valid_events"],
        labels={"woe_train": "Train WOE (higher = risk)", "bad_rate_valid": "Validation event rate"},
    )
    chart.write_html(out / "woe_profiles.html", include_plotlyjs=True)
    audited = pd.Series({
        "n": len(dev), "events": y.sum(), "duplicate_ids": dev["id"].duplicated().sum(),
        "duplicate_raw_rows_beyond_first": dev.loc[:, list(RAW_COLUMNS)].duplicated().sum(),
        "duplicate_canonical_rows_beyond_first": raw.loc[:, list(RAW_COLUMNS)].duplicated().sum(),
        "duplicate_economic_rows_beyond_first": features.duplicated().sum(),
        "positive_days_employed": dev["DAYS_EMPLOYED"].gt(0).sum(),
        "days_employed_365243": dev["DAYS_EMPLOYED"].eq(365243).sum(),
        "credit_exceeds_goods_price": features["credit_to_goods_price"].gt(1).sum(),
    })
    audited.rename("n").to_csv(out / "audit_counts.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dev", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("results/features"))
    args = parser.parse_args()
    run(args.dev, args.out)
