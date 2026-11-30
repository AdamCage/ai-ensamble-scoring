"""Development-only feature audit for the UCI Taiwan snapshot."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import seaborn as sns

from research.feature_eda import auc, fold_diagnostics
from research.taiwan.features import (
    BILL_COLUMNS, FEATURE_GROUPS, MONTHS, PAYMENT_COLUMNS, PRIORITY_COLUMNS,
    RAW_COLUMNS, RISK_DIRECTIONS, STATUS_COLUMNS, build_features, expert_score, raw_view,
)


def _validate(dev):
    if dev[["id", "group", "fold", "y"]].isna().any().any() or dev["id"].duplicated().any():
        raise ValueError("Expected complete fold/group/outcome columns and unique row IDs")
    if dev.groupby("group")["fold"].nunique().gt(1).any():
        raise ValueError("Development group overlaps folds")
    if set(dev["y"].unique()) != {0, 1} or dev["fold"].nunique() < 2:
        raise ValueError("Expected two outcomes and multiple folds")
    if dev.groupby("fold")["y"].nunique().ne(2).any():
        raise ValueError("Each development fold needs both outcomes")


def _segments(raw, features):
    limit = pd.cut(raw["LIMIT_BAL"], [0, 50_000, 150_000, 300_000, np.inf]).astype("string")
    return {
        "ntd_limit_band": limit.fillna("missing"),
        "september_positive_delay": features["delay_latest"].gt(0).where(
            features["delay_latest"].notna()
        ).map({True: "positive", False: "nonpositive"}).fillna("missing"),
        "september_raw_status": raw["PAY_0"].astype("Int64").astype("string").fillna("missing"),
    }


def _segment_summary(dev, raw, features, scores, directions):
    rows = []
    for segment, classes in _segments(raw, features).items():
        for (level, fold), group in dev.groupby([classes.rename("segment_level"), "fold"]):
            for name in (*PRIORITY_COLUMNS, "expert_score"):
                if name not in directions:
                    continue
                score = scores.loc[group.index, name] * directions[name]
                observed = score.notna()
                rows.append({
                    "segment": segment, "level": level, "fold": fold, "feature": name,
                    "n": len(group), "groups": group["group"].nunique(), "events": group["y"].sum(),
                    "observed_n": observed.sum(), "observed_events": group.loc[observed, "y"].sum(),
                    "auc_fixed_direction": auc(group["y"], score),
                })
    return pd.DataFrame(rows)


def _month_summary(dev, raw, features):
    rows = []
    for (fold, y), subset in dev.groupby(["fold", "y"]):
        x = raw.loc[subset.index]
        for i, month in enumerate(MONTHS):
            delay = x[STATUS_COLUMNS[i]]
            bill = x[BILL_COLUMNS[i]]
            pay = x[PAYMENT_COLUMNS[i]]
            util = features.loc[subset.index, f"util_{month}"]
            rows.append({
                "fold": fold, "y": y, "month": month, "n": len(subset),
                "status_observed_n": delay.count(),
                "positive_delay_rate": delay.gt(0).where(delay.notna()).mean(),
                "bill_median_ntd": bill.median(), "payment_median_ntd": pay.median(),
                "negative_bill_n": bill.lt(0).sum(), "zero_payment_n": pay.eq(0).sum(),
                "util_median": util.median(), "util_p90": util.quantile(.9),
            })
    return pd.DataFrame(rows)


def _plots(out, data, y, correlation, summary, profiles, monthly):
    fig, axis = plt.subplots(figsize=(13, 11))
    compact = [*PRIORITY_COLUMNS, "expert_score"]
    sns.heatmap(correlation.loc[compact, compact], center=0, vmin=-1, vmax=1, cmap="vlag", ax=axis)
    fig.tight_layout()
    fig.savefig(out / "spearman_priority.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    for axis, name in zip(axes.flat, ("delay_latest", "util_sep", "coverage_pooled_5m", "expert_score")):
        plot_data = data[[name]].assign(outcome=y)
        if name == "coverage_pooled_5m":
            plot_data[name] = np.log1p(plot_data[name])
            axis.set_title("Coverage: log1p scale")
        sns.ecdfplot(data=plot_data, x=name, hue="outcome", ax=axis)
    fig.tight_layout()
    fig.savefig(out / "ecdf_by_outcome.png", dpi=160)
    plt.close(fig)

    # Embed Plotly once in the first report so all subsequent charts are viewable offline there.
    metrics_chart = px.scatter(
        summary, x="auc_fixed_direction_mean", y="iv_valid_fixed_train_woe_mean",
        color="family", hover_name="feature", error_x="auc_range_upper", error_x_minus="auc_range_lower",
        title="Development folds: directional AUC and validation IV with frozen training WOE",
    )
    woe_chart = px.scatter(
        profiles, x="woe_train", y="bad_rate_valid", color="family", size="valid_n", hover_name="feature",
        hover_data=["fold", "bin", "train_n", "valid_n", "valid_events"],
        title="Validation bad rate and train WOE by bin",
    )
    plot_monthly = monthly.melt(
        id_vars=["month", "fold", "y"], value_vars=["positive_delay_rate", "util_median"],
        var_name="measure", value_name="value",
    )
    plot_monthly["outcome"] = plot_monthly["y"].astype(str)
    plot_monthly = plot_monthly.sort_values("month", key=lambda months: months.map(dict(zip(reversed(MONTHS), range(6)))))
    month_chart = px.line(
        plot_monthly, x="month", y="value", color="outcome", facet_col="measure", line_group="fold",
        category_orders={"month": list(reversed(MONTHS))},
        markers=True, title="Monthly account history in a single September cohort",
    )
    charts = [metrics_chart, woe_chart, month_chart]
    with (out / "diagnostics.html").open("w", encoding="utf-8") as file:
        file.write("<!doctype html><meta charset='utf-8'><title>Taiwan development diagnostics</title>")
        for i, chart in enumerate(charts):
            file.write(chart.to_html(full_html=False, include_plotlyjs=(i == 0)))


def run(path, out):
    dev = pd.read_csv(path, usecols=["id", "group", "fold", "y", *RAW_COLUMNS])
    _validate(dev)
    out.mkdir(parents=True, exist_ok=True)
    raw, features = raw_view(dev), build_features(dev)
    y = dev["y"]
    score = expert_score(features)
    data = pd.concat([raw, features, score], axis=1)
    numeric = data.select_dtypes(include="number")
    folds = dev.groupby("fold").agg(n=("id", "size"), events=("y", "sum"), groups=("group", "nunique"))
    folds["event_rate"] = folds["events"] / folds["n"]
    folds.to_csv(out / "folds.csv")
    audit = pd.Series({
        "rows": len(dev), "events": int(y.sum()), "groups": dev["group"].nunique(),
        "rows_with_repeated_group": dev["group"].duplicated(keep=False).sum(),
        "raw_duplicate_rows_beyond_first": dev.loc[:, list(RAW_COLUMNS)].duplicated().sum(),
        "canonical_duplicate_rows_beyond_first": raw.duplicated().sum(),
        "feature_duplicate_rows_beyond_first": features.duplicated().sum(),
        "rows_with_negative_bill": raw.loc[:, list(BILL_COLUMNS)].lt(0).any(axis=1).sum(),
        "rows_without_coverage": features["coverage_pooled_5m"].isna().sum(),
        "rows_without_positive_delay": features["delay_recency_6m"].eq(6).sum(),
    })
    audit.rename("n").to_csv(out / "audit_counts.csv")
    raw.loc[:, list(STATUS_COLUMNS)].apply(pd.Series.value_counts).sort_index().to_csv(out / "raw_status_counts.csv")
    desc = numeric.describe(percentiles=[.001, .01, .5, .99, .999]).T
    desc["below_p001_n"] = numeric.lt(numeric.quantile(.001)).sum()
    desc["above_p999_n"] = numeric.gt(numeric.quantile(.999)).sum()
    desc["zero_n"] = numeric.eq(0).sum()
    desc["negative_n"] = numeric.lt(0).sum()
    desc["canonical_missing"] = data.isna().sum()
    desc["source_missing"] = dev.loc[:, list(RAW_COLUMNS)].isna().sum()
    desc.to_csv(out / "numeric_summary.csv")
    numeric.assign(y=y).groupby("y").quantile([.001, .01, .5, .99, .999]).to_csv(out / "quantiles_by_outcome.csv")
    correlation = numeric.corr(method="spearman")
    correlation.to_csv(out / "spearman.csv")
    pairs = correlation.where(np.triu(np.ones(correlation.shape, dtype=bool), k=1)).stack()
    pairs[pairs.abs().ge(.90)].rename("spearman").to_csv(out / "high_correlation.csv")

    directions = {**RISK_DIRECTIONS, "expert_score": 1, **dict.fromkeys(BILL_COLUMNS, 1)}
    diagnostics = data.copy()
    # Recorded codes -2 and 0 have undocumented semantics and stay categorical for WOE.
    diagnostics[list(STATUS_COLUMNS)] = raw.loc[:, list(STATUS_COLUMNS)].astype("Int64").astype("string")
    factor, profiles = fold_diagnostics(diagnostics, y, dev["fold"], directions)
    family = {
        **{column: "raw" for column in RAW_COLUMNS},
        **{column: name for name, columns in FEATURE_GROUPS.items() for column in columns},
        "expert_score": "expert",
    }
    factor["family"] = factor["feature"].map(family)
    profiles["family"] = profiles["feature"].map(family)
    factor.to_csv(out / "factor_folds.csv", index=False)
    profiles.to_csv(out / "woe_folds.csv", index=False)
    metrics = ["auc_fixed_direction", "auc_train_woe", "iv_train", "iv_valid_fixed_train_woe", "n_observed", "events_observed"]
    summary = factor.groupby(["feature", "family"])[metrics].agg(["mean", "min", "max"])
    summary.columns = ["_".join(column) for column in summary.columns]
    summary = summary.reset_index()
    summary["auc_range_upper"] = summary["auc_fixed_direction_max"] - summary["auc_fixed_direction_mean"]
    summary["auc_range_lower"] = summary["auc_fixed_direction_mean"] - summary["auc_fixed_direction_min"]
    summary.to_csv(out / "factor_summary.csv", index=False)
    _segment_summary(dev, raw, features, data, directions).to_csv(out / "segment_folds.csv", index=False)
    monthly = _month_summary(dev, raw, features)
    monthly.to_csv(out / "monthly_by_outcome.csv", index=False)
    _plots(out, data, y, correlation, summary, profiles, monthly)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dev", type=Path, default=Path("data/taiwan/dev.csv"))
    parser.add_argument("--out", type=Path, default=Path("results/taiwan/features"))
    args = parser.parse_args()
    run(args.dev, args.out)
