"""Paired development sensitivity to January 2006 vintage CPI."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
from scipy.stats import kendalltau, spearmanr
from sklearn.metrics import roc_auc_score

from research.evaluate import compare_auc, top_ids
from research.taiwan.eda import _validate
from research.taiwan.features import (
    BILL_COLUMNS, FEATURE_GROUPS, MONTHS, PAYMENT_COLUMNS, RAW_COLUMNS,
)
from research.taiwan.ml_train import FIXED, SEED, boost_score, booster, views


MONTH_KEYS = tuple(f"2005-{month:02d}" for month in range(9, 3, -1))


def cpi_adjust(frame, cpi):
    monthly = cpi.set_index("month")
    if not monthly.index.is_unique:
        raise ValueError("Expected one CPI value per month")
    indices = monthly.loc[list(MONTH_KEYS), "cpi_general_2001_100"]
    if not (indices.gt(0) & np.isfinite(indices)).all():
        raise ValueError("Expected finite positive CPI values for April to September 2005")
    factor = indices.iloc[0] / indices.to_numpy()
    adjusted = frame.copy()
    for columns in (BILL_COLUMNS, PAYMENT_COLUMNS):
        adjusted[list(columns)] = frame.loc[:, list(columns)].mul(factor, axis=1)
    return adjusted, indices.rename("cpi_2001_100").to_frame().assign(september_factor=factor)


def reference_medians(x):
    limit = x["LIMIT_BAL"]
    util = x.loc[:, list(BILL_COLUMNS)].clip(lower=0).div(limit, axis=0)
    effort = x.loc[:, list(PAYMENT_COLUMNS)].div(limit, axis=0)
    return pd.DataFrame({
        f"{metric}_reference_{month}": values.iloc[:, i + 1:i + 4].median(axis=1, skipna=False)
        for metric, values in (("util", util), ("payment_effort", effort))
        for i, month in enumerate(MONTHS[:3])
    }, index=x.index)


def feature_shift(nominal, adjusted):
    names = [name for group in ("utilization", "repayment", "trailing_reference") for name in FEATURE_GROUPS[group]]
    left = nominal[names].join(reference_medians(nominal))
    right = adjusted[names].join(reference_medians(adjusted))
    rows = []
    for name in left:
        both = left[name].notna() & right[name].notna()
        original, restated = left.loc[both, name], right.loc[both, name]
        delta = restated - original
        rows.append({
            "feature": name, "n_common": int(both.sum()), "nominal_missing": int(left[name].isna().sum()),
            "adjusted_missing": int(right[name].isna().sum()), "nominal_median": original.median(),
            "adjusted_median": restated.median(), "delta_p01": delta.quantile(.01),
            "delta_median": delta.median(), "delta_p99": delta.quantile(.99),
            "abs_delta_p95": delta.abs().quantile(.95), "changed_n": int(delta.abs().gt(1e-12).sum()),
            "above_zero_changed_n": int(original.gt(0).ne(restated.gt(0)).sum()),
            "spearman": original.corr(restated, method="spearman"),
        })
    return pd.DataFrame(rows)


def run(dev_path, cpi_path, out):
    dev = pd.read_csv(
        dev_path, usecols=["id", "group", "fold", "y", *RAW_COLUMNS],
        dtype={"id": str, "group": str},
    ).sort_values("id").reset_index(drop=True)
    _validate(dev)
    cpi = pd.read_csv(cpi_path)
    out.mkdir(parents=True, exist_ok=True)
    nominal, rule_nominal = views(dev)
    full_adjusted, factors = cpi_adjust(dev, cpi)
    adjusted, rule_cpi = views(full_adjusted)
    factors.to_csv(out / "cpi_factors.csv")
    shifts = feature_shift(nominal, adjusted)
    shifts.to_csv(out / "cpi_feature_shift.csv", index=False)
    scores = dev[["id", "group", "fold", "y"]].copy()
    scores["rule_nominal"], scores["rule_cpi"] = rule_nominal, rule_cpi
    for column, features in (("nominal", nominal), ("cpi", adjusted)):
        for fold in sorted(dev["fold"].unique()):
            test = dev["fold"].eq(fold)
            model = booster(FIXED, SEED).fit(features.loc[~test], dev.loc[~test, "y"])
            scores.loc[test, column] = boost_score(model, features.loc[test])
    if scores[["nominal", "cpi"]].isna().any().any():
        raise RuntimeError("Missing out-of-fold predictions")
    by_fold = scores.groupby("fold", sort=True)
    for column in ("nominal", "cpi"):
        scores[f"{column}_rank_pct"] = by_fold[column].rank(method="average", pct=True)
    scores["rank_delta_pct_points"] = 100 * (scores["cpi_rank_pct"] - scores["nominal_rank_pct"])
    scores.to_csv(out / "cpi_oof_ranks.csv", index=False)
    fold_rows = []
    for fold, part in by_fold:
        nominal_auc = roc_auc_score(part["y"], part["nominal"])
        cpi_auc = roc_auc_score(part["y"], part["cpi"])
        fold_rows.append({
            "fold": fold, "n": len(part), "events": int(part["y"].sum()), "auc_nominal": nominal_auc,
            "auc_cpi": cpi_auc, "delta_auc": cpi_auc - nominal_auc,
            "spearman": spearmanr(part["nominal"], part["cpi"]).statistic,
            "kendall_tau_b": kendalltau(part["nominal"], part["cpi"]).statistic,
        })
    pd.DataFrame(fold_rows).to_csv(out / "cpi_fold_metrics.csv", index=False)
    pd.DataFrame(compare_auc(scores, "cpi", ["nominal"], "taiwan_development_cpi")).to_csv(
        out / "cpi_paired_auc.csv", index=False,
    )
    ranks = scores.set_index("id")
    overlap = []
    for quota in (.05, .10, .20):
        left, right = top_ids(ranks["nominal"], quota), top_ids(ranks["cpi"], quota)
        overlap.append({
            "quota": quota, "selected_n": len(left), "intersection_n": len(left.intersection(right)),
            "overlap": len(left.intersection(right)) / len(left),
        })
    pd.DataFrame(overlap).to_csv(out / "cpi_top_overlap.csv", index=False)

    chart = px.histogram(scores, x="rank_delta_pct_points", color=scores["fold"].astype(str), nbins=100,
                         title="Change in risk percentile within the same development fold")
    feature_chart = px.scatter(
        shifts, x="nominal_median", y="adjusted_median", hover_name="feature", hover_data=["changed_n", "abs_delta_p95"],
        title="Nominal and CPI-adjusted feature medians",
    )
    with (out / "cpi_diagnostics.html").open("w", encoding="utf-8") as file:
        file.write("<!doctype html><meta charset='utf-8'><title>Taiwan CPI development sensitivity</title>")
        file.write(chart.to_html(full_html=False, include_plotlyjs=True))
        file.write(feature_chart.to_html(full_html=False, include_plotlyjs=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dev", type=Path, default=Path("data/taiwan/dev.csv"))
    parser.add_argument("--cpi", type=Path, default=Path("schema/taiwan/cpi_2005.csv"))
    parser.add_argument("--out", type=Path, default=Path("results/taiwan/features"))
    args = parser.parse_args()
    run(args.dev, args.cpi, args.out)
