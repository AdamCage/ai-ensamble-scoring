"""Frozen, label-free features for the September 2005 issuer snapshot."""

import numpy as np
import pandas as pd


STATUS_COLUMNS = ("PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6")
BILL_COLUMNS = tuple(f"BILL_AMT{i}" for i in range(1, 7))
PAYMENT_COLUMNS = tuple(f"PAY_AMT{i}" for i in range(1, 7))
RAW_COLUMNS = ("LIMIT_BAL", *STATUS_COLUMNS, *BILL_COLUMNS, *PAYMENT_COLUMNS)
MONTHS = ("sep", "aug", "jul", "jun", "may", "apr")
MATCHED_MONTHS = MONTHS[:5]
TRAILING_MONTHS = MONTHS[:3]

FEATURE_GROUPS = {
    "delinquency": (
        "delay_latest", "delay_max_6m", "delay_mean_6m", "delay_count_6m",
        "delay_2plus_count_6m", "delay_count_delta_3m", "delay_max_delta_3m",
        "delay_recency_6m", "delay_current_streak", "delay_longest_streak_6m",
        "delay_severity_acceleration", "delay_cures_5t",
        "status_minus2_count_6m", "status_zero_count_6m",
    ),
    "utilization": (
        *(f"util_{month}" for month in MONTHS),
        "util_mean_6m", "util_peak_6m", "util_sd_6m", "util_change_3m", "util_slope_6m",
        "util_overlimit_count_6m", "util_overlimit_excess_6m",
        "util_monthly_jump_max", "util_drawdown_max", "util_credit_balance_count_6m",
        "util_net_mean_6m", "util_latest_to_peak",
    ),
    "repayment": (
        *(f"coverage_{month}" for month in MATCHED_MONTHS),
        "coverage_pooled_5m", "coverage_pooled_recent_3m", "coverage_change_3v2",
        "coverage_median_5m", "coverage_min_5m", "coverage_sd_5m",
        "coverage_full_count_5m", "coverage_zero_count_5m", "coverage_positive_bill_count_5m",
        "coverage_shortfall_limit_5m", "payment_effort_mean_6m",
        "payment_effort_change_3m", "payment_effort_sd_6m", "payment_zero_count_6m",
    ),
    "trailing_reference": (
        *(f"util_vs_prior3_median_{month}" for month in TRAILING_MONTHS),
        *(f"payment_vs_prior3_median_{month}" for month in TRAILING_MONTHS),
        "util_above_prior3_count_3m", "payment_below_prior3_count_3m",
        "util_vs_prior3_median_mean_3m", "payment_vs_prior3_median_mean_3m",
    ),
}
FEATURE_COLUMNS = tuple(name for group in FEATURE_GROUPS.values() for name in group)
PRIORITY_COLUMNS = (
    "delay_latest", "delay_2plus_count_6m", "delay_recency_6m",
    "delay_current_streak", "delay_max_delta_3m", "util_sep",
    "util_change_3m", "util_sd_6m", "util_overlimit_count_6m",
    "coverage_pooled_5m", "coverage_change_3v2", "coverage_shortfall_limit_5m",
    "payment_zero_count_6m", "util_vs_prior3_median_sep",
    "payment_vs_prior3_median_sep",
)

# Missing entries are economically ambiguous. They still receive WOE diagnostics.
RISK_DIRECTIONS = {
    **dict.fromkeys(FEATURE_GROUPS["delinquency"], 1),
    "delay_cures_5t": -1,
    **dict.fromkeys(FEATURE_GROUPS["utilization"], 1),
    "util_credit_balance_count_6m": -1,
    "util_drawdown_max": -1,
    **dict.fromkeys((f"coverage_{m}" for m in MATCHED_MONTHS), -1),
    **dict.fromkeys((
        "coverage_pooled_5m", "coverage_pooled_recent_3m", "coverage_change_3v2",
        "coverage_median_5m", "coverage_min_5m", "coverage_full_count_5m",
    ), -1),
    **dict.fromkeys(("coverage_zero_count_5m", "coverage_shortfall_limit_5m", "payment_zero_count_6m"), 1),
    **dict.fromkeys((f"util_vs_prior3_median_{m}" for m in TRAILING_MONTHS), 1),
    **dict.fromkeys((
        "util_above_prior3_count_3m", "payment_below_prior3_count_3m", "util_vs_prior3_median_mean_3m",
    ), 1),
}


def raw_view(frame):
    """Canonical monetary values and recorded statuses, in XLS column order."""
    data = frame.loc[:, list(RAW_COLUMNS)].apply(pd.to_numeric, errors="coerce")
    data = data.where(np.isfinite(data))
    data["LIMIT_BAL"] = data["LIMIT_BAL"].where(data["LIMIT_BAL"] > 0)
    status = data.loc[:, list(STATUS_COLUMNS)]
    data[list(STATUS_COLUMNS)] = status.where(status.isin(range(-2, 10)))
    payments = data.loc[:, list(PAYMENT_COLUMNS)]
    data[list(PAYMENT_COLUMNS)] = payments.where(payments >= 0)
    return data


def _count(mask, observed):
    return mask.sum(axis=1).where(observed.notna().all(axis=1))


def _delinquency(status):
    delay = status.clip(lower=0)
    positive = delay.gt(0)
    valid = delay.notna().all(axis=1)
    positive_array = positive.to_numpy()
    current_streak = positive.cumprod(axis=1).sum(axis=1)
    streak = np.zeros(len(delay), dtype=int)
    longest = streak.copy()
    for column in positive_array.T:
        streak = (streak + 1) * column
        longest = np.maximum(longest, streak)
    # 6 means no positive delay in the six-month window.
    recency = np.where(positive_array.any(axis=1), positive_array.argmax(axis=1), 6)
    older_positive = positive.iloc[:, 1:].to_numpy()
    newer_clear = ~positive.iloc[:, :-1].to_numpy()
    return {
        "delay_latest": delay.iloc[:, 0],
        "delay_max_6m": delay.max(axis=1, skipna=False),
        "delay_mean_6m": delay.mean(axis=1, skipna=False),
        "delay_count_6m": _count(positive, delay),
        "delay_2plus_count_6m": _count(delay.ge(2), delay),
        "delay_count_delta_3m": (positive.iloc[:, :3].sum(axis=1) - positive.iloc[:, 3:].sum(axis=1)).where(valid),
        "delay_max_delta_3m": delay.iloc[:, :3].max(axis=1, skipna=False) - delay.iloc[:, 3:].max(axis=1, skipna=False),
        "delay_recency_6m": pd.Series(recency, index=delay.index).where(valid),
        "delay_current_streak": current_streak.where(valid),
        "delay_longest_streak_6m": pd.Series(longest, index=delay.index).where(valid),
        "delay_severity_acceleration": (delay.iloc[:, 0] - delay.iloc[:, 1]) - (delay.iloc[:, 1] - delay.iloc[:, 2]),
        "delay_cures_5t": pd.Series((older_positive & newer_clear).sum(axis=1), index=delay.index).where(valid),
        "status_minus2_count_6m": _count(status.eq(-2), status),
        "status_zero_count_6m": _count(status.eq(0), status),
    }


def _half_change(values):
    return values.iloc[:, :3].mean(axis=1, skipna=False) - values.iloc[:, 3:].mean(axis=1, skipna=False)


def _utilization(util, net):
    jumps = util.iloc[:, :-1].subtract(util.iloc[:, 1:].set_axis(util.columns[:-1], axis=1))
    peak = util.max(axis=1, skipna=False)
    return {
        **{f"util_{month}": util[month] for month in MONTHS},
        "util_mean_6m": util.mean(axis=1, skipna=False),
        "util_peak_6m": peak,
        "util_sd_6m": util.std(axis=1, ddof=0, skipna=False),
        "util_change_3m": _half_change(util),
        "util_slope_6m": util.mul(np.arange(2.5, -3, -1), axis=1).sum(axis=1, skipna=False) / 17.5,
        "util_overlimit_count_6m": _count(util.gt(1), util),
        "util_overlimit_excess_6m": (util - 1).clip(lower=0).sum(axis=1, skipna=False),
        "util_monthly_jump_max": jumps.clip(lower=0).max(axis=1, skipna=False),
        "util_drawdown_max": (-jumps).clip(lower=0).max(axis=1, skipna=False),
        "util_credit_balance_count_6m": _count(net.lt(0), net),
        "util_net_mean_6m": net.mean(axis=1, skipna=False),
        "util_latest_to_peak": util.iloc[:, 0].div(peak.where(peak > 0)),
    }


def _pooled(payment, prior_bill):
    eligible = prior_bill.gt(0) & payment.notna()
    return payment.where(eligible).sum(axis=1, min_count=1).div(
        prior_bill.where(eligible).sum(axis=1, min_count=1)
    )


def _repayment(payment, bill, limit):
    matched = payment.iloc[:, :5]
    prior_bill = bill.iloc[:, 1:].set_axis(MATCHED_MONTHS, axis=1)
    coverage = matched.div(prior_bill.where(prior_bill > 0))
    recent = _pooled(matched.iloc[:, :3], prior_bill.iloc[:, :3])
    older = _pooled(matched.iloc[:, 3:], prior_bill.iloc[:, 3:])
    effort = payment.div(limit, axis=0)
    available = coverage.count(axis=1).gt(0)
    shortfall = (prior_bill - matched).clip(lower=0).where(prior_bill.gt(0))
    return {
        **{f"coverage_{m}": coverage[m] for m in MATCHED_MONTHS},
        "coverage_pooled_5m": _pooled(matched, prior_bill),
        "coverage_pooled_recent_3m": recent,
        "coverage_change_3v2": recent - older,
        "coverage_median_5m": coverage.median(axis=1),
        "coverage_min_5m": coverage.min(axis=1),
        "coverage_sd_5m": coverage.std(axis=1, ddof=1),
        "coverage_full_count_5m": coverage.ge(1).sum(axis=1).where(available),
        "coverage_zero_count_5m": coverage.eq(0).sum(axis=1).where(available),
        "coverage_positive_bill_count_5m": _count(prior_bill.gt(0), prior_bill),
        "coverage_shortfall_limit_5m": shortfall.sum(axis=1, min_count=1).div(limit),
        "payment_effort_mean_6m": effort.mean(axis=1, skipna=False),
        "payment_effort_change_3m": _half_change(effort),
        "payment_effort_sd_6m": effort.std(axis=1, ddof=0, skipna=False),
        "payment_zero_count_6m": _count(payment.eq(0), payment),
    }


def _trailing_delta(values):
    medians = {
        month: values.iloc[:, i + 1:i + 4].median(axis=1, skipna=False)
        for i, month in enumerate(TRAILING_MONTHS)
    }
    return values.iloc[:, :3] - pd.DataFrame(medians, index=values.index)


def _trailing_reference(util, effort):
    util_delta = _trailing_delta(util)
    payment_delta = _trailing_delta(effort)
    return {
        **{f"util_vs_prior3_median_{m}": util_delta[m] for m in TRAILING_MONTHS},
        **{f"payment_vs_prior3_median_{m}": payment_delta[m] for m in TRAILING_MONTHS},
        "util_above_prior3_count_3m": _count(util_delta.gt(0), util_delta),
        "payment_below_prior3_count_3m": _count(payment_delta.lt(0), payment_delta),
        "util_vs_prior3_median_mean_3m": util_delta.mean(axis=1, skipna=False),
        "payment_vs_prior3_median_mean_3m": payment_delta.mean(axis=1, skipna=False),
    }


def build_features(frame):
    """Compute ordered numerical features from raw XLS-schema rows."""
    raw = raw_view(frame)
    limit = raw["LIMIT_BAL"]
    bill = raw.loc[:, list(BILL_COLUMNS)].set_axis(MONTHS, axis=1)
    pay = raw.loc[:, list(PAYMENT_COLUMNS)].set_axis(MONTHS, axis=1)
    net = bill.div(limit, axis=0)
    util = net.clip(lower=0)
    features = pd.DataFrame({
        **_delinquency(raw.loc[:, list(STATUS_COLUMNS)]),
        **_utilization(util, net),
        **_repayment(pay, bill, limit),
        **_trailing_reference(util, pay.div(limit, axis=0)),
    }, index=frame.index).loc[:, list(FEATURE_COLUMNS)]
    return features.where(np.isfinite(features))


# Recency in months decreases when the most recent positive delay is nearer.
RISK_DIRECTIONS["delay_recency_6m"] = -1
del RISK_DIRECTIONS["status_minus2_count_6m"], RISK_DIRECTIONS["status_zero_count_6m"]


def expert_score(features):
    """Fixed rank score for existing issuer accounts with September history."""
    risk = pd.DataFrame({
        "delinquency": features["delay_latest"].div(2).clip(0, 1),
        "exposure": features["util_sep"].clip(0, 1),
        "repayment": 1 - features["coverage_pooled_5m"].clip(0, 1),
    }, index=features.index)
    return risk.fillna(0.5).dot(pd.Series({
        "delinquency": 0.6, "exposure": 0.25, "repayment": 0.15,
    })).rename("expert_score")
