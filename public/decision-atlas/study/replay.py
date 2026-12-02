"""Replay the registered Taiwan decision study's primary endpoints offline.

Run: python replay.py [predictions.csv]
Dependencies: NumPy, pandas, SciPy. Output is JSON on stdout.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit


MODELS = (
    "expert", "tdecision", "drex", "liquid", "bison", "deepseek",
    "boosting_full", "logistic_full",
)
MEMBERS = ("tdecision", "drex", "liquid", "bison")
DRAW_COUNT = 2_000
SEED = 20261130
EPS = 1e-6


def read_predictions(path):
    rows = pd.read_csv(path, dtype={"id": str, "group": str})
    required = {"id", "group", "split", "history_order", "y", "PAY_0", *MODELS}
    if not required.issubset(rows.columns):
        raise ValueError(f"Missing columns: {sorted(required - set(rows.columns))}")
    if rows[["id", "group"]].isna().any().any() or not rows.id.is_unique:
        raise ValueError("Missing ID/group or repeated ID")
    if rows.split.value_counts(dropna=False).to_dict() != {"calibration": 1000, "test": 1000}:
        raise ValueError("Expected 1,000 calibration and 1,000 test rows")
    if not rows.group.is_unique or not rows.y.isin([0, 1]).all():
        raise ValueError("Expected one card per group and binary outcomes")
    for model in MODELS:
        probability = pd.to_numeric(rows[model], errors="raise")
        if not probability.dropna().between(0, 1).all():
            raise ValueError(f"Invalid probability in {model}")
        rows[model] = probability
    if rows.expert.isna().any():
        raise ValueError("Missing expert fallback")
    rows["ensemble"] = rows[list(MEMBERS)].mean(axis=1, skipna=False)
    calibration = rows.loc[rows.split.eq("calibration")].copy()
    calibration["history_order"] = pd.to_numeric(calibration.history_order, errors="raise")
    order = np.sort(calibration.history_order.to_numpy())
    if not any(np.array_equal(order, np.arange(start, start + 1000)) for start in (0, 1)):
        raise ValueError("Expected consecutive calibration history_order values")
    return calibration.sort_values("history_order"), rows.loc[rows.split.eq("test")]


def bootstrap_weights(groups, seed):
    codes, names = pd.factorize(groups, sort=False)
    probabilities = np.full(len(names), 1 / len(names))
    counts = np.random.default_rng(seed).multinomial(len(names), probabilities, size=DRAW_COUNT)
    return counts[:, codes]


def confidence_interval(values):
    finite = values[np.isfinite(values)]
    if not len(finite):
        return {"lower": None, "upper": None, "valid_draws": 0}
    lower, upper = np.quantile(finite, [0.025, 0.975])
    return {"lower": float(lower), "upper": float(upper), "valid_draws": len(finite)}


def weighted_auc(score, outcome, weights):
    # For each score level, count weighted negative observations below it
    # and one half of the weighted negatives tied at that level.
    values, code = np.unique(score, return_inverse=True)
    numerator = np.zeros(len(weights))
    negatives_below = np.zeros(len(weights))
    for rank in range(len(values)):
        tied = code == rank
        positive = weights[:, tied & (outcome == 1)].sum(axis=1)
        negative = weights[:, tied & (outcome == 0)].sum(axis=1)
        numerator += positive * (negatives_below + 0.5 * negative)
        negatives_below += negative
    denominator = negatives_below * (weights.sum(axis=1) - negatives_below)
    return np.divide(numerator, denominator, out=np.full(len(weights), np.nan), where=denominator > 0)


def ranking(rows, use_fallback):
    if not len(rows) or rows.y.nunique() < 2:
        return {"n": len(rows), "events": int(rows.y.sum()), "roc_auc": None}
    y = rows.y.to_numpy()
    weights = np.vstack((np.ones(len(rows)), bootstrap_weights(rows.group, SEED)))
    auc = {}
    models = (*MODELS, "ensemble") if use_fallback else ("tdecision", "deepseek")
    top = {}
    ids = rows.id.to_numpy()
    quota = max(1, len(rows) // 10)
    for model in models:
        score = rows[model].fillna(rows.expert).round(12).to_numpy()
        if model in {"tdecision", "deepseek", "expert"}:
            auc[model] = weighted_auc(score, y, weights)
        order = np.lexsort((ids, -score))
        cases = int(y[order[:quota]].sum())
        top[model] = {"selected": quota, "events": cases,
                      "capture": cases / int(y.sum()), "precision": cases / quota}
    delta = auc["tdecision"] - auc["deepseek"]
    output = {"n": len(rows), "events": int(y.sum()),
              "roc_auc": {model: float(series[0]) for model, series in auc.items()},
              "delta_tdecision_minus_deepseek": {"estimate": float(delta[0]),
                                                   **confidence_interval(delta[1:])},
              "top10": top}
    if use_fallback:
        versus_expert = auc["tdecision"] - auc["expert"]
        output["delta_tdecision_minus_expert"] = {"estimate": float(versus_expert[0]),
                                                   **confidence_interval(versus_expert[1:])}
    return output


def individual_losses(probability, outcome):
    p = np.clip(probability, EPS, 1 - EPS)
    return -outcome * np.log(p) - (1 - outcome) * np.log1p(-p)


def platt(x, y, weights):
    def objective(parameters):
        intercept, slope = parameters
        z = intercept + slope * x
        error = weights * (expit(z) - y)
        value = weights @ (np.logaddexp(0, z) - y * z)
        value += (0.01 * intercept**2 + (slope - 1)**2) / 2
        gradient = np.array([error.sum() + 0.01 * intercept, error @ x + slope - 1])
        return value, gradient

    result = minimize(objective, np.array([0., 1.]), jac=True, method="L-BFGS-B",
                      bounds=[(None, None), (0, None)],
                      options={"ftol": 1e-15, "gtol": 1e-9, "maxiter": 300})
    if not result.success:
        gradient = result.jac.copy()
        if result.x[1] == 0:
            gradient[1] = min(gradient[1], 0)
        if np.max(np.abs(gradient)) > 1e-5:
            raise RuntimeError(f"Platt fit did not converge: {result.message}")
    return result.x


def calibration_result(calibration, test, n):
    train = calibration.iloc[:n].dropna(subset=["tdecision"])
    test = test.dropna(subset=["tdecision"])
    result = {"history_requested": n, "history_valid": len(train), "test_valid": len(test),
              "history_events": int(train.y.sum()), "test_events": int(test.y.sum())}
    if train.y.nunique() < 2 or not len(test):
        return {**result, "status": "insufficient_valid_data"}
    x = logit(train.tdecision.clip(EPS, 1 - EPS).to_numpy())
    y = train.y.to_numpy()
    test_y = test.y.to_numpy()
    original = test.tdecision.to_numpy()
    test_x = logit(np.clip(original, EPS, 1 - EPS))
    intercept, slope = platt(x, y, np.ones(len(train)))
    raw_loss = individual_losses(original, test_y)
    calibrated_loss = individual_losses(expit(intercept + slope * test_x), test_y)
    delta = calibrated_loss - raw_loss
    test_weights = bootstrap_weights(test.group, SEED)
    fit_weights = bootstrap_weights(train.group, SEED + 1)
    coefficients = np.array([platt(x, y, weights) for weights in fit_weights])
    refit = expit(coefficients[:, :1] + coefficients[:, 1:] * test_x)
    refit_delta = individual_losses(refit, test_y) - raw_loss
    test_counts = test_weights.sum(axis=1)
    return {
        **result, "intercept": float(intercept), "slope": float(slope),
        "raw_log_loss": float(raw_loss.mean()), "platt_log_loss": float(calibrated_loss.mean()),
        "delta_platt_minus_raw": float(delta.mean()),
        "test_only_ci": confidence_interval((test_weights @ delta) / test_counts),
        "train_refit_test_ci": confidence_interval((test_weights * refit_delta).sum(axis=1) / test_counts),
    }


def replay(path):
    train, test = read_predictions(path)
    own_pair = test.dropna(subset=["tdecision", "deepseek"])
    coverage = {
        split: {model: {"valid": int(rows[model].count()), "n": len(rows),
                        "fraction": float(rows[model].notna().mean())}
                for model in (*MODELS, "ensemble")}
        for split, rows in [("calibration", train), ("test", test)]
    }
    return {
        "draws": DRAW_COUNT, "seed": SEED, "coverage": coverage,
        "ranking_all_with_expert_fallback": ranking(test, use_fallback=True),
        "ranking_primary_pair_valid": ranking(own_pair, use_fallback=False),
        "tdecision_calibration": [calibration_result(train, test, n) for n in (100, 250, 500, 1000)],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", nargs="?", type=Path,
                        default=Path(__file__).with_name("predictions.csv"))
    args = parser.parse_args()
    print(json.dumps(replay(args.predictions), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
