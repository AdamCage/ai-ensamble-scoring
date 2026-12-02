"""Registered evaluation of fixed model forecasts and small-history calibration.

Run controls, fit, then eval after custody authorizes test outcomes. Ranking uses
expert fallback on all observations. Probability calibration uses each model's
valid IDs in the primary scope, with a separate matched-sample analysis.
"""

import argparse
import json
import time
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq, minimize
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits

from research.taiwan_decision.controls import OUT, ROOT, X, design, digest
from research.taiwan_decision.controls import main as controls

MEMBERS = ("tdecision", "drex", "liquid", "bison")
CALL_MODELS = (*MEMBERS, "deepseek")
PD_MODELS = (*CALL_MODELS, "ensemble", "boosting", "logistic", "boosting_full", "logistic_full")
RANK_MODELS = (*PD_MODELS, "expert")
SIZES = (100, 250, 500, 1000)
QUOTAS = (0.05, 0.10, 0.20)
DRAWS = 2000
SEED = 20261130
EPSILON = 1e-6
PENALTY_SLOPE = 1.0
PENALTY_INTERCEPT = 0.01
PRACTICAL_AUC = 0.02
CAL_Y = ROOT / "calibration_y.csv"
TEST_Y = ROOT / "test_y.csv"
COEFFICIENTS = OUT / "calibration_coefficients.csv"
FORECASTS = OUT / "calibrated_scores.csv"
MANIFEST = OUT / "calibration_manifest.json"
CONTROL_PATH = OUT / "controls.csv"


def emit(name, rows):
    dest = OUT / f"{name}.csv"
    temp = OUT / f"{name}.csv.tmp"
    pd.DataFrame(rows).to_csv(temp, index=False)
    temp.replace(dest)


def labels(path, expected):
    values = pd.read_csv(path, dtype={"id": str}).set_index("id").y
    if not values.index.is_unique or set(values.index) != set(expected) or set(values) != {0, 1}:
        raise ValueError(f"Mismatched IDs or invalid labels in {path}")
    return values.loc[expected].astype(int)


def load_scores():
    table = design().set_index("id")
    sources = [path for name in ("remote", "local") if (path := OUT / f"{name}.csv").exists()]
    records = pd.concat([pd.read_csv(path, dtype={"id": str}).assign(source=path.stem) for path in sources],
                        ignore_index=True)
    expected = {(ident, model) for ident in table.index for model in CALL_MODELS}
    actual = set(zip(records.id, records.model))
    if len(actual) != len(records) or actual != expected:
        raise ValueError(f"Expected one attempt per ID/model, missing={len(expected-actual)}, extra={len(actual-expected)}")
    records["score"] = pd.to_numeric(records.score, errors="coerce")
    success = records.status.eq("scored") | (records.source.eq("local") & records.status.eq("ok"))
    records["valid"] = records.score.between(0, 1) & success
    records.loc[~records.valid, "score"] = np.nan
    records["split"] = records.id.map(table.split)
    raw = records.pivot(index="id", columns="model", values="score").loc[table.index]
    raw["ensemble"] = raw[list(MEMBERS)].mean(axis=1, skipna=False)
    rule = pd.read_csv(CONTROL_PATH, dtype={"id": str}).set_index("id")
    if not rule.index.is_unique or set(rule.index) != set(table.index) or not np.isfinite(rule).all().all():
        raise ValueError("Controls do not align to predictions")
    rule = rule.loc[table.index]
    raw = raw.join(expit(rule.drop(columns="expert")))
    return table, raw, rule, records, sources


def clip_logit(score):
    return logit(np.clip(score, EPSILON, 1 - EPSILON))


def optimize(x, y, weights, method):
    """Batched damped Newton fit with a nonnegative Platt slope.

    Penalties are on the SUM loss. The Platt slope shrinks towards one.
    The intercept is mildly regularized so bootstrap single-class rows are finite.
    """
    if method not in {"intercept", "monotone"}:
        raise ValueError(method)
    initial = logit((weights @ y + 0.5) / (weights.sum(axis=1) + 1))
    intercept = initial - (weights @ x) / weights.sum(axis=1)
    slope = np.ones(len(weights))

    def loss(a, b):
        z = a[:, None] + b[:, None] * x
        return ((np.logaddexp(0, z) - y * z) * weights).sum(axis=1) + (
            PENALTY_INTERCEPT * a**2 + PENALTY_SLOPE * (b - 1)**2
        ) / 2

    for _ in range(80):
        p = expit(intercept[:, None] + slope[:, None] * x)
        residual = weights * (p - y)
        curvature = weights * p * (1 - p)
        da = residual.sum(axis=1) + PENALTY_INTERCEPT * intercept
        aa = curvature.sum(axis=1) + PENALTY_INTERCEPT
        step_a = -da / aa
        step_b = np.zeros_like(step_a)
        if method == "monotone":
            db = (residual * x).sum(axis=1) + PENALTY_SLOPE * (slope - 1)
            ab = (curvature * x).sum(axis=1)
            bb = (curvature * x**2).sum(axis=1) + PENALTY_SLOPE
            determinant = aa * bb - ab**2
            step_b = (ab * da - aa * db) / determinant
            step_b = np.maximum(step_b, -slope)
            step_a = -(da + ab * step_b) / aa
        step_a[np.abs(step_a) < 1e-9] = 0
        step_b[np.abs(step_b) < 1e-9] = 0
        if not np.any(step_a) and not np.any(step_b):
            return intercept, slope
        previous = loss(intercept, slope)
        for _ in range(30):
            a, b = intercept + step_a, slope + step_b
            worse = loss(a, b) > previous + 1e-11
            if not worse.any():
                break
            step_a[worse] *= 0.5
            step_b[worse] *= 0.5
        intercept, slope = a, b
    return intercept, slope


def valid_pd(raw, scope, model):
    if scope == "matched":
        return raw[list(CALL_MODELS)].notna().all(axis=1)
    if model == "event_rate":
        return pd.Series(True, index=raw.index)
    return raw[model].notna()


def history(table, raw, targets, n, scope, model):
    ids = targets.index[:n]
    if len(ids) != n:
        raise ValueError("Insufficient history for registered prefix")
    included_groups = set(table.loc[ids, "group"])
    omitted_groups = set(table.loc[targets.index[n:], "group"])
    if included_groups & omitted_groups:
        raise ValueError("History size cuts a dependency group")
    ids = ids[valid_pd(raw.loc[ids], scope, model).to_numpy()]
    return ids, targets.loc[ids].to_numpy()


def fit():
    table, raw, _, _, sources = load_scores()
    train = table.index[table.split.eq("calibration")]
    test = table.index[table.split.eq("test")]
    target = labels(CAL_Y, train)
    rows, scores = [], []
    for scope in ("own", "matched"):
        for n in SIZES:
            for model in ("event_rate", *PD_MODELS):
                ids, y = history(table, raw, target, n, scope, model)
                valid_test = valid_pd(raw.loc[test], scope, model).to_numpy()
                common = {"scope": scope, "model": model, "n_requested": n}
                usable = len(np.unique(y)) == 2
                methods = ("event_rate",) if model == "event_rate" else ("intercept", "monotone")
                for method in methods:
                    if not usable:
                        a, b, probabilities = np.nan, np.nan, np.full(len(test), np.nan)
                    elif model == "event_rate":
                        a, b, probabilities = logit(y.mean()), 0, np.full(len(test), y.mean())
                    else:
                        x = clip_logit(raw.loc[ids, model].to_numpy())
                        heldout = clip_logit(raw.loc[test, model].to_numpy())
                        a, b = (float(v[0]) for v in optimize(x, y, np.ones((1, len(y))), method))
                        probabilities = expit(a + b * heldout)
                    rows.append({"method": method, "intercept": a, "slope": b, "n_used": len(ids),
                                 "events": int(y.sum()), "status": "fit" if usable else "insufficient_classes",
                                 "transform": "constant" if model == "event_rate" else "clipped_logit", **common})
                    scores.append(pd.DataFrame({"id": test, "method": method,
                                                "pd": np.where(valid_test, probabilities, np.nan), **common}))
    emit(COEFFICIENTS.stem, rows)
    emit(FORECASTS.stem, pd.concat(scores, ignore_index=True))
    manifest = {
        "sha256": {path.as_posix(): digest(path) for path in
                   (X, CAL_Y, CONTROL_PATH, COEFFICIENTS, FORECASTS, Path(__file__), *sources)},
        "ranking_primary": "tdecision minus deepseek, ROC-AUC, all test with expert fallback",
        "ranking_practical": {"reference": "expert", "lower_ci_threshold": PRACTICAL_AUC},
        "calibration_primary": "tdecision monotone minus raw log loss at 1000 requested, own valid history and test IDs",
        "rank_ensemble": list(MEMBERS), "ensemble_weights": [0.25] * 4,
        "train": "ordered x.csv nested prefixes; own valid IDs or matched intersection of all five call models",
        "epsilon": EPSILON, "slope_penalty": PENALTY_SLOPE, "intercept_penalty": PENALTY_INTERCEPT,
        "draws": DRAWS, "seed": SEED,
    }
    MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def groups_weights(groups, rng):
    codes, levels = pd.factorize(groups, sort=False)
    counts = rng.multinomial(len(levels), np.full(len(levels), 1 / len(levels)), size=DRAWS)
    return counts[:, codes]


def intervals(draws):
    draws = np.asarray(draws)
    valid = draws[np.isfinite(draws)]
    return dict(zip(("lower", "upper"), np.quantile(valid, [0.025, 0.975]))) if len(valid) else {
        "lower": np.nan, "upper": np.nan}


def ranking_stats(score, ids, y, weights):
    """Average ranks for ROC ties, threshold-group AP, stable ID quota ties."""
    order = np.lexsort((ids, -score))
    w = weights[:, order]
    ordered_y = y[order]
    positive = w * ordered_y
    previous = np.r_[0, np.flatnonzero(np.diff(score[order])) + 1]
    tp = np.add.reduceat(positive, previous, axis=1)
    fp = np.add.reduceat(w - positive, previous, axis=1)
    cum_tp, cum_fp = np.cumsum(tp, axis=1), np.cumsum(fp, axis=1)
    positives, negatives = cum_tp[:, -1], cum_fp[:, -1]
    with np.errstate(divide="ignore", invalid="ignore"):
        auc = (tp * (negatives[:, None] - cum_fp + fp / 2)).sum(axis=1) / (positives * negatives)
        precision = np.divide(cum_tp, cum_tp + cum_fp, out=np.zeros_like(cum_tp, dtype=float),
                              where=(cum_tp + cum_fp) > 0)
        ap = (tp * precision).sum(axis=1) / positives
        ranked = {"roc_auc": auc, "ap": ap}
        before = np.cumsum(w, axis=1) - w
        for quota in QUOTAS:
            count = np.maximum(1, np.floor(w.sum(axis=1) * quota)).astype(int)
            take = np.minimum(w, np.maximum(0, count[:, None] - before))
            cases = take @ ordered_y
            ranked[f"capture@{int(quota * 100)}"] = cases / positives
    return ranked, order


def test_slices(table, raw):
    test = table.split.eq("test")
    valid = raw[list(CALL_MODELS)].notna().all(axis=1)
    pay = table.PAY_0.le(0)
    return {
        "all": test,
        "common_valid": test & valid,
        "pay_nonpositive": test & pay,
        "pay_nonpositive_common_valid": test & pay & valid,
        "primary_pair_valid": test & raw[["tdecision", "deepseek"]].notna().all(axis=1),
    }


def operations(records, table, raw):
    rows = []
    runtime = None
    journal = OUT / "local_responses.jsonl"
    if journal.exists():
        with journal.open(encoding="utf-8") as stream:
            runtime = json.loads(next(stream))["run"]["runtime"]
    for (split, model), data in records.groupby(["split", "model"], sort=True):
        elapsed = pd.to_numeric(data.latency_ms, errors="coerce")
        row = dict(split=split, model=model, attempts=len(data), valid=int(data.valid.sum()),
                   coverage=float(data.valid.mean()), latency_ms_median=elapsed.median(),
                   latency_ms_p95=elapsed.quantile(0.95),
                   latency_seconds_total=elapsed.sum(min_count=1) / 1000,
                   local_inference_seconds=elapsed.sum(min_count=1) / 1000 if model == "tdecision" else np.nan,
                   status_counts=json.dumps(data.status.value_counts().to_dict(), ensure_ascii=False))
        for column in data:
            name = column.lower()
            if any(part in name for part in ("rub", "cost", "billed", "reserve")):
                row[column] = pd.to_numeric(data[column], errors="coerce").sum(min_count=1)
        if model == "tdecision":
            row["external_cost_rub"] = 0.0
            row["cost_rub"] = 0.0
            row["upper_rub"] = 0.0
            row["local_runtime"] = runtime
        rows.append(row)
    for split, subset in table.groupby("split", sort=True):
        available = raw.loc[subset.index, "ensemble"].notna()
        members = [row for row in rows if row["split"] == split and row["model"] in MEMBERS]
        rows.append(dict(split=split, model="ensemble", attempts=len(subset) * len(MEMBERS),
                         valid=int(available.sum()), coverage=float(available.mean()),
                         cost_rub=pd.Series([row.get("cost_rub", np.nan) for row in members]).sum(min_count=1),
                         upper_rub=pd.Series([row.get("upper_rub", np.nan) for row in members]).sum(min_count=1),
                         local_inference_seconds=next(row["local_inference_seconds"] for row in members
                                                     if row["model"] == "tdecision")))
    emit("metrics_operations", rows)


def rank_eval(table, raw, rule, target, masks):
    scores, metrics, utility, overlap, paired = [], [], [], [], []
    for slice_name, mask in masks.items():
        ids = table.index[mask]
        y = target.loc[ids].to_numpy()
        if len(ids) == 0:
            continue
        weights = groups_weights(table.loc[ids, "group"], np.random.default_rng(SEED))
        weights = np.vstack((np.ones((1, len(ids)), dtype=int), weights))
        stats, top = {}, {}
        models = ("tdecision", "deepseek") if slice_name == "primary_pair_valid" else RANK_MODELS
        for model in models:
            base = rule.loc[ids, "expert"] if model == "expert" else raw.loc[ids, model]
            rank = base.fillna(rule.loc[ids, "expert"]).round(12)
            value, order = ranking_stats(rank.to_numpy(), ids.to_numpy(), y, weights)
            stats[model] = value
            metrics.append(dict(slice=slice_name, model=model, n=len(ids), events=int(y.sum()),
                                coverage=float(base.notna().mean()), roc_auc=value["roc_auc"][0],
                                ap=value["ap"][0]))
            top[model] = {q: set(order[:max(1, int(len(ids) * q))]) for q in QUOTAS}
            if slice_name == "all":
                scores.append(pd.DataFrame(dict(id=ids, group=table.loc[ids, "group"].to_numpy(),
                                                pay_0=table.loc[ids, "PAY_0"].to_numpy(), y=y, model=model,
                                                raw_score=base.to_numpy(), rank_score=rank.to_numpy(),
                                                valid=base.notna().to_numpy())))
        for model in models:
            for q, chosen in top[model].items():
                defects = int(y[list(chosen)].sum())
                utility.append(dict(slice=slice_name, model=model, quota=q, selected=len(chosen),
                                    defects=defects, capture=defects / y.sum() if y.sum() else np.nan,
                                    precision=defects / len(chosen), overlap_tdecision=len(chosen & top["tdecision"][q])))
        for model, reference in combinations(models, 2):
            for q in QUOTAS:
                first, second = top[model][q], top[reference][q]
                overlap.append(dict(slice=slice_name, quota=q, model=model, reference=reference,
                                    overlap=len(first & second), jaccard=len(first & second) / len(first | second)))
        for model, reference in combinations(models, 2):
            for metric, values in stats[model].items():
                delta = values - stats[reference][metric]
                ci = intervals(delta[1:])
                registered = ""
                if metric == "roc_auc" and model == "tdecision" and slice_name == "all":
                    if reference == "deepseek":
                        registered = "primary"
                    if reference == "expert":
                        registered = "practical"
                paired.append(dict(slice=slice_name, model=model, reference=reference, metric=metric,
                                   n=len(ids), estimate=delta[0], registered=registered, **ci))
    emit("eval_scores", pd.concat(scores, ignore_index=True))
    emit("metrics_ranking", metrics)
    emit("utility_ranking", utility)
    emit("utility_overlap", overlap)
    emit("paired_ranking", paired)


def errors(pd_values, y):
    safe = np.clip(pd_values, EPSILON, 1 - EPSILON)
    return {"brier": (pd_values - y)**2,
            "log_loss": -y * np.log(safe) - (1 - y) * np.log1p(-safe)}


def reliability(rows, bins, values, y, keys):
    x = clip_logit(values)
    a, b = np.nan, np.nan
    if 0 < y.mean() < 1:
        a = brentq(lambda offset: (expit(offset + x) - y).sum(), -40, 40)
        cases, controls = x[y == 1], x[y == 0]
        if cases.min() < controls.max() and controls.min() < cases.max():
            def objective(parameters):
                z = parameters[0] + parameters[1] * x
                error = expit(z) - y
                return (np.logaddexp(0, z) - y * z).sum(), np.array([error.sum(), error @ x])
            estimate = minimize(objective, [a, 1], jac=True, method="BFGS")
            if estimate.success or np.linalg.norm(estimate.jac) < 1e-4:
                b = estimate.x[1]
    rows.append(dict(**keys, n=len(y), events=int(y.sum()), event_rate=y.mean(), mean_pd=values.mean(),
                     calibration_intercept=a, calibration_slope=b,
                     **{metric: error.mean() for metric, error in errors(values, y).items()}))
    # Fixed width, including 1.0 in the final bin.
    codes = np.minimum((values * 10).astype(int), 9)
    count_bins = {key: value for key, value in keys.items() if key not in {"n_used", "train_events"}}
    for code in range(10):
        selected = codes == code
        count = int(selected.sum())
        events = int(y[selected].sum())
        lower, upper = np.nan, np.nan
        if count:
            proportion = events / count
            z = 1.95996398454
            center = (proportion + z**2 / (2 * count)) / (1 + z**2 / count)
            spread = z * np.sqrt(proportion * (1 - proportion) / count + z**2 / (4 * count**2)) / (1 + z**2 / count)
            lower, upper = max(0, center - spread), min(1, center + spread)
        bins.append(dict(**count_bins, bin=code, n=count, events=events, lower=lower, upper=upper,
                         mean_pd=values[selected].mean() if selected.any() else np.nan,
                         event_rate=y[selected].mean() if selected.any() else np.nan))


def calibration_eval(table, raw, target, masks):
    train = labels(CAL_Y, table.index[table.split.eq("calibration")])
    coeff = pd.read_csv(COEFFICIENTS).set_index(["scope", "model", "method", "n_requested"])
    frozen = pd.read_csv(FORECASTS, dtype={"id": str}).set_index(
        ["scope", "model", "method", "n_requested", "id"]).pd.sort_index()
    metrics, bins, paired = [], [], []
    for scope in ("own", "matched"):
        slices = ("own_valid", "pay_nonpositive_own_valid") if scope == "own" else (
            "common_valid", "pay_nonpositive_common_valid")
        for model in ("event_rate", *PD_MODELS):
            candidate = valid_pd(raw, scope, model)
            tests = {}
            for name, selection in zip(slices, (masks["all"], masks["pay_nonpositive"])):
                ids = table.index[candidate & selection]
                if not len(ids):
                    continue
                y = target.loc[ids].to_numpy()
                w = groups_weights(table.loc[ids, "group"], np.random.default_rng(SEED))
                tests[name] = ids, y, w, w.sum(axis=1)
                if model != "event_rate":
                    reliability(metrics, bins, raw.loc[ids, model].to_numpy(), y,
                                dict(scope=scope, slice=name, model=model, method="raw",
                                     n_requested=0, n_used=0, train_events=0))
            for n in SIZES:
                history_ids, train_y = history(table, raw, train, n, scope, model)
                if not tests or len(np.unique(train_y)) < 2:
                    continue
                choices = ("event_rate",) if model == "event_rate" else ("intercept", "monotone")
                trw = groups_weights(table.loc[history_ids, "group"], np.random.default_rng(SEED + 1))
                for method in choices:
                    identity = (scope, model, method, n)
                    fitted = coeff.loc[identity]
                    if model != "event_rate":
                        x = clip_logit(raw.loc[history_ids, model].to_numpy())
                        a, b = optimize(x, train_y, trw, method)
                    for name, (ids, y, w, count) in tests.items():
                        values = frozen.loc[identity].loc[ids].to_numpy()
                        keys = dict(scope=scope, slice=name, model=model, method=method, n_requested=n,
                                    n_used=int(fitted.n_used), train_events=int(fitted.events))
                        reliability(metrics, bins, values, y, keys)
                        if model == "event_rate":
                            continue
                        original = raw.loc[ids, model].to_numpy()
                        original_error = errors(original, y)
                        point_error = errors(values, y)
                        refit = expit(a[:, None] + b[:, None] * clip_logit(original))
                        refit_error = errors(refit, y)
                        for metric in point_error:
                            delta = point_error[metric] - original_error[metric]
                            conditional = (w @ delta) / count
                            refit_delta = ((refit_error[metric] - original_error[metric]) * w).sum(axis=1) / count
                            for uncertainty, draws in (("test_only", conditional), ("train_refit_test", refit_delta)):
                                paired.append(dict(scope=scope, slice=name, model=model, method=method,
                                                   n_requested=n, reference="raw", metric=metric, n=len(ids),
                                                   estimate=delta.mean(), uncertainty=uncertainty, **intervals(draws)))
    emit("metrics_calibration", metrics)
    emit("bins_calibration", bins)
    emit("paired_calibration", paired)


def evaluate():
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    for name, expected in manifest["sha256"].items():
        if digest(Path(name)) != expected:
            raise ValueError(f"Frozen calibration input differs: {name}")
    tick = time.monotonic()
    table, raw, rule, records, _ = load_scores()
    target = labels(TEST_Y, table.index[table.split.eq("test")])
    masks = test_slices(table, raw)
    operations(records, table, raw)
    rank_eval(table, raw, rule, target, masks)
    calibration_eval(table, raw, target, masks)
    (OUT / "eval_manifest.json").write_text(json.dumps({
        "test_sha256": digest(TEST_Y), "calibration_manifest_sha256": digest(MANIFEST),
        "elapsed_seconds": time.monotonic() - tick, "draws": DRAWS, "seed": SEED,
    }, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("controls", "fit", "eval"))
    command = parser.parse_args().command
    with threadpool_limits(limits=1, user_api="blas"):
        {"controls": controls, "fit": fit, "eval": evaluate}[command]()


if __name__ == "__main__":
    main()
