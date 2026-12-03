"""Offline learning curves from the already-released Taiwan Decision cohort."""
import argparse
import hashlib
import json
import platform
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import scipy
import sklearn
from scipy.optimize import minimize
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits

from research.taiwan.ml_train import views
from research.taiwan_fresh.controls import full_logistic, full_view

OUT = Path("public/cold-start/learning")
ROOT = Path("data/taiwan/decision")
SCORES = Path("results/taiwan/decision/local.csv")
DESIGN = OUT / "design.csv.gz"
CAL = OUT / "calibration.csv"
PREDICTIONS = OUT / "predictions.csv.gz"
OUTCOMES = OUT / "outcomes.csv"
EPS = 1e-6
SIZES = (0, 25, 50, 100, 250, 500, 1000)
SEEDS = tuple(range(20261203, 20261223))
PARAMS = dict(objective="binary", learning_rate=0.05, num_leaves=7, max_depth=3,
              max_bin=63, lambda_l2=5.0, feature_pre_filter=False,
              num_threads=2, seed=20261203, deterministic=True, force_col_wise=True,
              verbosity=-1)
ROUNDS = 100


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_csv(frame, path):
    tmp = path.with_name(path.name + ".tmp")
    compression = {"method": "gzip", "mtime": 0} if path.suffix == ".gz" else None
    frame.to_csv(tmp, index=False, compression=compression, lineterminator="\n")
    tmp.replace(path)


def label_table(path, expected):
    frame = pd.read_csv(path, dtype={"id": str}).set_index("id")
    if not frame.index.is_unique or set(frame.index) != set(expected) or set(frame.y) != {0, 1}:
        raise ValueError(f"Labels do not match {path}")
    return frame.loc[expected, "y"].astype(int)


def cohort():
    table = pd.read_csv(DESIGN, dtype={"id": str, "group": str}).set_index("id")
    if not table.index.is_unique or not table.group.is_unique or table.group.isna().any():
        raise ValueError("Expected distinct IDs and groups")
    if table.split.value_counts().to_dict() != {"calibration": 1000, "test": 1000}:
        raise ValueError("Unexpected split sizes")
    if not table.foundation.between(0, 1).all() or "y" in table:
        raise ValueError("Expected complete fixed foundation scores and label-free design")
    return table


def export_design():
    x = pd.read_csv(ROOT / "x.csv", dtype={"id": str, "group": str})
    q = pd.read_csv(SCORES, dtype={"id": str})
    if not q.model.eq("tdecision").all() or not q.status.eq("ok").all() or set(q.id) != set(x.id):
        raise ValueError("Unexpected original score contract")
    design = x.merge(q[["id", "score"]].rename(columns={"score": "foundation"}),
                     on="id", validate="one_to_one")
    development = design.loc[design.split.eq("calibration"), "id"]
    labels = label_table(ROOT / "calibration_y.csv", development)
    save_csv(design, DESIGN)
    save_csv(labels.reset_index(), CAL)


def adjusted(train, y, z, test, z_test, slope=True):
    """Sum logistic loss with mild intercept and L2 shrinkage."""
    train = np.asarray(train)
    test = np.asarray(test)
    center = float(logit((y.sum() + 0.5) / (len(y) + 1)) - z.mean())
    start = np.zeros(train.shape[1] + 2)
    start[:2] = center, 1.0
    train = np.column_stack([np.ones(len(y)), z, train])
    test = np.column_stack([np.ones(len(test)), z_test, test])
    target = np.zeros_like(start)
    target[1] = 1.0
    penalty = np.ones_like(start)
    penalty[0] = 0.01

    def objective(coefs):
        logits = train @ coefs
        delta = coefs - target
        return (
            np.sum(np.logaddexp(0, logits) - y * logits) + 0.5 * (penalty * delta) @ delta,
            train.T @ (expit(logits) - y) + penalty * delta,
        )

    bounds = [(None, None), (0.0, None) if slope else (1.0, 1.0)]
    fit = minimize(objective, start, jac=True, method="L-BFGS-B",
                   bounds=bounds + [(None, None)] * (len(start) - 2),
                   options={"maxiter": 1500, "ftol": 1e-12, "gtol": 1e-7})
    if not fit.success:
        raise RuntimeError(f"Prior optimization failed: {fit.message}")
    return train @ fit.x, test @ fit.x, fit.x[:2]


def boosted(train, y, test, base_train=None, base_test=None):
    params = PARAMS | {"min_data_in_leaf": max(4, round(len(y) * 0.04))}
    data = lgb.Dataset(train, label=y, init_score=base_train)
    model = lgb.train(params, data, num_boost_round=ROUNDS)
    logits = model.predict(test, raw_score=True, num_threads=2)
    return logits if base_test is None else base_test + logits


def fit_models(train, y, z, test, z_test):
    if len(np.unique(y)) != 2:
        raise ValueError("Registered sample needs both classes")
    logistic = full_logistic(train)
    preprocessor, linear = logistic.steps[0][1], logistic.steps[-1][1]
    x = preprocessor.fit_transform(train)
    x_test = preprocessor.transform(test)
    x = x.toarray() if scipy.sparse.issparse(x) else x
    x_test = x_test.toarray() if scipy.sparse.issparse(x_test) else x_test
    linear.fit(x, y)
    empty, empty_test = x[:, :0], x_test[:, :0]
    _, intercept, int_coefs = adjusted(empty, y, z, empty_test, z_test, slope=False)
    base_train, platt, platt_coefs = adjusted(empty, y, z, empty_test, z_test)
    _, prior, prior_coefs = adjusted(x, y, z, x_test, z_test)
    return {
        "constant": np.full(len(test), logit((y.sum() + 0.5) / (len(y) + 1))),
        "intercept": intercept,
        "platt": platt,
        "logistic": linear.decision_function(x_test),
        "lightgbm": boosted(train, y, test),
        "prior_linear": prior,
        "prior_boost": boosted(train, y, test, base_train, platt),
    }, {"intercept": int_coefs, "platt": platt_coefs, "prior_linear": prior_coefs}


def fit():
    start = time.perf_counter()
    table = cohort()
    cal = table.index[table.split.eq("calibration")]
    test = table.index[table.split.eq("test")]
    y = label_table(CAL, cal)
    x = full_view(views(table)[0], table)
    z = logit(np.clip(table.foundation, EPS, 1 - EPS))
    splits = []
    forecasts = []
    coefficients = []
    timings = []
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        order = rng.permutation(np.sort(cal))
        splits.append(pd.DataFrame({"seed": seed, "id": order, "order": np.arange(1, len(order)+1)}))
    for n in SIZES:
        plans = [(0, cal if n else [])] if n in (0, 1000) else [
            (seed, order.id.iloc[:n].tolist()) for seed, order in zip(SEEDS, splits)
        ]
        for seed, train in plans:
            tick = time.perf_counter()
            model_scores = {"foundation": z.loc[test].to_numpy()}
            if n:
                fitted, coefs = fit_models(x.loc[train], y.loc[train].to_numpy(),
                                           z.loc[train].to_numpy(), x.loc[test], z.loc[test].to_numpy())
                model_scores.update(fitted)
                coefficients.extend({"n": n, "seed": seed, "model": model,
                                     "intercept": pair[0], "slope": pair[1]}
                                    for model, pair in coefs.items())
            timings.append({"n": n, "seed": seed, "events": int(y.loc[train].sum()),
                            "fit_predict_seconds_all_methods": time.perf_counter() - tick})
            forecasts.extend(pd.DataFrame({"id": test, "n": n, "seed": seed, "model": model,
                                           "p": np.clip(expit(values), EPS, 1 - EPS)})
                             for model, values in model_scores.items())
    save_csv(pd.concat(splits, ignore_index=True), OUT / "splits.csv.gz")
    save_csv(pd.concat(forecasts, ignore_index=True), PREDICTIONS)
    save_csv(pd.DataFrame(coefficients), OUT / "coefficients.csv")
    save_csv(pd.DataFrame(timings), OUT / "fit_runs.csv")
    files = [DESIGN, CAL, PREDICTIONS, OUT / "splits.csv.gz", OUT / "protocol.md", Path(__file__),
             Path("research/taiwan/ml_train.py"), Path("research/taiwan/features.py"),
             Path("research/taiwan_fresh/controls.py")]
    manifest = {
        "sha256": {path.as_posix(): digest(path) for path in files},
        "versions": {"python": platform.python_version(), "numpy": np.__version__,
                     "pandas": pd.__version__, "lightgbm": lgb.__version__,
                     "sklearn": sklearn.__version__, "scipy": scipy.__version__},
        "feature_columns": x.columns.tolist(),
        "elapsed_seconds": time.perf_counter() - start,
    }
    (OUT / "fit_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("export", "fit"))
    args = parser.parse_args()
    with threadpool_limits(limits=1, user_api="blas"):
        (export_design if args.phase == "export" else fit)()


if __name__ == "__main__":
    main()


