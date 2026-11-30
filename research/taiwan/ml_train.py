"""Preregistered Taiwan ranking controls, broad boosting search and blind scoring."""
import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import lightgbm as lgb
import numpy as np
import optuna
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import MissingIndicator, SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import (FunctionTransformer, MinMaxScaler, OneHotEncoder, OrdinalEncoder, PowerTransformer,
                                   QuantileTransformer, RobustScaler, StandardScaler)
from threadpoolctl import threadpool_limits

from research.evaluate import compare_auc
from research.taiwan.features import (FEATURE_COLUMNS, FEATURE_GROUPS, PRIORITY_COLUMNS, RAW_COLUMNS,
                                      build_features, expert_score, raw_view)

SEED = 20261130
N_TRIALS = 35
OUT = Path("results/taiwan/ml")
DEV = Path("data/taiwan/dev.csv")
HOLDOUT = Path("data/taiwan/holdout_x.csv")
EXTERNAL = Path("data/taiwan/external_x.csv")
PAY = [name for name in RAW_COLUMNS if name.startswith("PAY_") and not name.startswith("PAY_AMT")]
FRACTIONS = (0.01, 0.05, 0.10, 0.25, 0.50, 1)
FIXED = dict(n_estimators=250, num_leaves=31, max_depth=6, min_child_samples=40,
             learning_rate=0.05, colsample_bytree=0.9, subsample=0.9, reg_alpha=0.0,
             reg_lambda=3.0, max_bin=127)
TRANSFORMS = {
    "robust": RobustScaler,
    "yeo_johnson": PowerTransformer,
    "quantile": lambda: QuantileTransformer(n_quantiles=100, output_distribution="normal", random_state=SEED),
    "standard": StandardScaler,
    "minmax": MinMaxScaler,
    "identity": lambda: "passthrough",
}


def booster(params, seed):
    return lgb.LGBMClassifier(**params, random_state=seed, subsample_freq=1, n_jobs=2,
                              verbosity=-1, deterministic=True, force_col_wise=True, metric="auc")


def boost_score(model, x):
    return model.booster_.predict(x, raw_score=True, num_threads=2)


def views(frame):
    raw = raw_view(frame)
    engineered = build_features(frame)
    assert list(raw.columns) == list(RAW_COLUMNS) and list(engineered.columns) == list(FEATURE_COLUMNS)
    x = pd.concat([raw, engineered], axis=1)
    assert x.columns.is_unique and not np.isinf(x.to_numpy(dtype=float)).any()
    return x, expert_score(engineered)


def status_indicators(values):
    status = np.asarray(values, dtype=float)
    return np.column_stack([status == code for code in (-2, -1, 0)]).astype(float)


def logistic(x, encoding, transform):
    num = list(x.columns) if encoding == "numeric" else [name for name in x.columns if name not in PAY]
    pipeline = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), TRANSFORMS[transform]())
    columns = [("numerics", pipeline, num), ("missing", MissingIndicator(features="all"), num)]
    if encoding == "ohe":
        categories = [[-2, -1, 0, *range(1, 10), 100]] * len(PAY)
        categorical = make_pipeline(SimpleImputer(strategy="constant", fill_value=100),
                                    OneHotEncoder(categories=categories, handle_unknown="error"))
        columns.append(("status", categorical, PAY))
    if encoding == "oe":
        ordinal = make_pipeline(
            FunctionTransformer(np.clip, kw_args={"a_min": 0, "a_max": None}),
            SimpleImputer(strategy="constant", fill_value=0, keep_empty_features=True),
            OrdinalEncoder(categories=[list(range(10))] * len(PAY)),
        )
        columns.extend([
            ("status", ordinal, PAY),
            ("status_special_codes", FunctionTransformer(status_indicators), PAY),
            ("status_missing", MissingIndicator(features="all"), PAY),
        ])
    return make_pipeline(ColumnTransformer(columns), LogisticRegression(
        C=1, max_iter=800, solver="newton-cholesky", random_state=SEED))


def groups_prefix(groups, train, fraction, fold):
    rng = np.random.default_rng(SEED + int(fold))
    keys = rng.permutation(pd.unique(groups.iloc[train]))
    selected = keys[:max(1, round(fraction * len(keys)))]
    return train[groups.iloc[train].isin(selected).to_numpy()]


def tuned_search(x, y, folds, pool):
    fold_log = []
    winning = []

    for seed in (SEED, SEED + 1):
        kept = {"value": -np.inf}

        def objective(trial):
            depth = trial.suggest_int("max_depth", 3, 12)
            params = {
                "num_leaves": trial.suggest_int("num_leaves", 8, 96),
                "max_depth": depth,
                "min_child_samples": trial.suggest_int("min_child_samples", 12, 180, log=True),
                "learning_rate": trial.suggest_float("learning_rate", 0.015, 0.20, log=True),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.65, 1),
                "subsample": trial.suggest_float("subsample", 0.65, 1),
                "reg_alpha": trial.suggest_float("reg_alpha", 0.0001, 30, log=True),
                "reg_lambda": trial.suggest_float("reg_lambda", 0.0001, 30, log=True),
                "max_bin": trial.suggest_categorical("max_bin", [63, 127, 255]),
            }
            params["num_leaves"] = min(params["num_leaves"], 2 ** depth)
            trial.set_user_attr("effective_params", params)
            predictions = np.empty(len(y))
            scores, counts = [], []

            def fit_fold(fold_data):
                fold, train, test, inner, stop = fold_data
                start = time.perf_counter()
                early = booster(dict(params, n_estimators=450), seed)
                early.fit(x.iloc[inner], y.iloc[inner], eval_set=[(x.iloc[stop], y.iloc[stop])],
                          eval_metric="auc", callbacks=[lgb.early_stopping(35, first_metric_only=True, verbose=False)])
                count = early.best_iteration_
                model = booster(dict(params, n_estimators=count), seed).fit(x.iloc[train], y.iloc[train])
                scores_fold = boost_score(model, x.iloc[test])
                detail = {"seed": seed, "trial": trial.number, "fold": fold, "iterations": count,
                          "auc": roc_auc_score(y.iloc[test], scores_fold), "seconds": time.perf_counter() - start}
                return test, scores_fold, detail

            for batch in (folds[:2], folds[2:4], folds[4:]):
                for test, prediction, detail in pool.map(fit_fold, batch):
                    predictions[test] = prediction
                    scores.append(detail["auc"])
                    counts.append(detail["iterations"])
                    fold_log.append(detail)
                trial.report(float(np.mean(scores)), len(scores))
                if len(scores) < len(folds) and trial.should_prune():
                    raise optuna.TrialPruned()
            value = float(np.mean(scores))
            trial.set_user_attr("fold_iterations", counts)
            if value > kept["value"]:
                kept.update(predictions=predictions, value=value)
            return value

        study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed),
                                    pruner=optuna.pruners.MedianPruner(n_startup_trials=8, n_warmup_steps=2))

        def write_progress(study, _trial):
            study.trials_dataframe().to_csv(OUT / f"optuna_{seed}.csv", index=False)
            pd.DataFrame(fold_log).to_csv(OUT / "optuna_folds.csv", index=False)

        study.optimize(objective, n_trials=N_TRIALS, callbacks=[write_progress])
        winning.append((study.best_trial, seed, kept["predictions"]))
    return max(winning, key=lambda row: (row[0].value, -row[1], -row[0].number))


def run(pool):
    dev = pd.read_csv(DEV, dtype={"id": str, "group": str}).sort_values("id").reset_index(drop=True)
    closed = pd.read_csv(HOLDOUT, dtype={"id": str, "group": str}).sort_values("id")
    external = pd.read_csv(EXTERNAL, dtype={"id": str, "group": str}).sort_values("id")
    holdout = pd.concat([closed, external], ignore_index=True)
    assert "y" not in holdout and dev.id.is_unique and holdout.id.is_unique
    assert not set(dev.id) & set(holdout.id) and not set(dev.group) & set(holdout.group)
    assert dev.group.notna().all() and holdout.group.notna().all() and dev.fold.notna().all()
    assert dev.groupby("group").fold.nunique().max() == 1
    y, groups = dev.y, dev.group
    assert set(y) == {0, 1}
    x, rule = views(dev)
    hold_x, hold_rule = views(holdout)
    raw = list(RAW_COLUMNS)
    folds = []
    for fold in sorted(dev.fold.unique()):
        train, test = np.flatnonzero(dev.fold.ne(fold)), np.flatnonzero(dev.fold.eq(fold))
        splitter = StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=SEED + int(fold))
        inner, stop = next(splitter.split(x.iloc[train], y.iloc[train], groups.iloc[train]))
        folds.append((fold, train, test, train[inner], train[stop]))
    assert len(folds) == 5
    output = dev[["id", "group", "y", "fold"]].assign(expert_rule=rule)
    blind = holdout[["id"]].assign(expert_rule=hold_rule)
    fits = []
    logit_scores = []

    def cv(name, data, hold, create, score, fraction=1, hold_prediction=True):
        predictions = np.empty(len(y))

        def fit_fold(item):
            i, (fold, train, test, *_inner) = item
            train = groups_prefix(groups, train, fraction, fold)
            started = time.perf_counter()
            model = create(i).fit(data.iloc[train], y.iloc[train])
            prediction = score(model, data.iloc[test])
            row = {
                "model": name, "fold": fold, "fraction": fraction, "n_train": len(train),
                "events_train": int(y.iloc[train].sum()), "n_test": len(test),
                "events_test": int(y.iloc[test].sum()), "auc": roc_auc_score(y.iloc[test], prediction),
                "seconds": time.perf_counter() - started,
            }
            if hasattr(model, "named_steps"):
                step = model.named_steps["logisticregression"]
                row["solver_iterations"] = int(step.n_iter_.max())
            return test, prediction, row

        rows = []
        for test, prediction, row in pool.map(fit_fold, enumerate(folds)):
            predictions[test] = prediction
            rows.append(row)
        output[name] = predictions
        fits.extend(rows)
        if hold_prediction:
            indices = groups_prefix(groups, np.arange(len(y)), fraction, 50)
            model = create(None).fit(data.iloc[indices], y.iloc[indices])
            blind[name] = score(model, hold)
        return float(np.mean([row["auc"] for row in rows]))

    for encoding in ("numeric", "oe", "ohe"):
        for transform in TRANSFORMS:
            if transform == "identity" and encoding != "numeric":
                continue
            name = f"logit_{encoding}_{transform}"
            value = cv(name, x, hold_x, lambda _: logistic(x, encoding, transform),
                       lambda estimator, inputs: estimator.decision_function(inputs))
            logit_scores.append({"model": name, "encoding": encoding, "scaler": transform,
                                 "same_facts": True, "mean_fold_auc": value})
    pd.DataFrame(logit_scores).to_csv(OUT / "logit_matrix.csv", index=False)
    print("Logistic matrix complete", flush=True)

    def fixed(_):
        return booster(FIXED, SEED)

    cv("boosting_raw_fixed", x[raw], hold_x[raw], fixed, boost_score)
    cv("boosting_full_fixed", x, hold_x, fixed, boost_score)
    compact = [*raw, *PRIORITY_COLUMNS]
    cv("boosting_compact_fixed", x[compact], hold_x[compact], fixed, boost_score)
    for group, remove in FEATURE_GROUPS.items():
        cols = [name for name in x if name not in remove]
        cv(f"boosting_without_{group}", x[cols], hold_x[cols], fixed, boost_score)
    for fraction in FRACTIONS[:-1]:
        cv(f"boosting_history_{fraction:g}", x, hold_x, fixed, boost_score, fraction)
    pd.DataFrame(fits).to_csv(OUT / "fold_fits.csv", index=False)
    print("Fixed boosting comparisons complete", flush=True)
    winner, seed, predictions = tuned_search(x, y, folds, pool)
    rounds = winner.user_attrs["fold_iterations"]
    tuned_params = winner.user_attrs["effective_params"]

    def tuned(index):
        count = int(np.median(rounds)) if index is None else rounds[index]
        return booster(dict(tuned_params, n_estimators=count), seed)

    model = tuned(None).fit(x, y)
    output["boosting_tuned"] = predictions
    blind["boosting_tuned"] = boost_score(model, hold_x)
    model.booster_.save_model(str(OUT / "boosting_tuned.txt"))
    cv("boosting_raw_at_tuned", x[raw], hold_x[raw], tuned, boost_score)
    output.to_csv(OUT / "scores_oof.csv", index=False)
    blind.iloc[:len(closed)].to_csv(OUT / "scores_holdout.csv", index=False)
    blind.iloc[len(closed):].to_csv(OUT / "scores_external.csv", index=False)
    pd.DataFrame(fits).to_csv(OUT / "fold_fits.csv", index=False)
    rows = []
    for name in blind.columns.drop("id"):
        rows.append({"model": name, "auc": roc_auc_score(y, output[name]),
                     "ap": average_precision_score(y, output[name]), "mean_fold_auc": np.mean([
                        roc_auc_score(y.iloc[test], output[name].iloc[test]) for _, _, test, *_ in folds])})
    pd.DataFrame(rows).to_csv(OUT / "metrics_oof.csv", index=False)
    best = max(logit_scores, key=lambda row: row["mean_fold_auc"])
    comparable = max((row for row in logit_scores if row["same_facts"]), key=lambda row: row["mean_fold_auc"])
    contrasts = {
        "boosting_tuned": ["boosting_full_fixed", "boosting_raw_at_tuned", "expert_rule", comparable["model"]],
        "boosting_full_fixed": ["boosting_raw_fixed", "boosting_compact_fixed",
                               *[f"boosting_without_{group}" for group in FEATURE_GROUPS],
                               *[f"boosting_history_{size:g}" for size in FRACTIONS[:-1]]],
    }
    paired = [row for model_name, controls in contrasts.items()
              for row in compare_auc(output, model_name, controls, "dev_oof")]
    pd.DataFrame(paired).to_csv(OUT / "paired_oof.csv", index=False)
    shap = model.booster_.predict(hold_x.iloc[:len(closed)], pred_contrib=True, num_threads=2)
    error = float(np.max(np.abs(shap.sum(axis=1) - blind["boosting_tuned"].iloc[:len(closed)])))
    assert error < 1e-8
    np.savez_compressed(OUT / "shap_holdout.npz", ids=closed.id.to_numpy(dtype=str),
                        feature_names=np.array(x.columns, dtype=str), values=shap[:, :-1],
                        base=shap[:, -1], feature_values=hold_x.iloc[:len(closed)].to_numpy(dtype=float))
    metadata = {
        "seed": SEED, "studies": [SEED, SEED + 1], "trials_per_study": N_TRIALS,
        "winner_seed": seed, "winner_trial": winner.number, "winner_mean_fold_auc": winner.value,
        "winner_params": tuned_params, "winner_fold_iterations": rounds,
        "fixed_parameters": FIXED, "logit_best_overall": best, "logit_best_comparable": comparable,
        "feature_names": x.columns.tolist(), "shap_scale": "positive-class raw margin",
        "shap_max_additivity_error": error, "versions": {"lightgbm": lgb.__version__, "optuna": optuna.__version__},
        "sha256": {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in
                   (DEV, HOLDOUT, EXTERNAL, Path(__file__), Path("research/taiwan/features.py"))},
    }
    (OUT / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=1, user_api="blas"), ThreadPoolExecutor(max_workers=5) as pool:
        run(pool)


if __name__ == "__main__":
    main()
