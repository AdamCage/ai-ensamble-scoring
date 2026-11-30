"""Score the frozen fresh cohort with previously specified development-only controls."""
import hashlib
import json
import platform
from collections import Counter
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import sklearn
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder
from threadpoolctl import threadpool_limits

from research.taiwan.features import RAW_COLUMNS
from research.taiwan.ml_train import booster, groups_prefix, logistic, views
from research.taiwan.prepare import key, sheet

BASE = Path("data/taiwan")
COHORT = BASE / "fresh" / "x.csv"
PREVIOUS = Path("results/taiwan")
OUT = PREVIOUS / "fresh"
FROZEN = PREVIOUS / "freeze.json"
MODEL = PREVIOUS / "ml" / "boosting_tuned.txt"
TRAINING_META = PREVIOUS / "ml" / "metadata.json"
LOGISTIC = "logit_ohe_yeo_johnson"
MAPPING = {"expert": "expert_rule", "boosting": "boosting_tuned", "logistic": LOGISTIC}
SOURCE = BASE / "source" / "uci_350.zip"
CONTEXT = ("AGE", "EDUCATION", "MARRIAGE", "SEX")
CONTEXT_CATEGORIES = {
    "EDUCATION": [1, 2, 3, 4], "MARRIAGE": [1, 2, 3], "SEX": [1, 2],
}


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def validate_original(paths):
    manifest = json.loads(FROZEN.read_text(encoding="utf-8"))
    actual = {path.as_posix(): digest(path) for path in paths}
    for path, digest_value in actual.items():
        if manifest["files"].get(path) != digest_value:
            raise ValueError(f"{path} differs from original freeze")
    return actual


def data_table(path, targets=False, context=False):
    fields = ["id", "group", *RAW_COLUMNS]
    if targets:
        fields.append("y")
    if context:
        fields.extend(CONTEXT)
    header = pd.read_csv(path, nrows=0)
    if not targets and set(header.columns.str.upper()) & {"Y", "TARGET", "DEFAULT PAYMENT NEXT MONTH"}:
        raise ValueError(f"Outcome column in blind input: {path}")
    values = pd.read_csv(path, usecols=fields, dtype={"id": str, "group": str})
    if values.id.isna().any() or values.id.duplicated().any() or values.group.isna().any():
        raise ValueError("Expected distinct IDs and known dependency groups")
    return values.sort_values("id").reset_index(drop=True)


def context_from_workbook(dev_ids):
    source = sheet()
    locations = {name: source.row_values(1, start_colx=0, end_colx=24).index(name)
                 for name in CONTEXT}
    needed = set(dev_ids)
    rows = []
    counts = Counter()
    for row in range(2, source.nrows):
        source_id = int(source.cell_value(row, 0))
        occurrence = counts[source_id]
        counts[source_id] += 1
        ident = key("observation", f"{source_id}/{occurrence}")
        if ident in needed:
            rows.append({"id": ident, **{name: source.cell_value(row, col)
                                        for name, col in locations.items()}})
    frame = pd.DataFrame(rows).set_index("id")
    if not frame.index.is_unique or set(frame.index) != needed:
        raise ValueError("Workbook context does not match the old development IDs")
    return frame.loc[dev_ids].reset_index(drop=True)


def full_view(base, context):
    values = context.loc[:, list(CONTEXT)].apply(pd.to_numeric, errors="coerce")
    years = values["AGE"]
    values["AGE"] = years.where(np.isfinite(years) & years.gt(0) & years.mod(1).eq(0))
    for name, categories in CONTEXT_CATEGORIES.items():
        values[name] = values[name].where(values[name].isin(categories))
    if not values.index.equals(base.index):
        raise ValueError("Context table does not align with financial inputs")
    return base.join(values)


def full_logistic(features):
    model = logistic(features.drop(columns=list(CONTEXT_CATEGORIES)), "ohe", "yeo_johnson")
    categorical = make_pipeline(SimpleImputer(strategy="constant", fill_value=100, keep_empty_features=True),
                                OneHotEncoder(categories=[[*levels, 100] for levels in CONTEXT_CATEGORIES.values()]))
    model.steps[0][1].transformers.append(("context", categorical, list(CONTEXT_CATEGORIES)))
    return model


def score(table, model, linear, expected):
    features, expert = views(table)
    if features.columns.tolist() != expected or model.feature_name() != expected:
        raise ValueError("Control feature order differs from frozen training")
    result = pd.DataFrame({
        "id": table.id, "expert": expert, "boosting": model.predict(features, raw_score=True, num_threads=2),
        "logistic": linear.decision_function(features),
    }).set_index("id")
    if not np.isfinite(result.to_numpy()).all():
        raise ValueError("Non-finite control score")
    return result


def main():
    old_cohorts = {name: (BASE / f"{name}_x.csv", PREVIOUS / "ml" / f"scores_{name}.csv")
                   for name in ("holdout", "external")}
    split_path = BASE / "splits.csv"
    dev_path = BASE / "dev.csv"
    approved = validate_original([
        split_path, dev_path, MODEL, TRAINING_META, SOURCE, Path("research/taiwan/features.py"),
        Path("research/taiwan/ml_train.py"), *[path for pair in old_cohorts.values() for path in pair],
    ])
    split = pd.read_csv(split_path, usecols=["id", "group", "split"], dtype={"id": str, "group": str})
    fresh = data_table(COHORT, context=True)
    if (len(fresh) != 1000 or set(fresh.id) & set(split.id) or set(fresh.group) & set(split.group)):
        raise ValueError("Expected 1,000 previously unused accounts from previously unused groups")
    dev = data_table(dev_path, targets=True)
    old_dev = split.loc[split.split.eq("dev")].set_index("id").sort_index()
    if not dev.set_index("id").group.equals(old_dev.group) or set(dev.y.unique()) != {0, 1}:
        raise ValueError("Old development population differs from frozen split")
    training = json.loads(TRAINING_META.read_text(encoding="utf-8"))
    if training["logit_best_overall"]["model"] != LOGISTIC:
        raise ValueError("Original winning logistic recipe differs")
    expected = training["feature_names"]
    dev_features, _ = views(dev)
    if dev_features.columns.tolist() != expected:
        raise ValueError("Old development feature matrix differs")
    selected = groups_prefix(dev.group, np.arange(len(dev)), 1, 50)
    model = lgb.Booster(model_file=str(MODEL))
    train_full = full_view(dev_features, context_from_workbook(dev.id))
    fresh_full = full_view(views(fresh)[0], fresh)
    n_estimators = int(np.median(training["winner_fold_iterations"]))
    full_parameters = dict(training["winner_params"], n_estimators=n_estimators)
    full_seed = training["winner_seed"]
    errors = {}
    with threadpool_limits(limits=1, user_api="blas"):
        linear = logistic(dev_features, "ohe", "yeo_johnson").fit(dev_features.iloc[selected], dev.y.iloc[selected])
        for name, (x_path, scores_path) in old_cohorts.items():
            closed = data_table(x_path)
            observed = score(closed, model, linear, expected)
            old_scores = pd.read_csv(scores_path, usecols=["id", *MAPPING.values()], dtype={"id": str}).set_index("id")
            if not old_scores.index.is_unique or set(old_scores.index) != set(observed.index):
                raise ValueError(f"{name}: frozen control IDs differ")
            errors[name] = {new: float((observed[new] - old_scores.loc[observed.index, old]).abs().max())
                            for new, old in MAPPING.items()}
            if max(errors[name].values()) > 1e-10:
                raise ValueError(f"{name}: control replay errors exceeded tolerance: {errors[name]}")
        controls = score(fresh, model, linear, expected)
        full_boosting = booster(full_parameters, full_seed).fit(
            train_full.iloc[selected], dev.y.iloc[selected],
            categorical_feature=list(CONTEXT_CATEGORIES),
        )
        controls["boosting_full"] = full_boosting.booster_.predict(fresh_full, raw_score=True, num_threads=2)
        full_linear = full_logistic(train_full).fit(train_full.iloc[selected], dev.y.iloc[selected])
        controls["logistic_full"] = full_linear.decision_function(fresh_full)
        if not np.isfinite(controls.to_numpy()).all():
            raise ValueError("Non-finite extended control score")
    OUT.mkdir(parents=True, exist_ok=True)
    score_path = OUT / "controls.csv"
    controls.to_csv(score_path)
    (OUT / "controls_metadata.json").write_text(json.dumps({
        "n": len(controls), "fresh_groups": fresh.group.nunique(),
        "old_id_overlap": 0, "old_group_overlap": 0,
        "training": {"population": "original development", "rows": len(selected),
                     "groups": dev.group.nunique(), "events": int(dev.iloc[selected].y.sum())},
        "features": expected,
        "features_full": train_full.columns.tolist(),
        "full_recipe": {"same_winner_params": full_parameters, "seed": full_seed,
                        "age": "positive integer years; all other values missing",
                        "legal_context_codes": CONTEXT_CATEGORIES,
                        "other_categorical_codes": "missing; explicit one-hot category for logistic, native missing for LightGBM",
                        "training_context_source": SOURCE.as_posix(),
                        "training_context_columns": list(CONTEXT),
                        "train_missing_counts": train_full[list(CONTEXT)].isna().sum().to_dict(),
                        "fresh_missing_counts": fresh_full[list(CONTEXT)].isna().sum().to_dict()},
        "scores": {"expert": "frozen rule; [0,1] risk ranking",
                   "boosting": "original serialized LightGBM; positive-class raw margin",
                   "logistic": "original OHE and Yeo-Johnson recipe; positive-class decision function",
                   "boosting_full": "same tuned settings, retrained on original development plus context; raw margin",
                   "logistic_full": "same original logistic settings plus age and one-hot categorical context; decision function"},
        "original_replay_max_abs_error": errors,
        "replay_absolute_tolerance": 1e-10,
        "versions": {"python": platform.python_version(), "lightgbm": lgb.__version__,
                     "sklearn": sklearn.__version__, "pandas": pd.__version__, "numpy": np.__version__},
        "sha256": {**approved, **{path.as_posix(): digest(path) for path in
                                  (COHORT, FROZEN, score_path, Path(__file__))}},
    }, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"n": len(controls), "replay_max_abs_error": errors}))


if __name__ == "__main__":
    main()
