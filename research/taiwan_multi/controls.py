"""Score the multi-model cohort with unchanged, previously selected controls."""
import json
import platform
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import sklearn
from threadpoolctl import threadpool_limits

from research.evaluate import indexed_csv, require_ids
from research.taiwan.ml_train import groups_prefix, logistic, views
from research.taiwan_fresh.controls import (BASE, COHORT as FRESH_X, MODEL as FINANCIAL_MODEL,
                                           OUT as FRESH, SOURCE, context_from_workbook, data_table,
                                           digest, full_logistic, full_view, validate_original)

X = BASE / "multi" / "x.csv"
OUT = Path("results/taiwan/multi")
FRESH_META = FRESH / "controls_metadata.json"
FRESH_SCORE = FRESH / "controls.csv"
FULL_MODEL = FRESH / "shap_full_booster.txt"
TOLERANCE = 1e-10


def registered(manifest, files):
    expected = json.loads(manifest.read_text(encoding="utf-8"))["files"]
    checked = {}
    for path in files:
        name = path.as_posix()
        actual = digest(path)
        if expected.get(name) != actual:
            raise ValueError(f"{name} differs from {manifest}")
        checked[name] = actual
    return checked


def predict(table, financial_model, full_model, financial_logit, full_logit, frozen):
    raw, rule = views(table)
    full = full_view(raw, table)
    if (raw.columns.tolist() != frozen["features"] or full.columns.tolist() != frozen["features_full"]
            or financial_model.feature_name() != frozen["features"] or full_model.feature_name() != frozen["features_full"]):
        raise ValueError("Model or design matrix differs from the frozen feature ordering")
    scores = pd.DataFrame({
        "id": table.id, "expert": rule, "boosting": financial_model.predict(raw, raw_score=True, num_threads=2),
        "logistic": financial_logit.decision_function(raw),
        "boosting_full": full_model.predict(full, raw_score=True, num_threads=2),
        "logistic_full": full_logit.decision_function(full),
    }).set_index("id")
    if not np.isfinite(scores.to_numpy()).all() or not scores.expert.between(0, 1).all():
        raise ValueError("Non-finite or invalid control score")
    return scores


def main():
    old_split_path = BASE / "splits.csv"
    dev_path = BASE / "dev.csv"
    verified = validate_original([
        SOURCE, old_split_path, dev_path, FINANCIAL_MODEL, Path("research/taiwan/features.py"),
        Path("research/taiwan/ml_train.py"),
    ])
    verified.update(registered(FRESH / "registration.json", [FRESH_X]))
    verified.update(registered(FRESH / "freeze.json", [FRESH_META, FRESH_SCORE,
                                                       Path("research/taiwan_fresh/controls.py")]))
    verified.update(registered(FRESH / "extra_blind_files.json", [FULL_MODEL]))
    frozen = json.loads(FRESH_META.read_text(encoding="utf-8"))
    old = pd.read_csv(old_split_path, usecols=["id", "group", "split"], dtype={"id": str, "group": str})
    fresh = data_table(FRESH_X, context=True)
    multi = data_table(X, context=True)
    if len(multi) != 1000 or not multi.group.is_unique:
        raise ValueError("Expected 1,000 observations in 1,000 distinct dependency groups")
    if set(multi.id) & (set(old.id) | set(fresh.id)) or set(multi.group) & (set(old.group) | set(fresh.group)):
        raise ValueError("New cohort overlaps an earlier cohort by ID or dependency group")
    dev = data_table(dev_path, targets=True)
    original_dev = old.loc[old.split.eq("dev")].set_index("id").sort_index()
    if not dev.set_index("id").group.equals(original_dev.group) or set(dev.y.unique()) != {0, 1}:
        raise ValueError("Training rows differ from the original split")
    selection = groups_prefix(dev.group, np.arange(len(dev)), 1, 50)
    raw, _ = views(dev)
    train_full = full_view(raw, context_from_workbook(dev.id))
    model = lgb.Booster(model_file=str(FINANCIAL_MODEL))
    model_full = lgb.Booster(model_file=str(FULL_MODEL))
    prior_scores = indexed_csv(FRESH_SCORE)
    with threadpool_limits(limits=1, user_api="blas"):
        linear = logistic(raw, "ohe", "yeo_johnson").fit(raw.iloc[selection], dev.y.iloc[selection])
        linear_full = full_logistic(train_full).fit(train_full.iloc[selection], dev.y.iloc[selection])
        replay = predict(fresh, model, model_full, linear, linear_full, frozen)
        require_ids(replay, prior_scores.index, "Fresh forecasts")
        errors = (replay - prior_scores).abs().max().to_dict()
        if len(errors) != 5 or not np.isfinite(list(errors.values())).all() or max(errors.values()) > TOLERANCE:
            raise ValueError(f"Original forecasts failed replay check: {errors}")
        scores = predict(multi, model, model_full, linear, linear_full, frozen)
    OUT.mkdir(parents=True, exist_ok=True)
    dest = OUT / "controls.csv"
    scores.to_csv(dest)
    (OUT / "controls_metadata.json").write_text(json.dumps({
        "n": len(scores), "groups": multi.group.nunique(), "overlap_ids": 0, "overlap_groups": 0,
        "train": {"n": len(selection), "events": int(dev.iloc[selection].y.sum())},
        "features": frozen["features"], "features_full": frozen["features_full"],
        "scores": frozen["scores"], "fresh_replay_max_abs_error": errors,
        "fresh_replay_tolerance": TOLERANCE,
        "versions": {"python": platform.python_version(), "lightgbm": lgb.__version__,
                     "sklearn": sklearn.__version__, "pandas": pd.__version__, "numpy": np.__version__},
        "sha256": {**verified, **{path.as_posix(): digest(path) for path in
                                  (X, dest, FRESH / "registration.json", FRESH / "freeze.json",
                                   FRESH / "extra_blind_files.json", Path(__file__))}},
    }, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"n": len(scores), "fresh_replay_max_abs_error": errors}))


if __name__ == "__main__":
    main()
