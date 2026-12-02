"""Apply the previous Taiwan development-only controls to the blind decision cohort."""

import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from research.taiwan.ml_train import groups_prefix, logistic, views
from research.taiwan_fresh.controls import (
    BASE, MODEL, OUT as FRESH, SOURCE, context_from_workbook, data_table,
    digest, full_logistic, full_view, validate_original,
)
from research.taiwan_multi.controls import predict, registered

ROOT = BASE / "decision"
OUT = Path("results/taiwan/decision")
X = ROOT / "x.csv"
SPLITS = {"calibration", "test"}


def design():
    frame = pd.read_csv(X, dtype={"id": str, "group": str})
    if set(frame.columns.str.upper()) & {"Y", "TARGET", "DEFAULT PAYMENT NEXT MONTH"}:
        raise ValueError("Outcome in blind cohort features")
    if frame.id.isna().any() or frame.id.duplicated().any() or frame.group.isna().any():
        raise ValueError("Expected unique IDs and known dependency groups")
    if set(frame.split) != SPLITS or frame.groupby("group").split.nunique().max() != 1:
        raise ValueError("Missing split or group overlap across splits")
    return frame


def main():
    table = design()
    dev_path = BASE / "dev.csv"
    full_model = FRESH / "shap_full_booster.txt"
    meta = FRESH / "controls_metadata.json"
    files = validate_original([dev_path, SOURCE, MODEL, Path("research/taiwan/ml_train.py"),
                               Path("research/taiwan/features.py")])
    files.update(registered(FRESH / "freeze.json", [meta]))
    files.update(registered(FRESH / "extra_blind_files.json", [full_model]))
    dev = data_table(dev_path, targets=True)
    if set(dev.id) & set(table.id) or set(dev.group) & set(table.group):
        raise ValueError("Decision cohort overlaps original ML development")
    raw, _ = views(dev)
    full = full_view(raw, context_from_workbook(dev.id))
    selected = groups_prefix(dev.group, np.arange(len(dev)), 1, 50)
    frozen = json.loads(meta.read_text(encoding="utf-8"))
    model = lgb.Booster(model_file=str(MODEL))
    model_full = lgb.Booster(model_file=str(full_model))
    with threadpool_limits(limits=1, user_api="blas"):
        linear = logistic(raw, "ohe", "yeo_johnson").fit(raw.iloc[selected], dev.y.iloc[selected])
        linear_full = full_logistic(full).fit(full.iloc[selected], dev.y.iloc[selected])
        scores = predict(table, model, model_full, linear, linear_full, frozen)
    OUT.mkdir(parents=True, exist_ok=True)
    result = OUT / "controls.csv"
    scores.to_csv(result)
    files.update({path.as_posix(): digest(path) for path in (X, result, Path(__file__))})
    (OUT / "controls_metadata.json").write_text(json.dumps({
        "train_n": len(selected), "train_events": int(dev.y.iloc[selected].sum()),
        "test_or_calibration_outcomes_used": False, "scores": frozen["scores"],
        "sha256": files,
    }, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
