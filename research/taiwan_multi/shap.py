"""Reproduce the fixed 84-field booster and render TreeSHAP after outcome release."""

import argparse
import io
import json

import lightgbm as lgb
import numpy as np
import pandas as pd

from research.evaluate import indexed_csv, require_ids
from research.taiwan.ml_train import views
from research.taiwan_fresh.controls import data_table, full_view
from research.taiwan_fresh.shap_new import render
from research.taiwan_multi.controls import FRESH, FULL_MODEL, OUT, TOLERANCE, X, digest, registered
from research.taiwan_multi.custody import Y, verify, write_once


CONTROLS = OUT / "controls.csv"
METADATA = OUT / "controls_metadata.json"
SNAPSHOT = OUT / "shap_full_blind.npz"
MANIFEST = OUT / "shap_full_metadata.json"
ATLAS = OUT.parent / "atlas/multi_shap"


def blind():
    registered(FRESH / "extra_blind_files.json", [FULL_MODEL])
    control_metadata = json.loads(METADATA.read_text(encoding="utf-8"))
    inputs = (X, CONTROLS, FULL_MODEL)
    if any(control_metadata["sha256"].get(path.as_posix()) != digest(path) for path in inputs):
        raise ValueError("Inputs differ from the blind control run")
    data = data_table(X, context=True)
    scores = indexed_csv(CONTROLS)
    require_ids(scores, pd.Index(data.id, dtype="string"), "Multi blind controls")
    features = full_view(views(data)[0], data)
    model = lgb.Booster(model_file=str(FULL_MODEL))
    names = control_metadata["features_full"]
    if len(names) != 84 or features.columns.tolist() != names or model.feature_name() != names:
        raise ValueError("Expected the frozen 84-field order")
    margins = model.predict(features, raw_score=True, num_threads=2)
    contributions = model.predict(features, pred_contrib=True, num_threads=2)
    base = contributions[:, -1]
    replay_error = float(np.max(np.abs(margins - scores.loc[data.id, "boosting_full"].to_numpy())))
    additive_error = float(np.max(np.abs(margins - contributions.sum(axis=1))))
    base_error = float(np.max(np.abs(base - base[0])))
    if (not np.isfinite(contributions).all() or replay_error > TOLERANCE
            or additive_error > 1e-8 or base_error > 1e-12):
        raise ValueError("Fixed booster replay or SHAP additivity failed")
    with io.BytesIO() as buffer:
        np.savez_compressed(buffer, ids=data.id.to_numpy(dtype=str), feature_names=np.array(names, dtype=str),
                            values=contributions[:, :-1], base=base, feature_values=features.to_numpy(dtype=float))
        write_once(SNAPSHOT, buffer.getvalue())
    record = {
        "n": len(data), "n_features": len(names), "lightgbm": lgb.__version__,
        "scale": "positive-class LightGBM raw margin",
        "reference": "training-path-dependent LightGBM TreeSHAP",
        "base": float(base[0]), "base_max_abs_difference": base_error,
        "max_abs_raw_score_replay_error": replay_error, "max_abs_shap_additivity_error": additive_error,
        "sha256": {path.as_posix(): digest(path) for path in (*inputs, METADATA, SNAPSHOT)},
    }
    write_once(MANIFEST, json.dumps(record, indent=2) + "\n")
    return record


def released():
    verify()
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    inputs = (X, CONTROLS, FULL_MODEL, METADATA, SNAPSHOT)
    if {path.as_posix(): digest(path) for path in inputs} != manifest["sha256"]:
        raise ValueError("Files differ from the blind SHAP snapshot")
    with np.load(SNAPSHOT) as saved:
        render(saved, indexed_csv(CONTROLS), indexed_csv(Y), ATLAS)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("blind", "render"))
    if parser.parse_args().phase == "blind":
        print(json.dumps(blind()))
    else:
        released()
