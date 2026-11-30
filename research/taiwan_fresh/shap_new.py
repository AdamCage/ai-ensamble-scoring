"""Reproduce the 84-field model, save blind contributions and render after release."""
import argparse
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from research.evaluate import indexed_csv, require_ids
from research.taiwan.ml_train import booster, groups_prefix, views
from research.taiwan.shap_atlas import Atlas, plot_summaries, prepared
from research.taiwan_fresh.controls import (BASE, COHORT, CONTEXT_CATEGORIES, OUT, SOURCE,
                                           context_from_workbook, data_table, digest, full_view,
                                           validate_original)

SCORES = OUT / "controls.csv"
CONTROLS_META = OUT / "controls_metadata.json"
SNAPSHOT = OUT / "shap_full_blind.npz"
MODEL = OUT / "shap_full_booster.txt"
META = OUT / "shap_full_metadata.json"
ATLAS = Path("results/taiwan/atlas/fresh_shap")


def blind():
    meta = json.loads(CONTROLS_META.read_text(encoding="utf-8"))
    dev_path = BASE / "dev.csv"
    validate_original([SOURCE, dev_path, Path("research/taiwan/features.py"), Path("research/taiwan/ml_train.py")])
    for path in (SCORES, COHORT, Path("research/taiwan_fresh/controls.py")):
        registered = meta["sha256"].get(path.as_posix(), meta["sha256"].get(path.resolve().as_posix()))
        if digest(path) != registered:
            raise ValueError(f"{path} differs from fresh control run")
    dev = data_table(dev_path, targets=True)
    fresh = data_table(COHORT, context=True)
    scores = indexed_csv(SCORES)
    require_ids(scores, pd.Index(fresh.id, dtype="string"), "Fresh signed controls")
    train = full_view(views(dev)[0], context_from_workbook(dev.id))
    x = full_view(views(fresh)[0], fresh)
    names = meta["features_full"]
    if len(names) != 84 or train.columns.tolist() != names or x.columns.tolist() != names:
        raise ValueError("Expected the frozen 84-column ordering")
    selected = groups_prefix(dev.group, np.arange(len(dev)), 1, 50)
    settings = meta["full_recipe"]
    model = booster(settings["same_winner_params"], settings["seed"]).fit(
        train.iloc[selected], dev.y.iloc[selected], categorical_feature=list(CONTEXT_CATEGORIES),
    ).booster_
    old = scores.loc[fresh.id, "boosting_full"].to_numpy()
    margins = model.predict(x, raw_score=True, num_threads=2)
    shap = model.predict(x, pred_contrib=True, num_threads=2)
    rebuilt = shap.sum(axis=1)
    replay_error = float(np.max(np.abs(old - margins)))
    additive_error = float(np.max(np.abs(margins - rebuilt)))
    base_error = float(np.max(np.abs(shap[:, -1] - shap[0, -1])))
    if replay_error > 1e-10 or additive_error > 1e-8 or base_error > 1e-12:
        raise ValueError("LightGBM score reproduction or SHAP additivity failed")
    model.save_model(str(MODEL))
    np.savez_compressed(SNAPSHOT, ids=fresh.id.to_numpy(dtype=str),
                        feature_names=np.array(names, dtype=str), values=shap[:, :-1],
                        base=shap[:, -1], feature_values=x.to_numpy(dtype=float))
    record = {
        "n": len(fresh), "n_features": len(names), "n_train": len(selected),
        "snapshot_sha256": digest(SNAPSHOT), "controls_sha256": digest(SCORES),
        "cohort_x_sha256": digest(COHORT), "model_sha256": digest(MODEL),
        "scale": "positive-class LightGBM raw margin",
        "reference": "training-path-dependent LightGBM TreeSHAP",
        "base": float(shap[0, -1]), "base_max_abs_difference": base_error,
        "max_abs_raw_score_replay_error": replay_error, "max_abs_shap_additivity_error": additive_error,
        "lightgbm": lgb.__version__,
    }
    META.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(record))


def render(saved, scores, labels, output):
    atlas = Atlas(output)
    ids, y, base, margins, effects, feature_values, names, order, error = prepared(
        saved, scores.rename(columns={"boosting_full": "boosting_tuned"}), labels, atlas,
    )
    summary = plot_summaries(atlas, ids, y, base, margins, effects, feature_values, names, order)
    beeswarm = pd.read_csv(output / "data/beeswarm_points.csv", dtype={"id": str})
    for label in (0, 1):
        split = atlas.save_data(f"beeswarm_y{label}", beeswarm.loc[beeswarm.y.eq(label)])
        for graphic in atlas.catalog:
            if graphic["title"] == f"Beeswarm · y={label}":
                graphic["data"] = split
    groups = []
    for label in (0, 1):
        result = effects[y == label]
        groups.append(pd.DataFrame({"feature": names, "y": label, "n": len(result),
                                    "mean_signed": result.mean(axis=0),
                                    "mean_absolute": np.abs(result).mean(axis=0)}))
    atlas.save_data("class_contributions", pd.concat(groups, ignore_index=True))
    pd.DataFrame(atlas.catalog).to_csv(output / "catalog.csv", index=False)
    (output / "metadata.json").write_text(json.dumps({
        "n": len(ids), "events": int(y.sum()), "base": base,
        "feature_order": [names[i] for i in order], "scale": "positive-class LightGBM raw margin",
        "class_plots": "Pooled top 20; additive decision plot combines remaining 64 features.",
        "reference": "training-path-dependent LightGBM TreeSHAP",
        "max_abs_shap_additivity_error": error, **summary,
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def released():
    from research.taiwan_fresh.custody import Y, verify

    verify()
    meta = json.loads(META.read_text(encoding="utf-8"))
    if (digest(SNAPSHOT) != meta["snapshot_sha256"] or digest(SCORES) != meta["controls_sha256"]
            or digest(COHORT) != meta["cohort_x_sha256"] or digest(MODEL) != meta["model_sha256"]):
        raise ValueError("The blind SHAP snapshot no longer agrees with its recorded hashes")
    with np.load(SNAPSHOT) as saved:
        render(saved, indexed_csv(SCORES), indexed_csv(Y), ATLAS)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("blind", "render"))
    args = parser.parse_args()
    {"blind": blind, "render": released}[args.phase]()


if __name__ == "__main__":
    main()
