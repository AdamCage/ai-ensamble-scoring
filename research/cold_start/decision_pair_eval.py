"""Evaluate the frozen matched T-Decision/Qwen scores on the open outcomes."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score


OUT = Path("public/cold-start/decision-pair")
OUTCOMES = Path("public/cold-start/learning/outcomes.csv")
MODELS = ("tdecision", "qwen")
BOOTSTRAPS = 2000
EPSILON = 1e-6
SEED = 4502


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    frozen = json.loads((OUT / "prediction_freeze.json").read_bytes())
    manifest = json.loads((OUT / "run_manifest.json").read_bytes())
    if manifest["evaluation_code_sha256"] != digest(Path(__file__)):
        raise ValueError("evaluation code differs from the frozen version")
    frames = {}
    for model in MODELS:
        path = OUT / f"predictions_{model}.csv"
        if digest(path) != frozen[model]:
            raise ValueError(f"{model} predictions changed after freeze")
        scores = pd.read_csv(path)
        if (scores.id.duplicated().any() or set(scores.model) != {model}
                or len(scores) != manifest["cards_count"]):
            raise ValueError(f"{model} missing fixed IDs or scored duplicates")
        selected = sorted(scores.id, key=lambda key: hashlib.sha256(("H2-Taiwan-2026-v1:" + key).encode()).digest())
        if hashlib.sha256("".join(key + "\n" for key in selected).encode()).hexdigest() != manifest["selection_id_sha256"]:
            raise ValueError(f"{model} selection differs from the frozen ID roster")
        if not np.array_equal(scores.status.eq("ok"), scores.p.between(0, 1) & scores.label_mass.between(0, 1)):
            raise ValueError(f"{model} has an invalid status/score combination")
        frames[model] = scores
    outcome = pd.read_csv(OUTCOMES)
    if not outcome.id.is_unique or not outcome.y.isin([0, 1]).all():
        raise ValueError("outcomes must have unique IDs and binary labels")
    paired = frames["tdecision"].merge(frames["qwen"], on=["id", "group"], suffixes=("_tdecision", "_qwen"),
                                      how="inner", validate="one_to_one")
    paired = paired.merge(outcome, on=["id", "group"], how="inner", validate="one_to_one")
    if len(paired) != manifest["cards_count"]:
        raise ValueError("every frozen model ID and group must match the outcome cohort")
    valid = paired.status_tdecision.eq("ok") & paired.status_qwen.eq("ok")
    subset = paired.loc[valid].sort_values("id").reset_index(drop=True)
    details = {"paired_rows": len(subset), "planned_rows": len(paired),
               "paired_coverage": float(valid.mean()), "positives": int(subset.y.sum()),
               "outcomes_sha256": digest(OUTCOMES), "predictions_sha256": frozen, "models": {}}
    for model, frame in frames.items():
        p = subset[f"p_{model}"]
        y = subset.y
        details["models"][model] = {
            "coverage": float(frame.status.eq("ok").mean()),
            "statuses": frame.status.value_counts().to_dict(),
            "roc_auc": roc_auc_score(y, p),
            "ap": average_precision_score(y, p),
            "log_loss": log_loss(y, np.clip(p, EPSILON, 1 - EPSILON)),
            "label_mass": {str(q): float(subset[f"label_mass_{model}"].quantile(q))
                           for q in (.1, .5, .9)},
        }
    rng = np.random.default_rng(SEED)
    groups = [rows.index.to_numpy() for _, rows in subset.groupby("group", sort=True)]
    y = subset.y.to_numpy()
    t, q = (subset[f"p_{model}"].to_numpy() for model in MODELS)
    values = []
    for sample in rng.integers(len(groups), size=(BOOTSTRAPS, len(groups))):
        ix = np.concatenate([groups[i] for i in sample])
        target = y[ix]
        if target.min() != target.max():
            values.append(roc_auc_score(target, t[ix]) - roc_auc_score(target, q[ix]))
    details["roc_auc_delta_tdecision_minus_qwen"] = {
        "point": roc_auc_score(y, t) - roc_auc_score(y, q),
        "interval_95": np.quantile(values, [.025, .975]).tolist(),
        "bootstrap_seed": SEED, "bootstrap_replicates": len(values), "bootstrap_requested": BOOTSTRAPS,
        "resampling_unit": "group", "groups": len(groups),
    }
    (OUT / "metrics.json").write_text(json.dumps(details, indent=2, sort_keys=True) + "\n",
                                      encoding="utf-8")
    print(json.dumps(details, sort_keys=True))


if __name__ == "__main__":
    main()
