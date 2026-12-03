"""Post-hoc matched TabICL baseline on the published Taiwan Decision cohort."""

import argparse
import importlib.metadata
import json
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from research.cold_start.external_german import CHECKPOINT, bootstrap_auc, digest
from research.cold_start.learning import CAL, DESIGN, OUTCOMES, PREDICTIONS, cohort, label_table, save_csv
from research.taiwan.ml_train import views
from research.taiwan_fresh.controls import CONTEXT_CATEGORIES, full_view


OUT = Path("public/cold-start/tabicl-taiwan")
SPLITS = DESIGN.with_name("splits.csv.gz")
REFERENCE = DESIGN.with_name("fit_manifest.json")
PROTOCOL = OUT / "PROTOCOL.md"
RUNS = [(n, seed) for n in (25, 100, 500) for seed in range(20261203, 20261206)] + [(1000, 0)]


def inputs():
    return [CAL, DESIGN, SPLITS, REFERENCE, PREDICTIONS, PROTOCOL,
            Path(__file__), Path("research/cold_start/learning.py"),
            Path("research/cold_start/external_german.py"),
            Path("research/taiwan/ml_train.py"), Path("research/taiwan/features.py"),
            Path("research/taiwan_fresh/controls.py")]


def hashes(paths):
    root = Path.cwd().resolve()
    result = {}
    for path in paths:
        resolved = path.resolve()
        key = resolved.relative_to(root).as_posix() if resolved.is_relative_to(root) else path.name
        result[key] = digest(path)
    return result


def predict(checkpoint, output):
    from tabicl import TabICLClassifier

    if digest(checkpoint) != CHECKPOINT:
        raise ValueError("Unexpected TabICL weights")
    source_hashes = hashes(inputs())
    table = cohort()
    calibration = table.index[table.split.eq("calibration")]
    test = table.index[table.split.eq("test")]
    labels = label_table(CAL, calibration)
    x = full_view(views(table)[0], table)
    reference = json.loads(REFERENCE.read_text(encoding="utf-8"))
    if x.columns.tolist() != reference["feature_columns"] or x.shape[1] != 84:
        raise ValueError("The input fields do not match the LR design")
    for name in CONTEXT_CATEGORIES:
        x[name] = x[name].astype("string").fillna("(missing)")
    histories = pd.read_csv(SPLITS, dtype={"id": str})
    all_scores, diagnostics = [], []
    for n, seed in RUNS:
        ids = calibration if seed == 0 else histories.loc[histories.seed.eq(seed)].sort_values("order").id.iloc[:n]
        if len(ids) != n or len(set(ids)) != n or not set(ids) <= set(calibration):
            raise ValueError(f"Invalid context for {n=} {seed=}")
        tick = time.perf_counter()
        estimator = TabICLClassifier(model_path=checkpoint, allow_auto_download=False,
                                     device="cpu", n_jobs=4, n_estimators=2, random_state=739)
        y = labels.loc[ids]
        if y.nunique() != 2:
            raise ValueError(f"One-class contexts are ineligible for a matched run: {n=} {seed=}")
        score = estimator.fit(x.loc[ids], y).predict_proba(x.loc[test])[:, 1]
        if not np.isfinite(score).all():
            raise ValueError("An inference produced non-finite scores")
        all_scores.append(pd.DataFrame({"id": test, "n": n, "seed": seed, "p_tabicl": score}))
        diagnostics.append({"n": n, "seed": seed, "events": int(y.sum()),
                            "fit_predict_seconds": time.perf_counter() - tick})
        print(f"n={n}, seed={seed}, seconds={diagnostics[-1]['fit_predict_seconds']:.1f}", flush=True)
    if source_hashes != hashes(inputs()):
        raise ValueError("Source files changed during inference")
    save_csv(pd.concat(all_scores, ignore_index=True), output / "predictions.csv.gz")
    save_csv(pd.DataFrame(diagnostics), output / "runs.csv")
    metadata = {
        "versions": {"python": platform.python_version(), **{
            key: importlib.metadata.version(key) for key in ("tabicl", "torch", "numpy", "pandas", "scikit-learn")
        }},
        "checkpoint_sha256": digest(checkpoint),
        "source_hashes": source_hashes,
        "score_hashes": {name: digest(output / name) for name in ("predictions.csv.gz", "runs.csv")},
    }
    with (output / "predict_manifest.json").open("x", encoding="utf-8") as saved:
        json.dump(metadata, saved, indent=2)


def evaluate(output):
    manifest = json.loads((output / "predict_manifest.json").read_text(encoding="utf-8"))
    if (manifest["source_hashes"] != hashes(inputs())
            or manifest["score_hashes"] != {name: digest(output / name)
                                           for name in ("predictions.csv.gz", "runs.csv")}):
        raise ValueError("Files changed since inference")
    ours = pd.read_csv(output / "predictions.csv.gz", dtype={"id": str})
    published = pd.read_csv(PREDICTIONS, dtype={"id": str})
    reference = published[published.model.isin(["logistic", "foundation"])]
    keys = ["id", "n", "seed"]
    wide = reference.pivot(index=keys, columns="model", values="p").reset_index()
    matched = ours.merge(wide, on=keys, validate="one_to_one", how="left")
    events = pd.read_csv(OUTCOMES, dtype={"id": str}).set_index("id").sort_index()
    if len(events) != 1000 or not events.index.is_unique or not events.group.is_unique:
        raise ValueError("Expected unique paired test rows and groups")
    y = events.y.to_numpy()
    weights = np.zeros((2000, len(y)), dtype=int)
    rng = np.random.default_rng(31979)
    for label in (0, 1):
        positions = np.flatnonzero(y == label)
        weights[:, positions] = rng.multinomial(len(positions), np.full(len(positions), 1 / len(positions)), size=2000)
    seed_draws = rng.integers(0, 3, size=(2000, 3))
    metrics, boot = [], {}
    models = ("p_tabicl", "logistic", "foundation")
    grouped = matched.groupby(["n", "seed"])
    if set(grouped.groups) != set(RUNS):
        raise ValueError("Unexpected output run grid")
    for (n, seed), frame in grouped:
        frame = frame.set_index("id").sort_index()
        if not frame.index.equals(events.index) or not np.isfinite(frame[list(models)]).all().all():
            raise ValueError("Incomplete paired predictions")
        for model in models:
            score = frame[model].to_numpy()
            boot[n, seed, model] = bootstrap_auc(y, score, weights)
            metrics.append({"n": n, "seed": seed, "model": model, "auc": roc_auc_score(y, score),
                            "ap": average_precision_score(y, score)})
    per_seed = pd.DataFrame(metrics)
    save_csv(per_seed, output / "metrics_by_seed.csv")
    rows = []
    for n, frame in per_seed.groupby("n"):
        means = frame.groupby("model")[["auc", "ap"]].mean()
        seeds = sorted(set(frame.seed))
        draws = {}
        for model in models:
            replicas = np.array([boot[n, seed, model] for seed in seeds])
            draws[model] = replicas[0] if len(seeds) == 1 else replicas.T[
                np.arange(len(weights))[:, None], seed_draws
            ].mean(axis=1)
        for control in ("logistic", "foundation"):
            delta = draws["p_tabicl"] - draws[control]
            rows.append({"n": n, "seeds": len(seeds), "control": control, "test_n": len(y),
                         "test_events": int(y.sum()), "coverage": 1,
                         "auc_tabicl": means.loc["p_tabicl", "auc"], "auc_control": means.loc[control, "auc"],
                         "ap_tabicl": means.loc["p_tabicl", "ap"], "ap_control": means.loc[control, "ap"],
                         "delta_auc": means.loc["p_tabicl", "auc"] - means.loc[control, "auc"],
                         "lo": np.quantile(delta, .025), "hi": np.quantile(delta, .975)})
    save_csv(pd.DataFrame(rows), output / "paired.csv")
    (output / "evaluation_manifest.json").write_text(json.dumps({
        "outcomes_sha256": digest(OUTCOMES),
        **{name: digest(output / name) for name in ("paired.csv", "metrics_by_seed.csv")},
    }, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("predict", "evaluate"))
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    if args.phase == "predict":
        args.output.mkdir(parents=True, exist_ok=True)
        if (args.output / "predict_manifest.json").exists():
            raise FileExistsError("Choose a new output directory for a replay")
        predict(args.checkpoint, args.output)
    else:
        evaluate(args.output)


if __name__ == "__main__":
    main()
