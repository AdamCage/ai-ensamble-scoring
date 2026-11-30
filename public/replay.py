"""Verify an extracted UCI 350 release and recompute the 4x4 ROC-AUC results.

Run with Python and NumPy, pandas and SciPy installed: python public/replay.py
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit

ROOT = Path(__file__).resolve().parents[1]
OUT = Path("results/taiwan/multi")
DATA = Path("data/taiwan/multi")
FORMS = {"probability": (0, 1), "binary": (0, 1), "ordinal5": (1, 5), "ordinal10": (1, 10)}
CONTROLS = ["expert", "boosting", "logistic", "boosting_full", "logistic_full"]
PREFIX = range(1, 5)
SEED = 20261130
DRAWS = 2000


def verify_files(root):
    manifest = json.loads((root / "CONTENTS.json").read_text(encoding="utf-8"))
    for name, metadata in manifest.items():
        path = (root / name).resolve()
        if not path.is_relative_to(root) or path.stat().st_size != metadata["bytes"]:
            raise ValueError(f"Incorrect file in release: {name}")
        with path.open("rb") as file:
            if hashlib.file_digest(file, "sha256").hexdigest() != metadata["sha256"]:
                raise ValueError(f"Checksum mismatch: {name}")
    return len(manifest)


def load_table(path):
    return pd.read_csv(path, dtype={"id": str}).set_index("id", verify_integrity=True).sort_index()


def score_tables(root):
    x = load_table(root / DATA / "x.csv")
    outcomes = load_table(root / DATA / "y.csv")
    predictions = load_table(root / OUT / "predictions.csv")
    scores = load_table(root / OUT / "controls.csv")[CONTROLS]
    if (len(x) != 1000 or not x.group.is_unique or x.group.isna().any()
            or set(outcomes.y) != {0, 1}
            or not np.isfinite(scores.to_numpy(float)).all() or not scores.expert.between(0, 1).all()
            or any(not table.index.equals(x.index) for table in (outcomes, predictions, scores))):
        raise ValueError("Invalid released cohort, outcome classes or paired observation IDs")
    scores[CONTROLS[1:]] = expit(scores[CONTROLS[1:]])
    normalized = pd.DataFrame(index=x.index)
    ensemble = pd.DataFrame(index=x.index)
    for form, (low, high) in FORMS.items():
        columns = [f"{form}_r{i}" for i in PREFIX]
        for col in columns:
            values = predictions[col]
            if ((predictions[col + "_status"] == "scored") != values.notna()).any():
                raise ValueError(f"Inconsistent status: {col}")
            valid = values.dropna()
            if not valid.between(low, high).all() or (form != "probability" and valid.mod(1).ne(0).any()):
                raise ValueError(f"Invalid native score: {col}")
            normalized[col] = (values - low) / (high - low)
        for k in PREFIX:
            ensemble[f"{form}_k{k}"] = normalized[columns[:k]].mean(axis=1)
    for k in PREFIX:
        ensemble[f"mean{k}"] = ensemble[[f"{form}_k{k}" for form in FORMS]].mean(axis=1, skipna=False)
    complete = normalized.notna().all(axis=1)
    ensemble["strict_16"] = ensemble["mean4"].where(complete)
    scores = scores.join(ensemble.round(12).apply(lambda col: col.fillna(scores.expert)))
    frame = scores.join(outcomes[["y"]]).join(x[["group"]])
    return {"all": frame, "all16_valid": frame.loc[complete]}


def auc_plan(y, score):
    order = np.argsort(score, kind="stable")
    starts = np.r_[0, np.flatnonzero(score[order][1:] != score[order][:-1]) + 1]

    def evaluate(weights):
        counts = weights[..., order]
        pos = np.add.reduceat(counts * y[order], starts, axis=-1)
        neg = np.add.reduceat(counts * (1 - y[order]), starts, axis=-1)
        return (pos * (neg.cumsum(axis=-1) - 0.5 * neg)).sum(axis=-1) / (pos.sum(axis=-1) * neg.sum(axis=-1))

    return evaluate


def estimates(frame):
    y = frame.y.to_numpy()
    groups, unique = pd.factorize(frame.group, sort=True)
    rng = np.random.default_rng(SEED)
    draws = [rng.integers(len(unique), size=len(unique)) for _ in range(DRAWS)]
    weights = np.array([np.bincount(draw, minlength=len(unique)) for draw in draws])[:, groups]
    weights = weights[(weights[:, y == 0].sum(axis=1) > 0) & (weights[:, y == 1].sum(axis=1) > 0)]
    observed, bootstrap = {}, {}
    for model in frame.columns.drop(["y", "group"]):
        evaluate = auc_plan(y, frame[model].to_numpy())
        observed[model] = float(evaluate(np.ones(len(y), dtype=int)))
        bootstrap[model] = evaluate(weights)
    return observed, bootstrap, len(weights)


def replay(root):
    tables = score_tables(root)
    metrics = pd.read_csv(root / OUT / "metrics.csv").set_index(["scope", "model"], verify_integrity=True)
    pairs = pd.read_csv(root / OUT / "paired.csv").set_index(["scope", "candidate", "control"], verify_integrity=True)
    compared = {
        "mean4": ["mean1", "mean2", "mean3", *CONTROLS, "strict_16", *[f"{form}_k4" for form in FORMS]],
        "mean1": [f"{form}_k4" for form in FORMS],
        **{f"{form}_k{k}": sorted({f"{form}_k1", f"{form}_k{k-1}"}) for form in FORMS for k in (2, 3, 4)},
    }
    expected_pairs = {(scope, candidate, control) for scope in tables
                      for candidate, controls in compared.items() for control in controls}
    if set(pairs.index) != expected_pairs:
        raise ValueError("Published paired comparisons differ from the frozen design")
    expected_metrics = set()
    for scope, frame in tables.items():
        if frame.y.nunique() != 2:
            if pairs.loc[scope].ci_low.notna().any():
                raise ValueError(f"Published intervals require both classes: {scope}")
            continue
        observed, bootstrap, draws = estimates(frame)
        n, events = len(frame), int(frame.y.sum())
        for model, result in observed.items():
            expected_metrics.add((scope, model))
            np.testing.assert_allclose(metrics.loc[(scope, model), ["auc", "n", "events"]].to_numpy(float),
                                       [result, n, events], rtol=0, atol=1e-12)
        for (candidate, control), recorded in pairs.loc[scope].iterrows():
            auc_a, auc_b = observed[candidate], observed[control]
            delta = auc_a - auc_b
            low, high = np.quantile(bootstrap[candidate] - bootstrap[control], [0.025, 0.975])
            fields = ["auc_candidate", "auc_control", "delta_auc", "ci_low", "ci_high",
                      "n", "events", "groups", "valid_replicates"]
            np.testing.assert_allclose(recorded[fields].to_numpy(float),
                                       [auc_a, auc_b, delta, low, high, n, events, frame.group.nunique(), draws],
                                       rtol=0, atol=1e-12)
            if scope == "all" and candidate == "mean4" and control in ("mean1", "expert"):
                print(f"{candidate} vs {control}: {auc_a:.6f} vs {auc_b:.6f}, "
                      f"delta {delta:+.6f}, 95% CI [{low:+.6f}, {high:+.6f}]")
    if set(metrics.index) != expected_metrics:
        raise ValueError("Published ROC-AUC table has unexpected rows")
    print(f"Verified {len(metrics)} ROC-AUC rows and {len(pairs)} paired comparisons.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    root = parser.parse_args().root.resolve()
    print(f"Verified SHA-256 for {verify_files(root)} files.")
    replay(root)
