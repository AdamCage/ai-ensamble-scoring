"""Post-hoc feature-timing audit on the already-released SBA FY2010–19 cohort."""

import argparse
import hashlib
import time
from importlib.metadata import version
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from research.cold_start.external_german import CHECKPOINT, bootstrap_auc
from research.cold_start.oot import CAT, DATA, NUM, OUT, digest, read_json, write_json


AUDIT = OUT / "audit"
SOURCE_SEED = 8113
SETS = {
    "full": NUM + CAT,
    "no_term": [field for field in NUM + CAT if field != "TermInMonths"],
    "no_term_revolver": [
        field for field in NUM + CAT if field not in {"TermInMonths", "RevolverStatus"}
    ],
    "initial_four": ["log_amount", "guarantee_share", "InitialInterestRate", "ProcessingMethod"],
}


def describe(frame):
    frame = frame.copy()
    term = frame.TermInMonths
    valid = term.notna() & term.gt(0) & term.mod(1).eq(0)
    frame["term_bucket"] = np.select(
        [term.isna(), ~valid, term.mod(12).eq(0)],
        ["missing", "nonpositive_or_noninteger", "multiple_of_12"], default="off_cycle",
    )
    frame["remainder_12"] = term.where(valid).mod(12).astype("Int64")
    counts = frame.groupby(["split", "term_bucket"]).y.agg(n="size", events="sum", event_rate="mean")
    counts.to_csv(AUDIT / "term_buckets.csv")
    frame.groupby(["split", "remainder_12"], dropna=False).y.agg(
        n="size", events="sum", event_rate="mean"
    ).to_csv(AUDIT / "term_remainders.csv")
    frame.groupby(["split", "y"], dropna=False).TermInMonths.value_counts(dropna=False).rename(
        "n"
    ).to_csv(AUDIT / "term_values.csv")
    frame.groupby(["split", "term_bucket", "ProcessingMethod", "RevolverStatus"]).y.agg(
        n="size", events="sum", event_rate="mean"
    ).to_csv(AUDIT / "term_product.csv")
    profiles = []
    for (split, outcome), subset in frame.groupby(["split", "y"]):
        for field in NUM + CAT:
            x = subset[field]
            row = {"split": split, "y": outcome, "n": len(x), "feature": field,
                   "missing": int(x.isna().sum() + x.eq("(missing)").sum()), "unique": x.nunique()}
            if field in NUM:
                row.update({name: x.quantile(q) for name, q in (
                    ("min", 0), ("p01", .01), ("median", .5), ("p99", .99), ("max", 1)
                )})
                row["nonpositive"] = int(x.le(0).sum())
            if field == "TermInMonths":
                row["above_300"] = int(x.gt(300).sum())
            profiles.append(row)
    pd.DataFrame(profiles).to_csv(AUDIT / "missing_and_tails.csv", index=False)
    return frame


def classical(fields, estimator):
    numerical = [field for field in fields if field in NUM]
    categorical = [field for field in fields if field in CAT]
    prep = ColumnTransformer([
        ("number", make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True),
                                 StandardScaler()), numerical),
        ("category", OneHotEncoder(handle_unknown="ignore"), categorical),
    ])
    return make_pipeline(prep, estimator)


def main(checkpoint):
    from tabicl import TabICLClassifier

    AUDIT.mkdir(parents=True, exist_ok=True)
    if digest(checkpoint) != CHECKPOINT:
        raise ValueError("Unexpected TabICL checkpoint")
    source_metadata = read_json(OUT / "cohort.json")
    names = ["sba_train.csv", "sba_test_x.csv", "sba_test_y.csv"]
    for name in names:
        if digest(DATA / name) != source_metadata[name]:
            raise ValueError("Unexpected frozen input " + name)
    history, test_features, labels = (pd.read_csv(DATA / name) for name in names)
    published = pd.read_csv(OUT / "outcomes.csv").set_index("id").y.sort_index()
    test = test_features.merge(labels, on="id", validate="one_to_one")
    released = read_json(OUT / "sector_transfer.json")
    if (not test.set_index("id").y.sort_index().equals(published)
            or (len(test), int(test.y.sum())) != (released["n"], released["events"])):
        raise ValueError("Unexpected released cohort")
    source = history[history.split.eq("source")].sort_values("id")
    sample = source.iloc[np.random.default_rng(SOURCE_SEED).permutation(len(source))[:1000]]
    assert sample.y.nunique() == 2
    assert not set(test.id) & set(history.id)
    sample[["id", "y"]].assign(position=np.arange(1, 1001)).to_csv(AUDIT / "source_context.csv", index=False)
    data = describe(pd.concat([history, sample.assign(split="source_context"), test]))
    off_cycle = data[data.split.eq("test")].term_bucket.eq("off_cycle").astype(float)
    forecasts = test[["id"]].copy()
    forecasts["term_off_cycle_rule"] = off_cycle.to_numpy()
    runs = []
    for view, fields in SETS.items():
        for name, estimator in (
            ("lr", classical(fields, LogisticRegression(C=1, max_iter=1000))),
            ("lgbm", classical(fields, lgb.LGBMClassifier(
                learning_rate=.05, n_estimators=100, max_depth=3, num_leaves=7,
                min_child_samples=10, reg_lambda=5, n_jobs=2, random_state=SOURCE_SEED,
                deterministic=True, force_col_wise=True, verbosity=-1))),
            ("tabicl", TabICLClassifier(model_path=checkpoint, allow_auto_download=False,
                                       n_estimators=2, device="cpu", n_jobs=4, random_state=739)),
        ):
            tick = time.perf_counter()
            scores = estimator.fit(sample[fields], sample.y).predict_proba(test[fields])[:, 1]
            if not np.isfinite(scores).all():
                raise ValueError(f"Nonfinite scores {view=} {name=}")
            forecasts[f"{name}_{view}"] = scores
            runs.append({"fields": view, "model": name, "seconds": time.perf_counter() - tick})
    forecasts.to_csv(AUDIT / "predictions.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})
    pd.DataFrame(runs).to_csv(AUDIT / "runs.csv", index=False)

    y = test.y.to_numpy()
    weights = np.zeros((2000, len(y)), dtype=np.int16)
    rng = np.random.default_rng(8115)
    for label in (0, 1):
        within = np.flatnonzero(y == label)
        weights[:, within] = rng.multinomial(len(within), np.full(len(within), 1 / len(within)), size=len(weights))
    metrics, boot = [], {}
    for key, series in forecasts.drop(columns="id").items():
        boot[key] = bootstrap_auc(y, series.to_numpy(), weights)
        low, high = np.quantile(boot[key], [.025, .975])
        metrics.append({"run": key, "test_n": len(y), "test_events": int(y.sum()), "auc": roc_auc_score(y, series),
                        "auc_lo": low, "auc_hi": high, "ap": average_precision_score(y, series)})
    summary = pd.DataFrame(metrics).set_index("run")
    summary.to_csv(AUDIT / "metrics.csv")
    paired = []
    for name in ("lr", "lgbm", "tabicl"):
        for left, right in (("no_term", "full"), ("no_term_revolver", "no_term"),
                            ("initial_four", "no_term_revolver"), ("initial_four", "full")):
            a, b = f"{name}_{left}", f"{name}_{right}"
            low, high = np.quantile(boot[a] - boot[b], [.025, .975])
            paired.append({"left": a, "right": b, "delta": summary.loc[a, "auc"] - summary.loc[b, "auc"],
                           "lo": low, "hi": high})
    pd.DataFrame(paired).to_csv(AUDIT / "paired_deltas.csv", index=False)
    model_pairs = []
    for view in SETS:
        for control in ("lr", "lgbm"):
            a, b = f"tabicl_{view}", f"{control}_{view}"
            low, high = np.quantile(boot[a] - boot[b], [.025, .975])
            model_pairs.append({"view": view, "control": control,
                                "delta": summary.loc[a, "auc"] - summary.loc[b, "auc"], "lo": low, "hi": high})
    pd.DataFrame(model_pairs).to_csv(AUDIT / "paired_models.csv", index=False)
    write_json(AUDIT / "manifest.json", {
        "scope": "post-hoc audit of released SBA FY2010–19 cohort",
        "features": SETS, "source_n": len(sample), "source_events": int(sample.y.sum()), "seed": SOURCE_SEED,
        "source_id_order_sha256": hashlib.sha256("\n".join(sample.id).encode()).hexdigest(),
        "inputs": {name: source_metadata[name] for name in names},
        "checkpoint_sha256": CHECKPOINT, "code_sha256": digest(Path(__file__)),
        "bootstrap_replicates": len(weights), "bootstrap_seed": 8115,
        "versions": {key: version(key) for key in ("lightgbm", "numpy", "pandas", "scikit-learn", "tabicl", "torch")},
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    main(parser.parse_args().checkpoint)
