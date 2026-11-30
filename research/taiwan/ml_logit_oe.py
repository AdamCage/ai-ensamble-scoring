"""Refresh the predeclared ordinal-logit rows without changing saved boosting fits."""
import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from threadpoolctl import threadpool_limits

from research.evaluate import compare_auc
from research.taiwan.ml_train import DEV, EXTERNAL, HOLDOUT, OUT, TRANSFORMS, logistic, views


def main():
    dataset = [pd.read_csv(path, dtype={"id": str}).set_index("id", verify_integrity=True).sort_index()
               for path in (DEV, HOLDOUT, EXTERNAL)]
    dev, blind, external = dataset
    assert "y" not in blind and "y" not in external
    train, scores, ext = (pd.read_csv(OUT / path, dtype={"id": str}).set_index("id", verify_integrity=True)
                          for path in ("scores_oof.csv", "scores_holdout.csv", "scores_external.csv"))
    assert train.index.equals(dev.index) and scores.index.equals(blind.index) and ext.index.equals(external.index)
    x, _ = views(dev)
    hold_x, _ = views(blind)
    ext_x, _ = views(external)
    y = dev.y
    folds = [(fold, dev.fold.ne(fold), dev.fold.eq(fold)) for fold in sorted(dev.fold.unique())]
    metrics = pd.read_csv(OUT / "metrics_oof.csv").set_index("model")
    matrix = pd.read_csv(OUT / "logit_matrix.csv").set_index("model")
    fits = pd.read_csv(OUT / "fold_fits.csv")
    fits = fits.loc[~fits.model.str.startswith("logit_oe_")].to_dict("records")
    with threadpool_limits(limits=1, user_api="blas"), ThreadPoolExecutor(max_workers=5) as pool:
        for transform in (key for key in TRANSFORMS if key != "identity"):
            name = f"logit_oe_{transform}"

            def fit_fold(item):
                fold, inner, test = item
                start = time.perf_counter()
                model = logistic(x, "oe", transform).fit(x.loc[inner], y.loc[inner])
                prediction = model.decision_function(x.loc[test])
                fit = {"model": name, "fold": fold, "fraction": 1.0, "n_train": int(inner.sum()),
                       "events_train": int(y.loc[inner].sum()), "n_test": int(test.sum()),
                       "events_test": int(y.loc[test].sum()), "auc": roc_auc_score(y.loc[test], prediction),
                       "seconds": time.perf_counter() - start,
                       "solver_iterations": int(model.named_steps["logisticregression"].n_iter_.max())}
                return test, prediction, fit

            fold_auc = []
            for test, prediction, fit in pool.map(fit_fold, folds):
                train.loc[test, name] = prediction
                fits.append(fit)
                fold_auc.append(fit["auc"])
            final = logistic(x, "oe", transform).fit(x, y)
            scores[name] = final.decision_function(hold_x)
            ext[name] = final.decision_function(ext_x)
            matrix.loc[name, "mean_fold_auc"] = np.mean(fold_auc)
            metrics.loc[name, ["auc", "ap", "mean_fold_auc"]] = [
                roc_auc_score(y, train[name]), average_precision_score(y, train[name]), np.mean(fold_auc)]
    fit_table = pd.DataFrame(fits)
    matrix["fold_iterations_max"] = fit_table.groupby("model").solver_iterations.max().reindex(matrix.index)
    matrix["reached_iteration_limit"] = matrix.fold_iterations_max.ge(799)
    winner_name = str(matrix.mean_fold_auc.idxmax())
    winner = matrix.loc[winner_name].to_dict()
    winner["model"] = winner_name
    paired = pd.read_csv(OUT / "paired_oof.csv")
    paired = paired.loc[~paired.control.str.startswith("logit_")]
    updated = compare_auc(train, "boosting_tuned", [winner["model"]], "dev_oof")
    paired = pd.concat([paired, pd.DataFrame(updated)], ignore_index=True)
    metadata_path = OUT / "metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata.update(logit_best_overall=winner, logit_best_comparable=winner,
                    ordinal_refresh_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    replacements = {
        "scores_oof.csv": (train, True), "scores_holdout.csv": (scores, True),
        "scores_external.csv": (ext, True), "metrics_oof.csv": (metrics, True),
        "logit_matrix.csv": (matrix, True), "fold_fits.csv": (fit_table, False),
        "paired_oof.csv": (paired, False),
    }
    for path, (table, index) in replacements.items():
        table.to_csv(OUT / path, index=index)
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
