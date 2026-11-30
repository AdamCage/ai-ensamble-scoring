"""Run the frozen fixed-model sensitivity for six prior-median ratios."""
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from research.evaluate import compare_auc, indexed_csv, require_ids
from research.taiwan.median_ratios import MEDIAN_RATIO_COLUMNS, median_ratios
from research.taiwan.ml_train import (DEV, EXTERNAL, FIXED, HOLDOUT, OUT, SEED, boost_score,
                                      booster, groups_prefix, views)

BASE = "boosting_full_fixed"
EXPANDED = "boosting_median_ratios_fixed"


def checked_baseline(replayed, saved, name):
    require_ids(replayed.to_frame(), saved.index, name)
    error = float(np.max(np.abs(replayed - saved)))
    if not np.allclose(replayed, saved, atol=1e-12, rtol=0):
        raise ValueError(f"{name}: baseline replay mismatch ({error})")
    return error


def blocks(table):
    x, _ = views(table)
    ratios = median_ratios(table)
    if not ratios.index.equals(table.index) or list(ratios.columns) != list(MEDIAN_RATIO_COLUMNS):
        raise ValueError("Median-ratio feature contract changed")
    if len(ratios.columns) != 6 or np.isinf(ratios.to_numpy(dtype=float)).any():
        raise ValueError("Expected six finite-or-missing median ratios")
    return (x, x.join(ratios))


def main():
    dev = indexed_csv(DEV)
    closed = indexed_csv(HOLDOUT)
    external = indexed_csv(EXTERNAL)
    assert "y" not in closed and "y" not in external
    blind = pd.concat([closed, external], verify_integrity=True)
    assert not set(dev.index) & set(blind.index) and not set(dev.group) & set(blind.group)
    x = blocks(dev)
    hold_x = blocks(blind)
    folds = []
    for fold in sorted(dev.fold.unique()):
        train = np.flatnonzero(dev.fold.ne(fold))
        test = np.flatnonzero(dev.fold.eq(fold))
        train = groups_prefix(dev.group, train, 1, fold)
        folds.append((fold, train, test))
    assert len(folds) == 5
    output = dev[["group", "y", "fold"]].copy()

    def compare(item):
        fold, train, test = item
        pred = [boost_score(booster(FIXED, SEED).fit(inputs.iloc[train], dev.y.iloc[train]),
                            inputs.iloc[test]) for inputs in x]
        return fold, test, pred

    fold_auc = []
    with ThreadPoolExecutor(max_workers=5) as pool:
        for fold, test, pred in pool.map(compare, folds):
            output.loc[dev.index[test], [BASE, EXPANDED]] = np.column_stack(pred)
            fold_auc.append({"fold": int(fold), "n": len(test),
                             **{col: roc_auc_score(dev.y.iloc[test], scores)
                                for col, scores in zip((BASE, EXPANDED), pred, strict=True)}})

    saved_oof = indexed_csv(OUT / "scores_oof.csv")
    errors = {"oof": checked_baseline(output[BASE], saved_oof[BASE], "OOF")}
    subset = groups_prefix(dev.group, np.arange(len(dev)), 1, 50)
    scores = pd.DataFrame(index=blind.index)
    for name, train_x, score_x in zip((BASE, EXPANDED), x, hold_x, strict=True):
        model = booster(FIXED, SEED).fit(train_x.iloc[subset], dev.y.iloc[subset])
        scores[name] = boost_score(model, score_x)
    for cohort, table in (("holdout", closed), ("external", external)):
        reference = indexed_csv(OUT / f"scores_{cohort}.csv")
        errors[cohort] = checked_baseline(scores.loc[table.index, BASE], reference[BASE], cohort)

    output.to_csv(OUT / "scores_median_ratios_oof.csv")
    for cohort, table in (("holdout", closed), ("external", external)):
        scores.loc[table.index, [EXPANDED]].to_csv(OUT / f"scores_median_ratios_{cohort}.csv")
    pd.DataFrame(compare_auc(output, EXPANDED, [BASE], "dev_oof_median_ratios")).to_csv(
        OUT / "paired_median_ratios_oof.csv", index=False)
    metadata = {
        "priority": "user_requested_sensitivity", "seed": SEED, "parameters": FIXED,
        "added_features": list(MEDIAN_RATIO_COLUMNS), "baseline_max_abs_replay_error": errors,
        "fold_auc": fold_auc, "sha256": {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in
         (DEV, HOLDOUT, EXTERNAL, Path(__file__), Path("research/taiwan/median_ratios.py"),
          Path("research/taiwan/features.py"), Path("research/taiwan/ml_train.py"))},
    }
    (OUT / "median_ratios_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
