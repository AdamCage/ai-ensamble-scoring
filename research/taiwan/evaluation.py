"""Replay the released Taiwan cohorts and their predeclared matched ML contrasts."""
import argparse
import hashlib
import json
import platform
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import sklearn

from research.evaluate import (EXPERT, N_BOOTSTRAP, SEED, compare_auc, evaluate,
                               indexed_csv, llm_scores, metrics, require_ids)
from research.llm import EXTERNAL_VARIANTS
from research.taiwan import llm
from research.taiwan.features import FEATURE_GROUPS
from research.taiwan.ml_median_ratios import EXPANDED
from research.taiwan.ml_segment import HYBRID, JSON, MATCHED, MIXED, SOURCE, segment_rank_hybrid

DATA = Path("data/taiwan")
RESULTS = Path("results/taiwan")
BOOSTING = "boosting_tuned"
FIXED = "boosting_full_fixed"
CASH_LIMIT = 100000
TRANSFER = (SOURCE, MIXED)
COHORTS = {
    "holdout": (1000, llm.RUNNER, llm.VARIANTS, "llm/holdout_predictions.jsonl"),
    "external": (500, "routerai", EXTERNAL_VARIANTS, "routerai/external_predictions.jsonl"),
}


def read_cohort(cohort):
    from .seal import verify
    verify(require_release=True)
    size, runner, variants, llm_file = COHORTS[cohort]
    split = indexed_csv(DATA / "splits.csv")
    if split.group.isna().any() or split.groupby("group").split.nunique().max() != 1:
        raise ValueError("Missing or overlapping groups in the split manifest")
    cohort_ids = split.loc[split.split.eq(cohort), ["group"]]
    if len(cohort_ids) != size:
        raise ValueError(f"{cohort}: expected {size} records")
    ml_path = RESULTS / "ml" / f"scores_{cohort}.csv"
    labels_path = DATA / "sealed" / f"{cohort}_y.csv"
    llm_path = RESULTS / llm_file
    ml = indexed_csv(ml_path)
    ratio_path = RESULTS / "ml" / f"scores_median_ratios_{cohort}.csv"
    ratio = indexed_csv(ratio_path)
    ensemble = llm_scores(llm_path, runner=runner, variants=variants)
    for name, table in (("ML scores", ml), ("Median-ratio scores", ratio), ("LLM scores", ensemble)):
        require_ids(table, cohort_ids.index, name)
    if set(ratio.columns) != {EXPANDED} or not np.isfinite(ratio[EXPANDED]).all():
        raise ValueError("Invalid median-ratio sensitivity scores")
    ml = ml.join(ratio)
    required = {EXPERT, BOOSTING, FIXED, "boosting_raw_fixed", "boosting_compact_fixed",
                *[f"boosting_without_{group}" for group in FEATURE_GROUPS]}
    if not required.issubset(ml.columns) or not np.isfinite(ml.to_numpy(dtype=float)).all():
        raise ValueError("Missing or nonfinite ML scores")
    if not np.allclose(ensemble.llm_expert, ml[EXPERT], atol=1e-12, rtol=0):
        raise ValueError("Cross-runner expert fallback differs")
    labels = indexed_csv(labels_path)
    require_ids(labels, cohort_ids.index, "Released outcomes")
    if set(labels.y.unique()) != {0, 1}:
        raise ValueError("Expected both binary classes in the released outcomes")
    frame = cohort_ids.join(ml).join(ensemble).join(labels[["y"]])
    return frame, list(ml.columns), (ml_path, ratio_path, llm_path, labels_path)


def checked_pairs(cohort):
    """Reconstruct released pairs independently of the derived evaluation CSV."""
    frame, _, _ = read_cohort(cohort)
    persisted = indexed_csv(RESULTS / "evaluation" / cohort / "paired_scores.csv")
    pd.testing.assert_frame_equal(frame, persisted, check_dtype=False, check_exact=False, rtol=1e-12, atol=1e-12)
    return frame


def segment_scores(frame):
    features = indexed_csv(DATA / "holdout_x.csv")
    require_ids(features, frame.index, "Confirmatory input")
    expected = features.index[features.LIMIT_BAL.ge(CASH_LIMIT)]
    scores = indexed_csv(RESULTS / "ml" / "scores_segment.csv")
    require_ids(scores, expected, "High-limit segment")
    if set(scores.columns) != set(TRANSFER) or not np.isfinite(scores.to_numpy(dtype=float)).all():
        raise ValueError("Invalid segment score columns or values")
    if not np.allclose(scores[TRANSFER[1]], frame.loc[expected, FIXED], atol=1e-12, rtol=0):
        raise ValueError("Full-development fixed scores differ on the high-limit segment")
    matched = indexed_csv(RESULTS / "ml" / "scores_segment_matched.csv")
    hybrid = indexed_csv(RESULTS / "ml" / "scores_segment_hybrid.csv")
    for table, columns in (
        (matched, {MATCHED}), (hybrid, {HYBRID, "source_percentile", "zero_shot_json_percentile"}),
    ):
        require_ids(table, expected, "High-limit supplementary score")
        if set(table.columns) != columns or not np.isfinite(table.to_numpy(dtype=float)).all():
            raise ValueError("Invalid high-limit supplementary score columns or values")
    json_scores = frame.loc[scores.index, JSON]
    supplemental = {
        HYBRID: segment_rank_hybrid(scores[SOURCE], json_scores),
        "source_percentile": scores[SOURCE].rank(method="average", pct=True),
        "zero_shot_json_percentile": json_scores.rank(method="average", pct=True),
    }
    for name, result in supplemental.items():
        if not np.allclose(hybrid[name], result, atol=1e-12, rtol=0):
            raise ValueError(f"Sealed segment rank differs from recomputed {name}")
    return scores.join(matched).join(hybrid).join(frame[["group", "y", EXPERT, JSON]])


def add_ml_comparisons(cohort, frame, out, training, segment=None):
    logistic = training["logit_best_overall"]["model"]
    if logistic not in frame or not logistic.startswith("logit_"):
        raise ValueError("Missing locked logistic control")
    fixed_controls = ["boosting_raw_fixed", "boosting_compact_fixed",
                      *[f"boosting_without_{group}" for group in FEATURE_GROUPS]]
    pairs = [
        *compare_auc(frame, FIXED, fixed_controls, f"{cohort}_feature_ablation"),
        *compare_auc(frame, EXPANDED, [FIXED], f"{cohort}_user_requested_median_ratios"),
        *compare_auc(frame, BOOSTING, [logistic, FIXED, "boosting_raw_at_tuned"], f"{cohort}_supervised"),
    ]
    if segment is not None:
        pairs.extend(compare_auc(segment, TRANSFER[0], TRANSFER[1:], "holdout_limit_at_least_100000"))
        supplement = "holdout_limit_at_least_100000_supplementary"
        pairs.extend(compare_auc(segment, SOURCE, [MATCHED, JSON, EXPERT], supplement))
        pairs.extend(compare_auc(segment, HYBRID, [SOURCE, JSON, MIXED, MATCHED], supplement))
        segment.to_csv(out / "segment_scores.csv")
        if segment.y.nunique() == 2:
            rows = []
            for name in (*TRANSFER, MATCHED, HYBRID, EXPERT, JSON):
                estimates, _, _ = metrics(segment.y.to_numpy(), segment[name].to_numpy(),
                                          segment.index.to_numpy(dtype=str))
                rows.append({"model": name, **estimates})
            pd.DataFrame(rows).to_csv(out / "segment_metrics.csv", index=False)
    pd.DataFrame(pairs).to_csv(out / "paired_ml.csv", index=False)


def replay(cohort, freeze):
    _size, runner, variants, _file = COHORTS[cohort]
    frame, ml_cols, files = read_cohort(cohort)
    training_path = RESULTS / "ml" / "metadata.json"
    training = json.loads(training_path.read_text(encoding="utf-8"))
    out = RESULTS / "evaluation" / cohort
    segment = segment_scores(frame) if cohort == "holdout" else None
    evaluate(frame, ml_cols, out, variants=variants, ml_control=BOOSTING,
             ml_control_label="Tuned LightGBM", confirmatory=cohort == "holdout")
    add_ml_comparisons(cohort, frame, out, training, segment)
    paths = [*files, training_path, DATA / "splits.csv", RESULTS / "ml" / "median_ratios_metadata.json"]
    if segment is not None:
        paths.extend(RESULTS / "ml" / f"scores_segment{suffix}.csv"
                     for suffix in ("", "_matched", "_hybrid"))
    metadata = {
        "cohort": cohort, "runner": runner, "variants": list(variants), "seed": SEED,
        "bootstrap_draws": N_BOOTSTRAP, "interval": "95% percentile, group resampling",
        "confirmatory": "whole JSON ensemble minus expert rule, boundary +0.02"
        if cohort == "holdout" else None,
        "secondary": "whole JSON ensemble minus tuned LightGBM, sign boundary 0",
        "locked_logistic_control": training["logit_best_overall"]["model"],
        "freeze": freeze,
        "versions": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
                     "scipy": scipy.__version__, "sklearn": sklearn.__version__, **training["versions"]},
        "sha256": {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths},
    }
    (out / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", choices=COHORTS, help="Defaults to all released cohorts")
    parser.add_argument("--shap", action="store_true", help="Render classwise SHAP for confirmatory holdout")
    args = parser.parse_args()
    from .seal import verify

    freeze = verify(require_release=True)
    cohorts = [args.cohort] if args.cohort else [
        name for name in COHORTS if (DATA / "sealed" / f"{name}_y.csv").exists()
    ]
    if not cohorts:
        parser.error("No authorized outcome files are available")
    if args.shap and "holdout" not in cohorts:
        parser.error("--shap needs the released confirmatory holdout")
    for cohort in cohorts:
        replay(cohort, freeze)
    if args.shap:
        subprocess.run([sys.executable, "-m", "research.taiwan.ml_shap",
                        str(DATA / "sealed" / "holdout_y.csv")], check=True)


if __name__ == "__main__":
    main()
