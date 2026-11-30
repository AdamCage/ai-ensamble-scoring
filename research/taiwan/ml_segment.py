"""Score the fixed transfer from lower credit limits on higher-limit holdout IDs."""
import argparse
import hashlib
import json

import numpy as np
import pandas as pd

from research.evaluate import indexed_csv, llm_scores, require_ids
from research.taiwan import llm
from research.taiwan.ml_train import DEV, FIXED, HOLDOUT, OUT, SEED, boost_score, booster, views

LIMIT = 100000
SOURCE = "boosting_low_to_high_limit"
MIXED = "boosting_mixed_to_high_limit"
MATCHED = "boosting_mixed_matched_to_high_limit"
JSON = "llm/json/fallback"
HYBRID = "segment_rank_hybrid"


def matched_groups(dev, target_size):
    sizes = dev.groupby("group").size()
    order = sorted(sizes.index, key=lambda group: (
        hashlib.sha256(f"{SEED}/segment-matched/{group}".encode()).digest(), group,
    ))
    cumulative = np.r_[0, sizes.loc[order].cumsum().to_numpy()]
    # argmin keeps the smaller prefix on equally close alternatives.
    prefix_size = int(np.argmin(np.abs(cumulative - target_size)))
    return dev.group.isin(order[:prefix_size])


def segment_rank_hybrid(source, json_score):
    if not source.index.equals(json_score.index):
        raise ValueError("Segment hybrid scores must use the same ordered IDs")
    return 0.5 * (source.rank(method="average", pct=True) + json_score.rank(method="average", pct=True))


def build_segment_hybrid(segment_path, local_predictions_path, output_path):
    """Freeze the unlabeled within-segment hybrid and its two percentile ranks."""
    segment = indexed_csv(segment_path)
    if segment.empty or not np.isfinite(segment[SOURCE]).all():
        raise ValueError("Missing or non-finite source model scores")
    local = llm_scores(local_predictions_path, runner=llm.RUNNER, variants=llm.VARIANTS)
    common = local.loc[segment.index, JSON]
    require_ids(common.to_frame(), segment.index, "Local JSON forecasts on segment")
    if not np.isfinite(common).all():
        raise ValueError("Missing or non-finite local JSON fallback scores")
    output = pd.DataFrame({
        "source_percentile": segment[SOURCE].rank(method="average", pct=True),
        "zero_shot_json_percentile": common.rank(method="average", pct=True),
        HYBRID: segment_rank_hybrid(segment[SOURCE], common),
    })
    output.to_csv(output_path)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matched", action="store_true", help="Write the volume-matched sensitivity only")
    args = parser.parse_args()
    dev = pd.read_csv(DEV, dtype={"id": str})
    holdout = pd.read_csv(HOLDOUT, dtype={"id": str})
    assert "y" not in holdout and not set(dev.id) & set(holdout.id)
    train = dev.LIMIT_BAL.lt(LIMIT)
    test = holdout.LIMIT_BAL.ge(LIMIT)
    if args.matched:
        original_size = int(train.sum())
        train = matched_groups(dev, original_size)
        x, _ = views(dev.loc[train])
        hold_x, _ = views(holdout.loc[test])
        model = booster(FIXED, SEED).fit(x, dev.loc[train, "y"])
        pd.DataFrame({"id": holdout.loc[test, "id"], MATCHED: boost_score(model, hold_x)
                      }).sort_values("id").to_csv(OUT / "scores_segment_matched.csv", index=False)
        (OUT / "segment_matched_metadata.json").write_text(json.dumps({
            "target_train_rows": original_size, "actual_train_rows": int(train.sum()),
            "train_groups": int(dev.loc[train, "group"].nunique()), "train_events": int(dev.loc[train, "y"].sum()),
            "train_below_limit": int(dev.loc[train, "LIMIT_BAL"].lt(LIMIT).sum()),
            "train_at_or_above_limit": int(dev.loc[train, "LIMIT_BAL"].ge(LIMIT).sum()),
            "seed": SEED, "limit_ntd": LIMIT, "fixed_parameters": FIXED,
            "n_holdout": int(test.sum()),
        }, indent=2), encoding="utf-8")
        return
    direct = pd.read_csv(OUT / "scores_holdout.csv", dtype={"id": str}).set_index("id", verify_integrity=True)
    assert set(direct.index) == set(holdout.id)
    x, _ = views(dev.loc[train])
    hold_x, _ = views(holdout.loc[test])
    model = booster(FIXED, SEED).fit(x, dev.loc[train, "y"])
    ids = holdout.loc[test, "id"]
    pd.DataFrame({
        "id": ids, "boosting_low_to_high_limit": boost_score(model, hold_x),
        "boosting_mixed_to_high_limit": direct.loc[ids, "boosting_full_fixed"].to_numpy(),
    }).sort_values("id").to_csv(OUT / "scores_segment.csv", index=False)
    (OUT / "segment_metadata.json").write_text(json.dumps({
        "limit_ntd": LIMIT, "n_train": int(train.sum()), "events_train": int(dev.loc[train, "y"].sum()),
        "comparison_n_train": len(dev), "comparison_events_train": int(dev.y.sum()),
        "n_holdout": int(test.sum()), "fixed_parameters": FIXED, "seed": SEED,
    }, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
