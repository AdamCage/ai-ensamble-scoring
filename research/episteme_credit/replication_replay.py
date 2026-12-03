"""Independent standard-library, same-data replay of the SBA point contrast."""
from bisect import bisect_left, bisect_right
import csv
import gzip
from math import fsum, isfinite

SEEDS = range(8113, 8118)


def auc(labels, scores):
    bad = [score for key, score in scores.items() if labels[key] == 1]
    good = sorted(score for key, score in scores.items() if labels[key] == 0)
    if not bad or not good:
        raise ValueError("AUC requires both outcomes")
    wins_twice = sum(bisect_left(good, score) + bisect_right(good, score) for score in bad)
    return wins_twice / (2 * len(bad) * len(good))


def replay(predictions, outcomes, released_exclusions):
    with outcomes.open(encoding="utf-8-sig", newline="") as stream:
        labels = {}
        for row in csv.DictReader(stream):
            if row["id"] in labels or row["y"] not in {"0", "1"}:
                raise ValueError("Invalid or duplicate outcome")
            labels[row["id"]] = int(row["y"])
    cols = [(model, seed, f"source_restricted_{model}_{seed}")
            for model in ("tabicl", "lightgbm") for seed in SEEDS]
    values = {column: {} for _, _, column in cols}
    seen = set()
    with gzip.open(predictions, "rt", encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            key = row["id"]
            if key in seen:
                raise ValueError("Duplicate prediction ID")
            seen.add(key)
            if key in labels:
                for _, _, column in cols:
                    p = float(row[column])
                    if not isfinite(p) or p < 0 or p > 1:
                        raise ValueError("Invalid probability")
                    values[column][key] = p
    if not set(labels) <= seen or seen - set(labels) != set(released_exclusions):
        raise ValueError("Prediction IDs differ from the retained and released exclusion sets")
    differences = {}
    for _, seed, _ in cols[:len(SEEDS)]:
        differences[str(seed)] = (
            auc(labels, values[f"source_restricted_tabicl_{seed}"])
            - auc(labels, values[f"source_restricted_lightgbm_{seed}"])
        )
    return {"delta_auc": fsum(differences.values()) / len(differences), "by_seed": differences,
            "n": len(labels), "events": sum(labels.values())}
