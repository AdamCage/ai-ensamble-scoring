"""Reproduce the historical post hoc tie-break comparison from released Fresh scores."""

import csv
from pathlib import Path

import numpy as np
from scipy.stats import rankdata


ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "results/taiwan/fresh/paired_scores.csv"
OUTPUT = ROOT / "results/taiwan/multi/tiebreak_historical.csv"
MODELS = ("ensemble", "expert", "ensemble_expert")
BOOTSTRAPS = 2000
SEED = 20261130


def metrics(y, scores, ids):
    events = int(y.sum())
    ranks = rankdata(scores, axis=0, method="average")
    auc = (y @ ranks - events * (events + 1) / 2) / (events * (len(y) - events))
    top_n = (len(y) + 9) // 10
    order = np.lexsort((np.broadcast_to(ids[:, None], scores.shape), -scores), axis=0)
    captured = y[order[:top_n]].sum(axis=0)
    return auc, captured, captured / events


def evaluate(rows, scope):
    y = np.array([int(row["y"]) for row in rows])
    ids = np.array([row["id"] for row in rows])
    groups = sorted({row["group"] for row in rows})
    members = {group: [] for group in groups}
    for i, row in enumerate(rows):
        members[row["group"]].append(i)

    ensemble, expert = np.array([[float(row[name]) for row in rows] for name in MODELS[:2]])
    # Equal pairs keep the same score. Card IDs enter only the quota order.
    pairs = list(zip(ensemble, expert, strict=True))
    levels = {pair: rank for rank, pair in enumerate(sorted(set(pairs)))}
    scores = np.column_stack((ensemble, expert, [levels[pair] for pair in pairs]))
    point = metrics(y, scores, ids)
    reversed_ids = np.sort(ids)[::-1][np.argsort(np.argsort(ids))]
    assert np.array_equal(point[0], metrics(y, scores, reversed_ids)[0])

    bootstrap = []
    rng = np.random.default_rng(SEED)
    for _ in range(BOOTSTRAPS):
        drawn = rng.choice(groups, size=len(groups), replace=True)
        sampled = np.array([i for group in drawn for i in members[group]])
        sampled_y = y[sampled]
        if 0 < sampled_y.sum() < len(sampled_y):
            bootstrap.append(metrics(sampled_y, scores[sampled], ids[sampled]))

    summary = {
        "scope": scope, "n": len(y), "events": int(y.sum()), "top_n": (len(y) + 9) // 10,
        "groups": len(groups), "valid_replicates": len(bootstrap),
    }
    replicates = np.asarray(bootstrap)
    for i, model in enumerate(MODELS):
        yield {
            **summary, "candidate": model, "control": "", "auc": point[0][i],
            "tp_at_10": int(point[1][i]), "capture_at_10": point[2][i],
        }
    for i, control in enumerate(MODELS[:2]):
        comparison = {**summary, "candidate": MODELS[2], "control": control}
        for j, metric in enumerate(("auc", "tp_at_10", "capture_at_10")):
            low, high = np.quantile(replicates[:, j, 2] - replicates[:, j, i], [.025, .975])
            comparison.update({
                f"delta_{metric}": point[j][2] - point[j][i],
                f"delta_{metric}_ci_low": low, f"delta_{metric}_ci_high": high,
            })
        yield comparison


def main():
    with SOURCE.open(newline="", encoding="utf-8-sig") as file:
        rows = list(csv.DictReader(file))
    complete = [row for row in rows if int(row["valid_forms"]) == 4]
    results = [*evaluate(rows, "all"), *evaluate(complete, "four_valid")]
    columns = list(dict.fromkeys(key for result in results for key in result))
    with OUTPUT.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(results)


if __name__ == "__main__":
    main()
