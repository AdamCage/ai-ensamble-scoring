"""Recompute paired exploratory curve summaries from published predictions."""
import argparse
import json
from functools import reduce
from operator import add

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from threadpoolctl import threadpool_limits

from research.cold_start.learning import (
    EPS, OUT, OUTCOMES, PREDICTIONS, ROOT, SEEDS, SIZES, cohort, digest, label_table, save_csv,
)

DRAWS = 2000
BOOTSTRAP_SEED = 20261223
CONTRASTS = (("prior_linear", "logistic"), ("prior_boost", "lightgbm"),
             ("prior_linear", "platt"), ("platt", "foundation"))
METRICS = ("roc_auc", "log_loss", "brier")


def outcomes(release):
    table = cohort()
    test = table.loc[table.split.eq("test"), ["group"]]
    manifest = json.loads((OUT / "fit_manifest.json").read_text(encoding="utf-8"))
    if digest(PREDICTIONS) != manifest["sha256"][PREDICTIONS.as_posix()]:
        raise ValueError("Predictions changed after fit manifest")
    if release:
        test["y"] = label_table(ROOT / "test_y.csv", test.index)
        save_csv(test.reset_index(), OUTCOMES)
    published = pd.read_csv(OUTCOMES, dtype={"id": str, "group": str}).set_index("id")
    if not test.group.equals(published.group) or set(published.y) != {0, 1}:
        raise ValueError("Outcome table differs from preregistered IDs/groups")
    return published


def weighted_metrics(y, p, weights):
    pos = y == 1
    neg = ~pos
    neg_order = np.flatnonzero(neg)[np.argsort(p[neg], kind="stable")]
    left = np.searchsorted(p[neg_order], p[pos], side="left")
    right = np.searchsorted(p[neg_order], p[pos], side="right")
    neg_weight = np.column_stack([np.zeros(len(weights)), np.cumsum(weights[:, neg_order], axis=1)])
    pos_weight = weights[:, pos]
    auc = np.sum(pos_weight * (neg_weight[:, left] + neg_weight[:, right]) / 2, axis=1)
    auc /= pos_weight.sum(axis=1) * neg_weight[:, -1]
    loss = -np.where(pos, np.log(p), np.log1p(-p))
    return np.column_stack([auc, weights @ loss / len(y), weights @ (y-p)**2 / len(y)])


def summary(seed_values, draws):
    result = []
    for i, metric in enumerate(METRICS):
        lower, upper = np.quantile(draws[1:, i], (0.025, 0.975))
        result.append({"metric": metric, "estimate": draws[0, i], "lo": lower, "hi": upper,
                       "history_sd": np.std(seed_values[:, i], ddof=1) if len(seed_values) > 1 else np.nan,
                       "histories": len(seed_values)})
    return result


def calculate(labels):
    predictions = pd.read_csv(PREDICTIONS, dtype={"id": str})
    if not predictions.p.between(EPS, 1-EPS).all() or set(predictions.n) != set(SIZES):
        raise ValueError("Invalid score or size")
    y = labels.y.to_numpy()
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    weights = np.vstack([np.ones(len(y)), rng.multinomial(len(y), np.full(len(y), 1/len(y)), size=DRAWS)])
    metrics, pairs, seed_table = [], [], []
    fixed = None
    for n, frame in predictions.groupby("n", sort=True):
        expected_seeds = (0,) if n in (0, 1000) else SEEDS
        pivot = frame.pivot(index="id", columns=["model", "seed"], values="p")
        if set(pivot.index) != set(labels.index) or pivot.isna().any().any():
            raise ValueError(f"Unpaired predictions at n={n}")
        pivot = pivot.loc[labels.index]
        aggregate, point = {}, {}
        for model in pivot.columns.get_level_values("model").unique():
            if set(pivot[model].columns) != set(expected_seeds):
                raise ValueError(f"Incorrect seeds for {model} at n={n}")
            if model == "foundation":
                if fixed is None:
                    p = pivot[model][0].to_numpy()
                    fixed = p, weighted_metrics(y, p, weights)
                if not np.array_equal(pivot[model].to_numpy(), np.tile(fixed[0][:, None], len(expected_seeds))):
                    raise ValueError("Frozen FM scores drifted")
                vals = [fixed[1]] * len(expected_seeds)
            else:
                vals = [weighted_metrics(y, pivot[model][seed].to_numpy(), weights) for seed in expected_seeds]
            aggregate[model] = reduce(add, vals) / len(vals)
            point[model] = np.vstack([values[0] for values in vals])
            metrics.extend({"n": n, "model": model, **row} for row in summary(point[model], aggregate[model]))
            seed_table.extend({"n": n, "seed": seed, "model": model, **dict(zip(METRICS, values))}
                              for seed, values in zip(expected_seeds, point[model]))
        if n == 0:
            continue
        for a, b in CONTRASTS:
            interval = summary(point[a] - point[b], aggregate[a] - aggregate[b])
            pairs.extend({"n": n, "first": a, "second": b, **row,
                          "primary": n == 1000 and (a, b) == CONTRASTS[0] and row["metric"] == "log_loss"}
                         for row in interval[:2])
    return pd.DataFrame(metrics), pd.DataFrame(pairs), pd.DataFrame(seed_table)


def plots(metrics, pairs):
    sns.set_theme(style="whitegrid")
    styles = dict(zip(["foundation", "constant", "logistic", "lightgbm", "intercept", "platt",
                       "prior_linear", "prior_boost"], sns.color_palette("colorblind", 8)))
    positions = dict(zip(SIZES, range(len(SIZES))))
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5), layout="constrained")
    for metric, label, ax in zip(METRICS, ["ROC-AUC", "Log loss"], axes):
        data = metrics[metrics.metric.eq(metric)]
        for model, rows in data.groupby("model", sort=False):
            x = rows.n.map(positions)
            ax.plot(x, rows.estimate, marker="o", markersize=3, color=styles[model], label=model)
            if model in {"prior_linear", "logistic"}:
                ax.fill_between(x, rows.lo, rows.hi, color=styles[model], alpha=0.12)
        ax.set(xticks=list(positions.values()), xticklabels=list(positions), ylabel=label,
               xlabel="Local labels", title=label)
    axes[0].legend(ncols=2, fontsize=8, loc="lower right")
    fig.suptitle("Taiwan Decision · paired evaluation on 1,000 existing accounts")
    fig.savefig(OUT / "learning_curves.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5), layout="constrained")
    for metric, label, ax in zip(METRICS, ["Δ ROC-AUC", "Δ log loss"], axes):
        data = pairs[pairs.metric.eq(metric)]
        for (a, b), rows in data.groupby(["first", "second"], sort=False):
            x = rows.n.map(positions)
            ax.plot(x, rows.estimate, marker="o", markersize=3, color=styles[a], label=f"{a} − {b}")
            ax.fill_between(x, rows.lo, rows.hi, color=styles[a], alpha=0.12)
        ax.axhline(0, color="grey", linestyle="--")
        ax.set(xticks=list(positions.values())[1:], xticklabels=list(positions)[1:],
               xlabel="Local labels", ylabel=label, title=label)
    axes[0].legend(fontsize=8, loc="best")
    fig.suptitle("Paired differences · pointwise 95% test-group bootstrap intervals")
    fig.savefig(OUT / "paired_curves.png", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release-existing-test", action="store_true")
    args = parser.parse_args()
    labels = outcomes(args.release_existing_test)
    with threadpool_limits(limits=1, user_api="blas"):
        metrics, pairs, seed_table = calculate(labels)
    for name, frame in (("metrics", metrics), ("paired", pairs), ("metrics_by_seed", seed_table)):
        save_csv(frame, OUT / f"{name}.csv")
    plots(metrics, pairs)
    files = [OUTCOMES, PREDICTIONS, OUT / "fit_manifest.json", OUT / "protocol.md", *[
        OUT / name for name in ["metrics.csv", "paired.csv", "metrics_by_seed.csv",
                                "learning_curves.png", "paired_curves.png"]
    ]]
    (OUT / "eval_manifest.json").write_text(json.dumps({
        "status": "exploratory_reuse", "test_rows": len(labels), "test_events": int(labels.y.sum()),
        "bootstrap_draws": DRAWS, "bootstrap_seed": BOOTSTRAP_SEED,
        "sha256": {path.as_posix(): digest(path) for path in files},
    }, indent=2) + "\n", encoding="utf-8")
    print(pairs[pairs.primary].to_string(index=False))


if __name__ == "__main__":
    main()
