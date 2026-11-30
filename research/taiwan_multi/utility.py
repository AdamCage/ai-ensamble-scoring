"""Diagnostic paired intervals for registered contrasts, without multiplicity adjustment.

Each bootstrap draw resamples groups once for both endpoints. Top-10% capacity
is ceil(0.10 * draw size) for every model, with the frozen lexical ID tie-break.
Run as python -m research.taiwan_multi.utility after evaluation.
"""

import numpy as np
import pandas as pd

from research.evaluate import N_BOOTSTRAP, SEED
from research.taiwan.classification_atlas import plan


CONTROLS = ("mean1", "expert", "boosting_full", "logistic_full")
RANKING_METRICS = ("average_precision", "capture_at_10")
DIRECT = [f"probability_r{i}" for i in range(1, 5)]


def paired(frame, scope, candidate, controls, names, measures):
    y = frame.y.to_numpy()
    groups, unique = pd.factorize(frame.group, sort=True)
    if len(unique) < 2 or len(np.unique(y)) != 2:
        for control in controls:
            for name in names:
                yield {
                    "scope": scope, "candidate": candidate, "control": control, "metric": name,
                    "n": len(y), "events": int(y.sum()), "groups": len(unique),
                    "valid_replicates": 0, "status": "insufficient_outcomes_or_groups",
                }
        return

    def endpoints(weights):
        return np.array([measure(weights) for measure in measures])

    point = endpoints(np.ones(len(y), dtype=int))
    rng = np.random.default_rng(SEED)
    boot = []
    for _ in range(N_BOOTSTRAP):
        sampled = rng.integers(len(unique), size=len(unique))
        weights = np.bincount(sampled, minlength=len(unique))[groups]
        events = weights @ y
        if 0 < events < weights.sum():
            values = endpoints(weights)
            boot.append(values[0] - values[1:])
    interval = np.quantile(boot, [.025, .975], axis=0)

    for i, control in enumerate(controls):
        for j, name in enumerate(names):
            yield {
                "scope": scope, "candidate": candidate, "control": control, "metric": name,
                "n": len(y), "events": int(y.sum()), "groups": len(unique),
                "valid_replicates": len(boot), "status": "diagnostic",
                "estimate_candidate": point[0, j], "estimate_control": point[i + 1, j],
                "delta": point[0, j] - point[i + 1, j],
                "ci_low": interval[0, i, j], "ci_high": interval[1, i, j],
            }


def ranking_measure(frame, model):
    evaluate = plan(frame, model)

    def measure(weights):
        decisions, ranking = evaluate(weights)
        return ranking["average_precision"], decisions["top10"]["recall"]

    return measure


def brier_measure(y, probability):
    loss = np.square(y - probability)
    return lambda weights: (np.average(loss, weights=weights),)


def build(frame):
    for scope, sub in (("all", frame), ("all16_valid", frame.loc[frame.all16_valid])):
        models = ("mean4", *CONTROLS)
        yield from paired(sub, scope, models[0], CONTROLS, RANKING_METRICS,
                          [ranking_measure(sub, model) for model in models] if len(sub) else ())

    valid = frame.dropna(subset=DIRECT)
    y = valid.y.to_numpy()
    probability_k4 = valid[DIRECT].mean(axis=1).to_numpy()
    probability_k1 = valid[DIRECT[0]].to_numpy()
    yield from paired(valid, "valid_probability_all4", "probability_k4", ("probability_k1",),
                      ("brier",), [brier_measure(y, p) for p in (probability_k4, probability_k1)])


def main():
    from research.taiwan_multi.custody import STORE, verify

    verify()
    frame = pd.read_csv(STORE / "paired_scores.csv", index_col="id", dtype={"id": str},
                        float_precision="round_trip")
    if (not frame.index.is_unique or frame.group.isna().any()
            or set(frame.y.unique()) != {0, 1} or not frame.all16_valid.isin([True, False]).all()):
        raise ValueError("Invalid released evaluation frame")
    pd.DataFrame(build(frame)).to_csv(STORE / "utility_paired.csv", index=False)


if __name__ == "__main__":
    main()
