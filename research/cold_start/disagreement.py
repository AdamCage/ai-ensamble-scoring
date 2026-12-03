"""Descriptive audits of prediction dispersion in the two previously released Taiwan series."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

OUT = Path("public/cold-start/diagnostics")
DM = Path("public/decision-atlas/study/predictions.csv")
REPEATS = OUT / "probability_repeats.csv.gz"
MODELS = ["tdecision", "deepseek", "drex", "liquid", "bison"]
PROBS = [f"probability_r{i}" for i in range(1, 5)]


def export():
    scores = pd.read_csv("results/taiwan/multi/predictions.csv").set_index("id", verify_integrity=True)
    y = pd.read_csv("data/taiwan/multi/y.csv").set_index("id", verify_integrity=True)
    if set(scores.index) != set(y.index):
        raise ValueError("4x4 rows mismatch")
    scores[PROBS].join(y[["y"]]).to_csv(REPEATS, compression={"method":"gzip","mtime":0})


def replay():
    reps = pd.read_csv(REPEATS).set_index("id", verify_integrity=True)
    valid = reps.dropna(subset=PROBS)
    if not valid[PROBS].apply(lambda c: c.between(0, 1)).all().all():
        raise ValueError("Invalid probability")
    p, y = valid[PROBS].to_numpy(), valid.y.to_numpy()
    # Exact within-card Brier decomposition for the four available probability draws.
    single = ((p - y[:, None])**2).mean(axis=1)
    ensemble = (p.mean(axis=1) - y)**2
    variance = p.var(axis=1)
    np.testing.assert_allclose(single, ensemble + variance, atol=1e-12)
    error_corr = np.corrcoef((p - y[:,None]).T)
    rng = np.random.default_rng(2091)
    def interval(values):
        idx = rng.integers(len(values), size=(2000, len(values)))
        return np.quantile(np.asarray(values)[idx].mean(axis=1), [.025,.975]).tolist()
    dm = pd.read_csv(DM).set_index("id", verify_integrity=True)
    if not dm.group.is_unique:
        raise ValueError("Non-independent rows")
    cal = dm[dm.split.eq("calibration")].dropna(subset=MODELS)
    test = dm[dm.split.eq("test")].dropna(subset=MODELS).copy()
    # Put heterogeneous score scales onto calibration empirical percentiles, including ties.
    def spread(frame):
        ranks = []
        for model in MODELS:
            ref = np.sort(cal[model])
            ranks.append((np.searchsorted(ref, frame[model], side="left")
                          + np.searchsorted(ref, frame[model], side="right"))/(2*len(ref)))
        return np.std(ranks, axis=0)
    cutoff = np.quantile(spread(cal), .75)
    test["disagreement"] = spread(test)
    test["high"] = test.disagreement.ge(cutoff)
    test["ensemble_p"] = test[MODELS].mean(axis=1)
    test["brier"] = (test.ensemble_p - test.y)**2
    high, low = [test.loc[test.high.eq(flag), "brier"].to_numpy() for flag in [True, False]]
    a = rng.integers(len(high), size=(2000, len(high)))
    b = rng.integers(len(low), size=(2000, len(low)))
    pd.DataFrame({"id":test.index, "y":test.y, "disagreement":test.disagreement, "high":test.high,
                  "mean_p":test.ensemble_p, "squared_error":test.brier}).to_csv(OUT / "disagreement.csv", index=False)
    result = {
        "probability_repeats":{"all_cards":len(reps), "complete_four":len(valid), "events":int(y.sum()),
                              "avg_single_brier":single.mean(), "mean_prediction_brier":ensemble.mean(),
                              "within_card_variance":variance.mean(), "variance_ci":interval(variance),
                              "avg_pair_residual_pearson":error_corr[np.triu_indices(4, 1)].mean()},
        "models":MODELS, "dispersion":{"cal_complete":len(cal), "test_complete":len(test),
                                  "cal_q75_cutoff":cutoff, "high_n":len(high), "lower_n":len(low),
                                  "high_brier":high.mean(), "lower_brier":low.mean(),
                                  "delta_high_minus_lower":high.mean()-low.mean(),
                                  "delta_ci":np.quantile(high[a].mean(axis=1)-low[b].mean(axis=1), [.025,.975]).tolist(),
                                  "spearman_dispersion_vs_squared_error":spearmanr(test.disagreement,test.brier).statistic}}
    (OUT / "results.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["export","replay"])
    OUT.mkdir(parents=True, exist_ok=True)
    (export if parser.parse_args().stage == "export" else replay)()
