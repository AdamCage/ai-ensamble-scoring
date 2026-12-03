"""Exploratory label availability and selective observation on the released Taiwan cohort."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.metrics import log_loss, roc_auc_score
from threadpoolctl import threadpool_limits

from research.cold_start.learning import CAL, OUTCOMES, boosted, cohort, full_logistic, full_view, views
from research.taiwan.prepare import DATA, prepare
from research.taiwan_fresh.controls import context_from_workbook

OUT = Path("public/cold-start/history")
SEEDS = (11801, 11802, 11803, 11804, 11805)


def fit():
    OUT.mkdir(parents=True, exist_ok=True)
    design = cohort()
    test = design[design.split.eq("test")]
    cal = design[design.split.eq("calibration")]
    xt = full_view(views(test)[0], test)
    xc = full_view(views(cal)[0], cal)
    yc = pd.read_csv(CAL).set_index("id").loc[cal.index, "y"]
    if not (DATA / "dev.csv").exists():
        prepare()
    dev = pd.read_csv(DATA / "dev.csv").sort_values("id").drop_duplicates("group").reset_index(drop=True)
    if set(dev.id) & set(design.index) or set(dev.group) & set(design.group):
        raise ValueError("Overlapping history and test")
    xd = full_view(views(dev)[0], context_from_workbook(dev.id))
    pred = {}
    fits = []

    def record(policy, seed, n, x, y, ids):
        column = f"{policy}_{seed}_{n}"
        logistic = full_logistic(x).fit(x, y)
        pred["lr_" + column] = logistic.predict_proba(xt)[:, 1]
        if policy == "development":
            pred["gbm_" + column] = expit(boosted(x, y.to_numpy(), xt))
        signature = hashlib.sha256("\n".join(ids).encode()).hexdigest()
        fits.append([policy, seed, n, int(y.sum()), signature])

    # Same random stream of arriving accounts for both eligibility policies.
    low_risk = set(cal.assign(tie_id=cal.index).sort_values(["foundation", "tie_id"]).head(len(cal)//2).index)
    for seed in SEEDS:
        order = np.random.default_rng(seed).permutation(np.sort(cal.index))
        eligible = np.array([i for i in order if i in low_risk])
        for n in (100, 250, 500):
            for policy, ids in (("random", order[:n]), ("lowrisk", eligible[:n])):
                record(policy, seed, n, xc.loc[ids], yc.loc[ids], ids)
        larger = np.random.default_rng(seed).permutation(len(xd))
        for n in (1000, 2500, 5000, 10000, 20000):
            ids = larger[:n]
            record("development", seed, n, xd.iloc[ids], dev.y.iloc[ids], dev.id.iloc[ids])
    pd.DataFrame(pred, index=test.index).to_csv(OUT / "predictions.csv.gz", float_format="%.12g",
                                              compression={"method":"gzip", "mtime":0})
    pd.DataFrame(fits, columns=["policy","seed","n","train_events","ordered_id_sha256"]).to_csv(OUT / "fits.csv", index=False)


def replay():
    p = pd.read_csv(OUT / "predictions.csv.gz", index_col="id")
    labels = pd.read_csv(OUTCOMES, index_col="id")
    if set(p.index) != set(labels.index) or not labels.group.is_unique or not p.index.is_unique:
        raise ValueError("Unpaired forecasts")
    y = labels.loc[p.index, "y"]
    rows = []
    for col in p:
        model, policy, seed, n = col.split("_")
        rows.append([model, policy, int(seed), int(n), roc_auc_score(y, p[col]), log_loss(y, p[col])])
    metrics = pd.DataFrame(rows, columns=["model", "policy", "seed", "n", "roc_auc", "log_loss"])
    metrics.groupby(["policy","model","n"]).agg(
        roc_auc_mean=("roc_auc","mean"), roc_auc_seed_sd=("roc_auc","std"),
        log_loss_mean=("log_loss","mean"), log_loss_seed_sd=("log_loss","std")
    ).to_csv(OUT / "metrics.csv")
    # For fixed fitted policies the paired loss contrast can be bootstrapped at the borrower level.
    individual = pd.DataFrame({c: -np.where(y, np.log(np.clip(p[c], 1e-15, 1)),
                                                np.log(np.clip(1-p[c], 1e-15, 1))) for c in p})
    rng = np.random.default_rng(11806)
    draws = rng.integers(len(y), size=(2000, len(y)))
    comparisons = []
    for n in (100,250,500):
        diff = np.mean([individual[f"lr_lowrisk_{seed}_{n}"] - individual[f"lr_random_{seed}_{n}"]
                        for seed in SEEDS], axis=0)
        lo, hi = np.quantile(diff[draws].mean(axis=1), [.025, .975])
        comparisons.append([n, diff.mean(), lo, hi])
    pd.DataFrame(comparisons, columns=["n", "delta_log_loss_lowrisk_minus_random", "lo", "hi"]).to_csv(
        OUT / "paired.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["fit", "replay"])
    with threadpool_limits(limits=1, user_api="blas"):
        (fit if parser.parse_args().stage == "fit" else replay)()
