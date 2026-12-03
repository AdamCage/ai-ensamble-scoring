"""Post-hoc transfer check for source- and target-conditioned TabICL on released SBA test."""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss, roc_auc_score

from public.replay import auc_plan
from research.cold_start.external_german import CHECKPOINT
from research.cold_start.oot import CAT, DATA, NUM, OUT, digest, model, read_json, write_json

SEED = 8113


def predict(checkpoint):
    from tabicl import TabICLClassifier

    if digest(checkpoint) != CHECKPOINT:
        raise ValueError("Wrong TabICLv2 checkpoint")
    spec = read_json(OUT / "cohort.json")
    for name in ["sba_train.csv", "sba_test_x.csv"]:
        if digest(DATA/name) != spec[name]:
            raise ValueError(name)
    history = pd.read_csv(DATA / "sba_train.csv")
    test = pd.read_csv(DATA / "sba_test_x.csv")
    prediction = test[["id"]].copy()
    runs = []
    for split in ["source","target"]:
        hist = history.loc[history.split.eq(split)].sort_values("id")
        chosen = np.random.default_rng(SEED).permutation(len(hist))[:1000]
        sample = hist.iloc[chosen]
        if sample.y.nunique() != 2:
            raise ValueError("Insufficient events")
        x, xt = sample[NUM + CAT], test[NUM + CAT]
        for name, clf in [("lr", model()), ("tabicl", TabICLClassifier(
                model_path=checkpoint, allow_auto_download=False, n_estimators=2, device="cpu", n_jobs=4,
                random_state=739))]:
            t0 = time.perf_counter()
            prediction[f"{split}_{name}"] = clf.fit(x, sample.y).predict_proba(xt)[:, 1]
            runs.append({"model":name,"split":split,"training":1000,"events":int(sample.y.sum()),
                         "elapsed_seconds": round(time.perf_counter()-t0,2)})
    prediction.to_csv(OUT/"sector_predictions.csv.gz", index=False, compression={"method":"gzip","mtime":0})
    write_json(OUT/"sector_runtime.json", {"seed":SEED,"checkpoint_sha256":CHECKPOINT,"runs":runs})


def replay():
    pred = pd.read_csv(OUT/"sector_predictions.csv.gz",index_col="id")
    labels = pd.read_csv(OUT/"outcomes.csv", index_col="id")
    if not pred.index.equals(labels.index) or not pred.index.is_unique or not pred.apply(lambda p:p.between(0,1)).all().all():
        raise ValueError("Invalid paired data")
    y = labels.y.to_numpy()
    metrics = {c:{"auc":roc_auc_score(y, p),"log_loss":log_loss(y,p)} for c,p in pred.items()}
    plans = {c:auc_plan(y,p.to_numpy()) for c,p in pred.items()}
    rng = np.random.default_rng(8114)
    draws = []
    for _ in range(40):
        w = rng.multinomial(len(y),np.full(len(y),1/len(y)),size=50)
        w = w[(w[:,y==1].sum(axis=1)>0) & (w[:,y==0].sum(axis=1)>0)]
        draws.append(pd.DataFrame({c:f(w) for c,f in plans.items()}))
    bootstrap = pd.concat(draws)
    def contrasts(v):
        source = v["source_tabicl"] - v["source_lr"]
        target = v["target_tabicl"] - v["target_lr"]
        return {"tabicl_minus_lr_source":source, "tabicl_minus_lr_target":target,
                "source_advantage_minus_target_advantage":source-target}
    point = contrasts({k:m["auc"] for k,m in metrics.items()})
    paired = {k:{"delta":point[k],"ci":np.quantile(v,[.025,.975]).tolist()} for k,v in contrasts(bootstrap).items()}
    write_json(OUT/"sector_transfer.json",{"metrics":metrics,"paired_auc":paired, "n":len(y),"events":int(y.sum())})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["predict","replay"])
    parser.add_argument("--checkpoint", type=Path)
    args = parser.parse_args()
    if args.stage == "predict":
        if not args.checkpoint:
            parser.error("predict requires --checkpoint")
        predict(args.checkpoint)
    else:
        replay()
