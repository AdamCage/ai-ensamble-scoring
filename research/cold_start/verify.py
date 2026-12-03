"""Check the primary reported effects from released, ID-level predictions only."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss, roc_auc_score

OUT = Path(__file__).resolve().parents[2] / "public/cold-start"


def paired(scores, labels, names):
    if (not scores.index.is_unique or not labels.index.is_unique or set(scores.index) != set(labels.index)
            or scores[names].isna().any().any() or set(labels.y) != {0,1}):
        raise ValueError("Predictions and outcomes must have the same unique IDs and both classes")
    return labels.loc[scores.index, "y"]


def check(name, found, table_value):
    np.testing.assert_allclose(found,table_value,atol=2e-10,rtol=0,err_msg=name)
    print(f"{name}: {found:+.7f}")


def main():
    f = OUT / "learning"
    scores = pd.read_csv(f/"predictions.csv.gz").query("n==1000").pivot(index="id",columns="model",values="p")
    y = paired(scores,pd.read_csv(f/"outcomes.csv",index_col="id"),["prior_linear","logistic"])
    saved = pd.read_csv(f/"paired.csv").query("primary==True").iloc[0]
    check("Taiwan: prior - LR, log loss",log_loss(y,scores.prior_linear)-log_loss(y,scores.logistic),saved.estimate)

    pair_dir = OUT/"decision-pair"
    model_scores = {}
    for name in ["tdecision","qwen"]:
        rows = pd.read_csv(pair_dir/f"predictions_{name}.csv",index_col="id")
        if not rows.index.is_unique or len(rows) != 256:
            raise ValueError("Changed H2 roster")
        model_scores[name] = rows.p.where(rows.status.eq("ok"))
    if set(model_scores["tdecision"].index) != set(model_scores["qwen"].index):
        raise ValueError("Unpaired decision models")
    both = pd.DataFrame(model_scores).dropna()
    labels = pd.read_csv(f/"outcomes.csv",index_col="id").loc[both.index]
    y = paired(both,labels,["tdecision","qwen"])
    effect = json.loads((pair_dir/"metrics.json").read_bytes())["roc_auc_delta_tdecision_minus_qwen"]["point"]
    check("Taiwan: T-Decision - Qwen 0.8B, ROC-AUC",roc_auc_score(y,both.tdecision)-roc_auc_score(y,both.qwen),effect)

    f = OUT/"external"
    df = pd.read_csv(f/"predictions.csv.gz")
    # Full contexts have one prediction per method and ID.
    matches = df[(df.feature_set=="common")&(df.budget==600)]
    probability = "score" if "score" in matches.columns else "p"
    scores = matches.pivot(index="id",columns="model",values=probability)
    y = paired(scores,pd.read_csv(f/"holdout_outcomes.csv",index_col="id"),["tabicl","lr"])
    metrics = pd.read_csv(f/"curve.csv").query("feature_set=='common' and budget==600").set_index("model")
    check("Germany: TabICL - LR, ROC-AUC",roc_auc_score(y,scores.tabicl)-roc_auc_score(y,scores.lr),
          metrics.loc["tabicl","auc"]-metrics.loc["lr","auc"])

    f = OUT/"oot"
    sba = pd.read_csv(f/"predictions.csv.gz",index_col="id")
    names = [f"local_{s}_1000" for s in range(7301,7306)]
    y = paired(sba,pd.read_csv(f/"outcomes.csv",index_col="id"),["source",*names])
    check("SBA 2017-19: local LR - source LR, ROC-AUC",
          np.mean([roc_auc_score(y,sba[c]) for c in names])-roc_auc_score(y,sba.source),
          json.loads((f/"paired.json").read_bytes())["delta"])

    f = OUT/"replication"
    sba = pd.read_csv(f/"predictions.csv.gz",index_col="id")
    excluded = json.loads((f/"release.json").read_bytes())["excluded_invalid_dates"]
    sba = sba.drop(index=excluded)
    labels = pd.read_csv(f/"outcomes.csv",index_col="id")
    models = ["tabicl","lightgbm"]
    cols = {m:[f"source_restricted_{m}_{s}" for s in range(8113,8118)] for m in models}
    y = paired(sba,labels,cols["tabicl"]+cols["lightgbm"])
    auc = {m:np.mean([roc_auc_score(y,sba[c]) for c in cols[m]]) for m in models}
    saved = pd.read_csv(f/"paired.csv").set_index("contrast").loc["source_restricted_tabicl_minus_lightgbm"]
    check("SBA 2020-22: source TabICL - source LightGBM, ROC-AUC",auc["tabicl"]-auc["lightgbm"],saved.delta_auc)


if __name__ == "__main__":
    main()
