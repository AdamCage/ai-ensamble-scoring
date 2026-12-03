"""Execute the Episteme-registered second temporal cohort of the SBA 7(a) study."""
import argparse
import hashlib
import time
from pathlib import Path
from urllib.request import urlretrieve

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.base import clone
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score

from public.replay import auc_plan
from research.cold_start.external_german import CHECKPOINT
from research.cold_start.oot import CAT, DATA, NUM, ROOT, SOURCE, SOURCE_HASH, digest, model, read_json, write_json

OUT = ROOT / "public/cold-start/replication"
FUTURE = DATA / "sba_7a_2020_present.csv"
URL = "https://data.sba.gov/sites/default/files/uploaded_resources/FOIA_7a_FY2020_Present_asof_260930.csv"
NEW_HASH = "b56194df6da2c22c318fcfc9f8f087152bc54e2be391c4cc70316514c37ef8e6"
XFILE = DATA / "replication_test_x.csv"
TRAIN = DATA / "sba_train.csv"
VIEWS = {"restricted": (NUM[:3], ["ProcessingMethod"]), "full": (NUM,CAT)}
SEEDS = range(8113,8118)
METHODS = ["lr","lightgbm","tabicl"]


def borrower(frame):
    return (frame.BorrName.fillna("").str.upper().str.replace(r"[^A-Z0-9]", "", regex=True)
            + "|" + frame.BorrState.fillna("").str.strip().str.upper())


def prepare():
    if not FUTURE.exists():
        part = FUTURE.with_suffix(".part")
        urlretrieve(URL, part)
        if digest(part) != NEW_HASH:
            raise ValueError("Unexpected SBA download")
        part.replace(FUTURE)
    if digest(FUTURE) != NEW_HASH or digest(SOURCE) != SOURCE_HASH:
        raise ValueError("Unexpected SBA data vintage")
    source_record = read_json(OUT.parent / "oot/cohort.json")
    if digest(TRAIN) != source_record[TRAIN.name]:
        raise ValueError("Historical training file changed")
    keycols = ["BorrName","BorrState"]
    old_names = set(borrower(pd.read_csv(SOURCE, usecols=keycols)))
    cols = ["AsOfDate","NaicsCode","ApprovalDate","FirstDisbursementDate","GrossApproval",
            "SBAGuaranteedApproval",*keycols,*NUM[2:],*CAT]
    x = pd.read_csv(FUTURE, usecols=cols, dtype={"NaicsCode":str}, low_memory=False)
    counts = {"source_rows":len(x)}
    if set(x.AsOfDate) != {"2026-09-30"}:
        raise ValueError("Unexpected snapshot")
    issue = pd.to_datetime(x.FirstDisbursementDate, errors="coerce")
    approval = pd.to_datetime(x.ApprovalDate, errors="coerce")
    keep = issue.dt.year.between(2020,2022) & approval.le(issue) & x.NaicsCode.str[:2].isin(["44","45"])
    x = x.loc[keep].copy()
    counts["retail_dated_issuances"] = len(x)
    group = borrower(x)
    x = x.loc[~(group.isin(old_names) | group.str.startswith("|") | group.str.endswith("|"))].copy()
    counts["unseen_key_with_name_state"] = len(x)
    x["group"] = group.loc[x.index]
    x["issue"] = issue.loc[x.index]
    x = x.sort_values("issue",kind="stable").drop_duplicates("group").copy()
    counts["unique_new_borrowers"] = len(x)
    x["row"] = x.index
    x["id"] = [hashlib.sha256(f"sba/7a/260930/FY2020/{i}".encode()).hexdigest()[:32] for i in x.index]
    x = x.sort_values("id").head(7000).copy()
    if len(x) != 7000 or not x.id.is_unique or set(x.id) & set(pd.read_csv(TRAIN,usecols=["id"]).id):
        raise ValueError("Invalid new cohort")
    x["log_amount"] = np.log1p(x.GrossApproval.where(x.GrossApproval.gt(0)))
    share = x.SBAGuaranteedApproval / x.GrossApproval.where(x.GrossApproval.gt(0))
    x["guarantee_share"] = share.where(share.between(0,1))
    for c in CAT:
        x[c] = x[c].fillna("(missing)")
    x[["id","row","issue",*NUM,*CAT]].to_csv(XFILE,index=False)
    counts.update({"n_selected":len(x), "issuance_years":x.issue.dt.year.value_counts().sort_index().to_dict(),
                   "sha256":{p.name:digest(p) for p in [SOURCE,FUTURE,TRAIN,XFILE]},
                   "predictors":VIEWS,"test_outcome_columns_loaded":False})
    write_json(OUT/"design.json",counts)


def attest(name, required):
    certificate = read_json(OUT/"governance"/name)
    for path in required:
        key = path.resolve().relative_to(ROOT).as_posix()
        if certificate["sha256"].get(key) != digest(path):
            raise ValueError(f"{name} does not bind {key}")


def predict(checkpoint):
    from tabicl import TabICLClassifier

    attest("preregistration.json",[OUT/"protocol.md",Path(__file__),XFILE,TRAIN,OUT/"design.json"])
    if digest(checkpoint) != CHECKPOINT:
        raise ValueError("Changed TabICL checkpoint")
    hist = pd.read_csv(TRAIN)
    test = pd.read_csv(XFILE)
    scores = test[["id"]].copy()
    runs = []
    for domain in ["source","target"]:
        pool = hist[hist.split.eq(domain)].sort_values("id")
        for seed in SEEDS:
            sample = pool.iloc[np.random.default_rng(seed).permutation(len(pool))[:1000]]
            for view, (num, cats) in VIEWS.items():
                x = sample[num+cats]
                xt = test[num+cats]
                lr = model()
                lr[0].transformers = [(k, clone(t), num if k=="numeric" else cats) for k,t,_ in lr[0].transformers]
                gbm = LGBMClassifier(n_estimators=100, max_depth=3, num_leaves=7, min_child_samples=20,
                                     learning_rate=.05, reg_lambda=5, random_state=739, deterministic=True,
                                     force_col_wise=True, n_jobs=2, verbosity=-1)
                xc, xct = x.copy(), xt.copy()
                for c in cats:
                    xc[c] = x[c].astype("category")
                    xct[c] = pd.Categorical(xt[c], categories=xc[c].cat.categories)
                tabicl = TabICLClassifier(model_path=checkpoint, allow_auto_download=False, n_estimators=2,
                                          device="cpu",n_jobs=4,random_state=739)
                for name, clf, inputs, target in [("lr",lr,x,xt),("lightgbm",gbm,xc,xct),("tabicl",tabicl,x,xt)]:
                    t0 = time.perf_counter()
                    key = f"{domain}_{view}_{name}_{seed}"
                    scores[key] = clf.fit(inputs,sample.y).predict_proba(target)[:,1]
                    runs.append([key,len(sample),int(sample.y.sum()),time.perf_counter()-t0,
                                 hashlib.sha256("\n".join(sample.id).encode()).hexdigest()])
    if len(scores.columns) != 61 or not scores.iloc[:,1:].apply(lambda p:p.between(0,1)).all().all():
        raise ValueError("Incomplete prediction series")
    scores.to_csv(OUT/"predictions.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    pd.DataFrame(runs,columns=["fit","n_train","events","seconds","ordered_id_sha256"]).to_csv(OUT/"runs.csv",index=False)
    write_json(OUT/"freeze.json",{p.name:digest(p) for p in [OUT/"predictions.csv.gz",OUT/"runs.csv",
                              OUT/"design.json",OUT/"protocol.md",Path(__file__)]})


def release():
    attest("prediction_registration.json",[OUT/"predictions.csv.gz", OUT/"freeze.json"])
    manifest = read_json(OUT/"design.json")["sha256"]
    if digest(FUTURE) != manifest[FUTURE.name] or digest(XFILE) != manifest[XFILE.name]:
        raise ValueError("Changed source")
    rows = pd.read_csv(XFILE,usecols=["id","row","issue"],parse_dates=["issue"])
    outcome = pd.read_csv(FUTURE,usecols=["ChargeOffDate","LoanStatus","GrossChargeOffAmount"],low_memory=False)
    obs = outcome.loc[rows.row].reset_index(drop=True)
    event = pd.to_datetime(obs.ChargeOffDate,errors="coerce")
    bad = event.lt(rows.issue) | (event.isna() & (obs.LoanStatus.eq("CHGOFF") |
                                                 obs.GrossChargeOffAmount.gt(0) | obs.ChargeOffDate.notna()))
    rows["y"] = event.between(rows.issue,rows.issue + pd.DateOffset(months=36)).astype(int)
    rows.loc[~bad,["id","y"]].to_csv(OUT/"outcomes.csv",index=False)
    write_json(OUT/"release.json",{"scored":len(rows),"excluded_invalid_dates":rows.loc[bad,"id"].tolist(),
                                  "outcomes_sha256":digest(OUT/"outcomes.csv")})


def evaluate():
    frozen = read_json(OUT/"freeze.json")
    predpath, ypath = OUT/"predictions.csv.gz", OUT/"outcomes.csv"
    if digest(predpath) != frozen[predpath.name] or digest(ypath) != read_json(OUT/"release.json")["outcomes_sha256"]:
        raise ValueError("Changed evidence")
    scores = pd.read_csv(predpath,index_col="id")
    outcomes = pd.read_csv(ypath,index_col="id")
    if not outcomes.index.is_unique or not scores.index.is_unique or (set(scores.index)-set(outcomes.index)
            != set(read_json(OUT/"release.json")["excluded_invalid_dates"])) or not outcomes.index.isin(scores.index).all():
        raise ValueError("Unpaired release")
    y = outcomes.y.to_numpy()
    scores = scores.loc[outcomes.index]
    metrics, plan = [], {}
    for key,p in scores.items():
        domain,view,name,seed = key.split("_")
        metrics.append([domain,view,name,int(seed),roc_auc_score(y,p),average_precision_score(y,p),log_loss(y,p)])
        plan.setdefault((domain,view,name),[]).append(auc_plan(y,p.to_numpy()))
    per_fit = pd.DataFrame(metrics,columns=["domain","view","model","seed","auc","ap","log_loss"])
    per_fit.to_csv(OUT/"metrics_by_seed.csv",index=False)
    per_fit.groupby(["domain","view","model"])[["auc","ap","log_loss"]].mean().to_csv(OUT/"metrics.csv")
    def contrasts(data):
        result = {}
        for view in VIEWS:
            for baseline in ["lr","lightgbm"]:
                for domain in ["source","target"]:
                    result[f"{domain}_{view}_tabicl_minus_{baseline}"] = data[(domain,view,"tabicl")] - data[(domain,view,baseline)]
                result[f"source_minus_target_{view}_advantage_over_{baseline}"] = (
                    result[f"source_{view}_tabicl_minus_{baseline}"] - result[f"target_{view}_tabicl_minus_{baseline}"])
        return result
    rng = np.random.default_rng(8120)
    boots = []
    for _ in range(100):
        w = rng.multinomial(len(y),np.full(len(y),1/len(y)),size=20)
        w = w[(w[:,y==1].sum(axis=1)>0)&(w[:,y==0].sum(axis=1)>0)]
        boots.append(pd.DataFrame(contrasts({k:np.mean([f(w) for f in fs],axis=0) for k,fs in plan.items()})))
    draws = pd.concat(boots)
    point = contrasts(per_fit.groupby(["domain","view","model"]).auc.mean())
    pd.DataFrame([{"contrast":k,"delta_auc":v,"lo":draws[k].quantile(.025),"hi":draws[k].quantile(.975),
                   "n":len(y),"events":int(y.sum())} for k,v in point.items()]).to_csv(OUT/"paired.csv",index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=["prepare","predict","release","evaluate"])
    parser.add_argument("--checkpoint",type=Path)
    args = parser.parse_args()
    if args.stage=="predict":
        if args.checkpoint is None:
            parser.error("predict needs the frozen TabICLv2 checkpoint")
        predict(args.checkpoint)
    else:
        {"prepare":prepare,"release":release,"evaluate":evaluate}[args.stage]()
