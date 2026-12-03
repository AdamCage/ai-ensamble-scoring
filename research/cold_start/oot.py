"""SBA 7(a) manufacturing-to-retail transfer. Run prepare, fit, then evaluate."""
import argparse
import hashlib
import json
import urllib.request
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import expit
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from public.replay import auc_plan

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/cold-start"
OUT = ROOT / "public/cold-start/oot"
SOURCE = DATA / "sba_7a_2010_2019.csv"
URL = "https://data.sba.gov/sites/default/files/uploaded_resources/FOIA_7a_FY2010_FY2019_asof_260930.csv"
SOURCE_HASH = "39aa32b71fb5dbb4bfb178c9b3d597c92bb6903622027c2f8360d13e57d0abb2"
NUM = ["log_amount", "guarantee_share", "InitialInterestRate", "TermInMonths"]
CAT = ["FixedorVariableInterestInd", "ProcessingMethod", "RevolverStatus"]
SEEDS = list(range(7301, 7306))
GRID = [25, 50, 100, 250, 500, 1000, 2500, 5000, 10000, 20000]


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def prepare():
    DATA.mkdir(parents=True, exist_ok=True)
    if not SOURCE.exists():
        temporary = SOURCE.with_suffix(".download")
        urllib.request.urlretrieve(URL, temporary)
        if digest(temporary) != SOURCE_HASH:
            raise ValueError("Unexpected SBA download")
        temporary.replace(SOURCE)
    if digest(SOURCE) != SOURCE_HASH:
        raise ValueError("Unexpected SBA file")
    cols = ["BorrName", "BorrState", "AsOfDate", "NaicsCode", "FirstDisbursementDate", "ApprovalDate",
            "ChargeOffDate", "LoanStatus", "GrossChargeOffAmount", "GrossApproval", "SBAGuaranteedApproval",
            *NUM[2:], *CAT]
    x = pd.read_csv(SOURCE, usecols=cols, dtype={"NaicsCode": str}, low_memory=False)
    counts = {"source_rows": len(x)}
    if set(x.AsOfDate) != {"2026-09-30"}:
        raise ValueError("Mixed snapshot dates")
    t = pd.to_datetime(x.FirstDisbursementDate, errors="coerce")
    approval = pd.to_datetime(x.ApprovalDate, errors="coerce")
    sector = x.NaicsCode.str[:2]
    manufacturing = sector.isin(["31", "32", "33"])
    retail = sector.isin(["44", "45"])
    train = t.dt.year.between(2010, 2013)
    test = t.dt.year.between(2017, 2019)
    ok = (approval <= t) & ((train & (manufacturing | retail)) | (test & retail))
    x = x.loc[ok].copy()
    counts["eligible_dates_and_sector"] = len(x)
    x["split"] = np.select([manufacturing.loc[ok], train.loc[ok]], ["source", "target"], default="test")
    x["group"] = (x.BorrName.fillna("").str.upper().str.replace(r"[^A-Z0-9]", "", regex=True)
                  + "|" + x.BorrState.fillna("").str.strip().str.upper())
    x = x.loc[~(x.group.str.startswith("|") | x.group.str.endswith("|"))].copy()
    counts["with_borrower_key"] = len(x)
    x["date"] = t.loc[x.index]
    x = x.sort_values("date", kind="stable").drop_duplicates("group").copy()
    counts["distinct_borrower_keys"] = len(x)
    charge = pd.to_datetime(x.ChargeOffDate, errors="coerce")
    bad_date = (charge < x.date) | (charge.isna() & (
        x.LoanStatus.eq("CHGOFF") | x.GrossChargeOffAmount.gt(0) | x.ChargeOffDate.notna()))
    counts["invalid_event_dates_by_split"] = bad_date.groupby(x.split).sum().astype(int).to_dict()
    x = x.loc[~bad_date].copy()
    x["y"] = charge.loc[x.index].between(x.date, x.date + pd.DateOffset(months=36)).astype(int)
    x["id"] = [hashlib.sha256(f"sba/7a/260930/{i}".encode()).hexdigest()[:32] for i in x.index]
    x["log_amount"] = np.log1p(x.GrossApproval.where(x.GrossApproval.gt(0)))
    x["guarantee_share"] = (x.SBAGuaranteedApproval / x.GrossApproval.where(x.GrossApproval.gt(0)))
    x["guarantee_share"] = x.guarantee_share.where(x.guarantee_share.between(0, 1))
    for col in CAT:
        x[col] = x[col].fillna("(missing)")
    cols = ["id", "split", *NUM, *CAT]
    if not x.id.is_unique or not x.group.is_unique:
        raise ValueError("Duplicate observational unit")
    hist = x[x.split.ne("test")].sort_values("id")
    candidates = x[x.split.eq("test")].sort_values("id")
    future = candidates.head(3000)
    hist[cols + ["y"]].to_csv(DATA / "sba_train.csv", index=False)
    future[cols].to_csv(DATA / "sba_test_x.csv", index=False)
    future[["id", "y"]].to_csv(DATA / "sba_test_y.csv", index=False)
    counts.update({"train_counts": hist.split.value_counts().to_dict(), "eligible_oot": len(candidates),
                   "selected_oot": len(future), "source_sha256": SOURCE_HASH})
    for name in ["sba_train.csv", "sba_test_x.csv", "sba_test_y.csv"]:
        counts[name] = digest(DATA / name)
    write_json(OUT / "cohort.json", counts)


def model():
    num = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler())
    feats = ColumnTransformer([("numeric", num, NUM), ("categories", OneHotEncoder(handle_unknown="ignore"), CAT)])
    return make_pipeline(feats, LogisticRegression(C=1, max_iter=1000))


def fit():
    cohort = read_json(OUT / "cohort.json")
    for filename in ["sba_train.csv", "sba_test_x.csv"]:
        if digest(DATA / filename) != cohort[filename]:
            raise ValueError(filename)
    hist = pd.read_csv(DATA / "sba_train.csv")
    future = pd.read_csv(DATA / "sba_test_x.csv")
    source = hist[hist.split.eq("source")]
    target = hist[hist.split.eq("target")]
    if set(future.id) & set(hist.id) or "y" in future:
        raise ValueError("Split mismatch")
    transfer = model().fit(source, source.y)
    src_logits = transfer.decision_function(target)
    test_logits = transfer.decision_function(future)
    grid = sorted({n for n in GRID if n <= len(target)} | {len(target)})
    scores = {"source": expit(test_logits)}
    histories = []
    for seed in SEEDS:
        order = np.random.default_rng(seed).permutation(len(target))
        for n in grid:
            idx = order[:n]
            sample = target.iloc[idx]
            rate = (sample.y.sum() + 0.5) / (n + 1)
            scores[f"local_{seed}_{n}"] = (np.repeat(rate, len(future)) if sample.y.nunique() == 1
                                             else model().fit(sample, sample.y).predict_proba(future)[:, 1])
            shift = brentq(lambda a: expit(src_logits[idx] + a).mean() - rate, -60, 60)
            scores[f"shift_{seed}_{n}"] = expit(test_logits + shift)
            prefix_hash = hashlib.sha256("\n".join(sample.id).encode()).hexdigest()
            histories.append([seed, n, int(sample.y.sum()), shift, prefix_hash])
    pred = pd.DataFrame(scores, index=pd.Index(future.id, name="id"))
    pred.to_csv(OUT / "predictions.csv.gz", compression={"method":"gzip", "mtime":0}, float_format="%.12g")
    pd.DataFrame(histories, columns=["seed", "n", "events", "source_logit_shift", "ordered_id_sha256"]).to_csv(
        OUT / "fits.csv", index=False)
    write_json(OUT / "runtime.json", {"code_sha256": digest(Path(__file__)),
               "packages": {name: version(name) for name in ["numpy", "pandas", "scikit-learn", "scipy"]},
               "source_training_ids_sha256": hashlib.sha256("\n".join(source.id).encode()).hexdigest()})
    write_json(OUT / "freeze.json", {filename: digest(OUT / filename) for filename in
                                    ["predictions.csv.gz", "fits.csv", "protocol.md", "cohort.json", "runtime.json"]})


def evaluate(release):
    for name, value in read_json(OUT / "freeze.json").items():
        if digest(OUT / name) != value:
            raise ValueError("Changed frozen SBA artifact " + name)
    labels = OUT / "outcomes.csv"
    label_hash = read_json(OUT / "cohort.json")["sba_test_y.csv"]
    if release:
        candidate = DATA / "sba_test_y.csv"
        if digest(candidate) != label_hash:
            raise ValueError("Outcome checksum mismatch")
        labels.write_bytes(candidate.read_bytes())
    if digest(labels) != label_hash:
        raise ValueError("Outcome checksum mismatch")
    scores = pd.read_csv(OUT / "predictions.csv.gz", index_col="id")
    outcomes = pd.read_csv(labels, index_col="id")
    if (not scores.index.equals(outcomes.index) or not scores.index.is_unique or set(outcomes.y) != {0, 1}
            or not np.isfinite(scores).all().all() or not scores.apply(lambda p: p.between(0, 1)).all().all()):
        raise ValueError("Invalid paired data")
    y = outcomes.y.to_numpy()
    rows = []
    for col, p in scores.items():
        name, seed, n = col.split("_") if col != "source" else ("source", 0, 0)
        rows.append([name, int(n), int(seed), roc_auc_score(y, p), average_precision_score(y, p), log_loss(y, p)])
    long = pd.DataFrame(rows, columns=["model", "n", "seed", "auc", "ap", "log_loss"])
    long.groupby(["model", "n"])[["auc", "ap", "log_loss"]].mean().to_csv(OUT / "metrics.csv")
    plans = [auc_plan(y, scores[f"local_{s}_1000"].to_numpy()) for s in SEEDS]
    base = auc_plan(y, scores.source.to_numpy())
    draws = []
    rng = np.random.default_rng(7399)
    for _ in range(40):
        weights = rng.multinomial(len(y), np.full(len(y), 1 / len(y)), size=50)
        both = (weights[:, y == 1].sum(axis=1) > 0) & (weights[:, y == 0].sum(axis=1) > 0)
        weights = weights[both]
        draws.extend(np.mean([f(weights) for f in plans], axis=0) - base(weights))
    ones = np.ones(len(y))
    write_json(OUT / "paired.json", {"n_test": len(y), "events": int(y.sum()), "local_labels": 1000,
               "contrast": "local minus source ROC-AUC", "delta": float(np.mean([f(ones) for f in plans]) - base(ones)),
               "interval": np.quantile(draws, [.025, .975]).tolist(), "bootstrap_replicates": len(draws)})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["prepare", "fit", "evaluate", "replay"])
    stage = parser.parse_args().stage
    if stage == "prepare":
        prepare()
    elif stage == "fit":
        fit()
    else:
        evaluate(release=stage == "evaluate")
