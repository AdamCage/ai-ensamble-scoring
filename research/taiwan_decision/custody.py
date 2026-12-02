"""Issue the two outcome files independently, after verifying the corresponding freeze."""
import argparse
import json
import sqlite3
from collections import Counter
from contextlib import closing

import numpy as np
import pandas as pd
from research.taiwan.prepare import DATA, ROOT, digest, key, sheet
from research.taiwan_fresh.cohort import _write_once
from research.taiwan_fresh.requests import stamp
from .cohort import CODE, REG, STORE, X, verify
from .contract import ROUTES


def hashes(paths):
    return {p.relative_to(ROOT).as_posix():digest(p) for p in paths}


def validate_hashes(marker):
    items = json.loads(marker.read_bytes())["files"]
    if hashes([ROOT / p for p in items]) != items:
        raise ValueError(f"Fingerprint mismatch in {marker.name}")


def mark(path, values):
    if path.exists():
        existing = json.loads(path.read_bytes())
        if any(existing[k] != v for k,v in values.items()):
            raise ValueError(f"Changed evidence for {path.name}")
        return existing
    result = {"utc":stamp(), **values}
    _write_once(path, (json.dumps(result,indent=2)+"\n").encode())
    return result


def verify_scores():
    from .remote import DB, LIMIT, PRIOR
    verify()
    scored = pd.read_csv(X, usecols=["id","split"])
    splits = scored.set_index("id").split
    remote = pd.read_csv(STORE/"remote.csv")
    local = pd.read_csv(STORE/"local.csv")
    expected = {(i,m) for i in splits.index for m in ROUTES}
    if set(zip(remote.id,remote.model))!=expected or len(remote)!=len(expected):
        raise ValueError("Unfinished remote slots")
    if set(local.id)!=set(splits.index) or len(local)!=len(splits) or set(local.model)!={"tdecision"}:
        raise ValueError("Unfinished local score file")
    if not remote.split.equals(remote.id.map(splits).rename("split")):
        raise ValueError("Split mismatch")
    for records in (local, remote):
        ok = records.status.isin(["ok","scored"])
        if (ok != records.score.notna()).any() or not records.loc[ok,"score"].between(0,1).all():
            raise ValueError("Invalid probability or status")
    indexed = remote.set_index(["id","model"])
    with closing(sqlite3.connect(DB.resolve().as_uri()+"?mode=ro",uri=True)) as db:
        rows = db.execute("SELECT id,model,split,exposure,response FROM slots").fetchall()
    smoke = {}
    for ident,m,split,held,blob in rows:
        if not blob:
            raise ValueError("Unsettled POST")
        rec = json.loads(blob)
        if split=="synthetic":
            smoke[m] = rec["reply"]["model"]
            continue
        row = indexed.loc[(ident,m)]
        if ((rec["score"] is None and pd.notna(row.score)) or
                (rec["score"] is not None and not np.isclose(row.score,rec["score"],atol=1e-14,rtol=0)) or
                row.status!=rec["status"] or held!=round(1e6*row.upper_rub)):
            raise ValueError("Archived reply differs from export")
    if set(smoke)!=set(ROUTES) or len(rows)!=len(expected)+4:
        raise ValueError("Unexpected number of metered attempts")
    for m, group in remote.loc[remote.status.eq("scored")].groupby("model"):
        if set(group.returned_model)!={smoke[m]}:
            raise ValueError("Different model snapshot in scored replies")
        if any(v.lower()!=ROUTES[m][1] for v in group.provider.dropna()):
            raise ValueError("Different provider in scored replies")
    local_events = [json.loads(l) for l in (STORE/"local_responses.jsonl").read_bytes().splitlines()]
    lr = local.set_index("id")
    if len(local_events)!=len(lr) or {r["id"] for r in local_events}!=set(lr.index):
        raise ValueError("Local journal does not match the input cards")
    for r in local_events:
        actual=lr.loc[r["id"]]
        if r["status"]!=actual.status or (pd.notna(actual.score) and
                not np.isclose(r["response"]["answers"]["default_next_month"]["noul"],actual.score,atol=1e-14,rtol=0)):
            raise ValueError("Local adapter reply does not match score")
    exposure = sum(r[3] for r in rows)
    if PRIOR+exposure>LIMIT: raise ValueError("Project ceiling exceeded")
    return {"api_attempts":len(expected),"synthetic_attempts":len(smoke),"upper_micro_rub":exposure,
            "project_upper_micro_rub":PRIOR+exposure,"snapshots":smoke}


def register_methods():
    if (DATA/"decision/calibration_y.csv").exists() and not (STORE/"methods_freeze.json").exists():
        raise ValueError("Cannot retrospectively register analysis after label access")
    verify()
    paths = [REG, STORE/"controls.csv", STORE/"controls_metadata.json", STORE/"design_review.json",
             STORE/"remote_pacing_change.json", STORE/"remote_tariffs.json", STORE/"remote_smoke.csv"]
    paths.extend(CODE/n for n in ["analysis.py","controls.py","contract.py","protocol.md","local.py",
                                  "local_run.py","remote.py","custody.py"])
    return mark(STORE/"methods_freeze.json",{
        "files":hashes(paths),
        "ranking":"All test cards using expert fallback. Primary T-Decision minus DeepSeek AUC. "
                  "Sensitivity directly paired valid replies, irrespective of the other three routes.",
        "calibration":"Primary T-Decision monotone minus raw log loss on own valid train/test, "
                      "1000 available calibration labels. Common-valid history and test are secondary.",
        "unversioned_reply":"Drex may expose only its catalog alias. Retain dated responses and "
                            "confirm the unique listed endpoint, mark absent per-call routing evidence.",
    })


def freeze_raw():
    validate_hashes(STORE/"methods_freeze.json")
    stats=verify_scores()
    artifacts = [REG,X,STORE/"methods_freeze.json",*[STORE / n for n in [
        "remote_smoke.csv","remote.csv","remote_tariffs.json","remote_pacing_change.json",
        "controls.csv","controls_metadata.json","local.csv","local_runtime.json",
        "local_responses.jsonl","local_smoke.jsonl","remote.sqlite3","design_review.json"]]]
    artifacts.extend(CODE / n for n in ["protocol.md","analysis.py","cohort.py","contract.py","local.py","local_run.py",
                                        "remote.py","controls.py","custody.py"])
    return mark(STORE/"score_freeze.json",{"files":hashes(artifacts),**stats})


def issue(which):
    freeze = STORE/"score_freeze.json"
    validate_hashes(freeze)
    if which=="test":
        freeze = STORE/"test_freeze.json"
        validate_hashes(freeze)
        review = json.loads((STORE/"pre_release_review.json").read_bytes())
        if review.get("release") is not True or review.get("freeze_sha256")!=digest(freeze):
            raise ValueError("Reviewer has not approved this frozen test forecast")
    x = pd.read_csv(X,usecols=["id","split"])
    ids = set(x.loc[x.split==which, "id"])
    if len(ids)!=1000:
        raise ValueError("Unexpected cohort size")
    workbook=sheet()
    seen, out = Counter(), {}
    for r in range(2, workbook.nrows):
        original=int(workbook.cell_value(r,0))
        i=key("observation",f"{original}/{seen[original]}")
        seen[original]+=1
        if i in ids:
            y=workbook.cell_value(r,24)
            if y not in (0,1) or i in out: raise ValueError("Invalid label")
            out[i]=int(y)
    if set(out)!=ids: raise ValueError("Missing labels")
    target=DATA/"decision"/f"{which}_y.csv"
    _write_once(target,("id,y\n"+"".join(f"{i},{out[i]}\n" for i in sorted(ids))).encode())
    return mark(STORE/f"{which}_release.json",{"freeze_sha256":digest(freeze),"files":hashes([target])})


def freeze_test():
    validate_hashes(STORE/"score_freeze.json")
    validate_hashes(STORE/"calibration_release.json")
    paths = [STORE/n for n in ["score_freeze.json","calibration_release.json","calibration_coefficients.csv",
                                "calibrated_scores.csv","calibration_manifest.json"]]
    cal = json.loads(paths[-1].read_bytes())
    for name, fingerprint in cal["sha256"].items():
        if digest(ROOT / name)!=fingerprint: raise ValueError("Changed calibration input")
    return mark(STORE/"test_freeze.json",{"files":hashes(paths)})


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("phase",choices=["lock-methods","freeze-raw","release-calibration","freeze-test","release-test"])
    phase=parser.parse_args().phase
    result={"lock-methods":register_methods, "freeze-raw":freeze_raw, "release-calibration":lambda:issue("calibration"),
            "freeze-test":freeze_test,"release-test":lambda:issue("test")}[phase]()
    print(phase,result["utc"])

