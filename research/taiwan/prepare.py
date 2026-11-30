"""Reproduce the Taiwan source schema, label-blind cohorts and development table."""
import hashlib
import json
import zipfile
from pathlib import Path

import pandas as pd
import requests
import xlrd

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/taiwan"
SCHEMA = ROOT / "schema/taiwan"
OUT = ROOT / "results/taiwan"
SOURCE = DATA / "source/uci_350.zip"
ARCHIVE_HASH = "56c885f84457f6680f8438f02bfcdac9579323d8a94465ee5f26e32baa727602"
URL = "https://archive.ics.uci.edu/static/public/350/default+of+credit+card+clients.zip"
API = "https://archive.ics.uci.edu/api/dataset?id=350"
SEED = 20261130
DEMOGRAPHICS = ["SEX", "EDUCATION", "MARRIAGE", "AGE"]
STATUSES = ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]
MONTHS = ["2005-09", "2005-08", "2005-07", "2005-06", "2005-05", "2005-04"]
RAW = ["LIMIT_BAL", *STATUSES, *[f"BILL_AMT{i}" for i in range(1,7)], *[f"PAY_AMT{i}" for i in range(1,7)]]
TARGET = "default payment next month"


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def key(domain, value):
    return hashlib.sha256(f"uci350/{domain}/{value}".encode()).hexdigest()[:32]


def sheet():
    if not SOURCE.exists():
        response = requests.get(URL, timeout=90)
        response.raise_for_status()
        if hashlib.sha256(response.content).hexdigest() != ARCHIVE_HASH:
            raise ValueError("Unexpected UCI source snapshot")
        SOURCE.parent.mkdir(parents=True, exist_ok=True)
        SOURCE.write_bytes(response.content)
    if digest(SOURCE) != ARCHIVE_HASH:
        raise ValueError("Archive differs from the frozen source")
    with zipfile.ZipFile(SOURCE) as archive:
        book = xlrd.open_workbook(file_contents=archive.read("default of credit card clients.xls"), on_demand=True)
    return book.sheet_by_name("Data")


def groups(features):
    """Keep repeated customer IDs and identical financial profiles together."""
    roots = list(range(len(features)))

    def find(i):
        while roots[i] != i:
            roots[i] = roots[roots[i]]
            i = roots[i]
        return i

    profiles = pd.util.hash_pandas_object(features[RAW], index=False)
    for column in (features.ID, profiles):
        first = {}
        for i, value in enumerate(column):
            previous = first.setdefault(value, i)
            roots[find(i)] = find(previous)
    return pd.Series([key("group", find(i)) for i in range(len(roots))]), profiles


def prepare():
    s = sheet()
    headers = s.row_values(1)
    expected = ["ID", "LIMIT_BAL", *DEMOGRAPHICS, *RAW[1:], TARGET]
    if headers != expected:
        raise ValueError("Workbook no longer matches UCI dictionary")
    SCHEMA.mkdir(parents=True, exist_ok=True)
    meta = SCHEMA / "uci_350.json"
    if not meta.exists():
        r = requests.get(API, timeout=40)
        r.raise_for_status()
        meta.write_text(json.dumps(r.json(), ensure_ascii=False, indent=2), encoding="utf-8")
    variables = json.loads(meta.read_text(encoding="utf-8"))["data"]["variables"]
    if len(variables) != len(headers):
        raise ValueError("Incomplete UCI variable table")
    dictionary = []
    for j, (h, entry) in enumerate(zip(headers, variables, strict=True)):
        if entry["name"] != (s.cell_value(0, j) or "ID") or (j and entry["description"] != h):
            raise ValueError(f"UCI metadata and Workbook differ at {h}")
        month = MONTHS[(j - 6) % 6] if 6 <= j < 24 else ""
        unit = "NTD" if h in {"LIMIT_BAL", *RAW[7:]} else ("status code" if h in STATUSES else ("years" if h=="AGE" else ""))
        dictionary.append(dict(uci_name=entry["name"],physical_column=h,uci_role=entry["role"],
                               uci_type=entry["type"],unit=unit,month=month,used_as_input=h in RAW))
    pd.DataFrame(dictionary).to_csv(SCHEMA / "physical_schema.csv", index=False)
    # Read features and IDs only. xlrd is inside the custodial process; no labels leave it during partitioning.
    x = pd.DataFrame({name: s.col_values(j, 2) for j, name in enumerate(headers[:-1])})
    if x.ID.isna().any() or not (x.ID % 1 == 0).all():
        raise ValueError("Invalid source ID")
    x.ID = x.ID.astype("int64")
    group, profile = groups(x)
    occurrence = x.groupby("ID").cumcount().astype(str)
    ids = (x.ID.astype(str) + "/" + occurrence).map(lambda value: key("observation", value))
    manifest = pd.DataFrame({"id": ids, "group": group})
    bucket = group.map(lambda g: int(key(f"{SEED}/partition",g),16) % 10)
    manifest["order"] = ids.map(lambda v: key(f"{SEED}/draw",v))
    training = manifest.loc[bucket >= 2].copy()
    training["split"] = "dev"
    training["fold"] = training.group.map(lambda g: int(key(f"{SEED}/fold",g),16) % 5)
    parts = [training]
    for b,n,name in [(0,1000,"holdout"),(1,500,"external")]:
        part = manifest.loc[bucket.eq(b)].sort_values("order").head(n).copy()
        if len(part) != n:
            raise ValueError("Insufficient independent evaluation pool")
        part["split"], part["fold"] = name, -1
        parts.append(part)
    selected = pd.concat(parts).sort_values("order").drop(columns="order")
    if not selected.id.is_unique or selected.groupby("group").split.nunique().max()!=1 or training.groupby("group").fold.nunique().max()!=1:
        raise ValueError("Overlapping observations, groups or folds")
    DATA.mkdir(parents=True,exist_ok=True)
    OUT.mkdir(parents=True,exist_ok=True)
    selected.to_csv(DATA/"splits.csv",index=False)
    field_stats = []
    for name in headers[:-1]:
        vals = x[name]
        field_stats.append({"field":name,"n":len(x),"missing":int(vals.isna().sum()),"distinct":vals.nunique(),
                            "min":vals.min(),"max":vals.max(),"negative":int(vals.lt(0).sum()),"zero":int(vals.eq(0).sum())})
    pd.DataFrame(field_stats).to_csv(SCHEMA/"observed_domains.csv",index=False)
    for name in ("holdout","external","dev"):
        part = selected[selected.split.eq(name)]
        table = part[["id","group","fold"]].join(x[RAW])
        if name == "dev":
            # Access only development outcomes, never inspect a reserved row's Y.
            table["y"] = [int(s.cell_value(i+2,24)) for i in part.index]
            table.head(12).drop(columns="y").to_csv(DATA/"smoke_x.csv",index=False)
        table.to_csv(DATA / ("dev.csv" if name=="dev" else f"{name}_x.csv"),index=False)
    counts = {h:{str(int(k)):int(v) for k,v in x[h].value_counts().sort_index().items()} for h in [*STATUSES,*DEMOGRAPHICS[:3]]}
    out = {"source_url": URL,"doi":"10.24432/C55S3H","author":"I-Cheng Yeh","license":"CC BY 4.0",
           "seed":SEED,"source_sha256":digest(SOURCE),"schema_sha256":digest(meta),"n":len(x),"unique_ids":x.ID.nunique(),
           "rows_with_repeated_id":int(x.ID.duplicated(keep=False).sum()),"unique_financial_profiles":int(profile.nunique()),
           "rows_in_duplicate_financial_profiles":int(profile.duplicated(keep=False).sum()),
           "duplicate_full_non_id_profiles_excess":int(x.drop(columns="ID").duplicated().sum()),"unique_groups":group.nunique(),
           "largest_group":int(group.value_counts().max()),"split_counts":selected.split.value_counts().to_dict(),
           "unselected_n":len(x)-len(selected),"observed_codes":counts,"files":{
               p:digest(DATA/p) for p in ["splits.csv","smoke_x.csv","holdout_x.csv","external_x.csv","dev.csv"]}}
    (OUT/"input_manifest.json").write_text(json.dumps(out,indent=2,default=int)+"\n",encoding="utf-8")
    print({k:out[k] for k in ("n","unique_ids","unique_financial_profiles","rows_in_duplicate_financial_profiles","split_counts")})


if __name__=="__main__":
    prepare()
