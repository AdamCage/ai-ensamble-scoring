"""Reproduce the 1,000 previously unscored Taiwan accounts without reading outcomes."""

import hashlib
import json
import sqlite3
from contextlib import closing

import numpy as np
import pandas as pd

from research.taiwan.features import RAW_COLUMNS, build_features, raw_view
from research.taiwan.prepare import ARCHIVE_HASH, DATA, OUT, ROOT, SOURCE, digest, groups, key, sheet


SIZE = 1000
SEED = 20261201
DEMOGRAPHICS = ("AGE", "EDUCATION", "MARRIAGE", "SEX")
FIELDS = (*RAW_COLUMNS, *DEMOGRAPHICS)
X_PATH = DATA / "fresh/x.csv"
MANIFEST_PATH = OUT / "fresh/cohort.json"


def _read_ids(path, column):
    table = pd.read_csv(path, usecols=[column], dtype={column: str})
    if table[column].isna().any():
        raise ValueError(f"{path}: missing exposure ID")
    return set(table[column])


def _journal(path, table):
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True, timeout=60)) as conn:
        rows = [record[0] for record in conn.execute(
            f"SELECT json_extract(payload,'$.observation_id') FROM {table}"
        )]
    if not rows or any(value is None for value in rows):
        raise ValueError(f"{table}: missing or empty applicant journal")
    return set(rows), len(rows)


def _archive_ids(path):
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return {row["observation_id"] for row in rows}, len(rows)


def _exposure():
    old_sqlite = OUT / "llm/attempts.sqlite3"
    ids_by_source = {}
    counts = {}
    for table in ("events", "deepseek_events"):
        ids, n = _journal(old_sqlite, table)
        name = f"results/taiwan/llm/attempts.sqlite3::{table}"
        ids_by_source[name] = ids
        counts[name] = {"event_rows": n, "unique_applicant_ids": len(ids)}
    for relative in ("data/taiwan/sealed/attempts.jsonl", "data/taiwan/sealed/deepseek_attempts.jsonl"):
        path = ROOT / relative
        if not path.exists():
            if relative.endswith("/attempts.jsonl"):
                raise ValueError("Missing sealed applicant journal")
            continue
        ids, n = _archive_ids(path)
        ids_by_source[relative] = ids
        counts[relative] = {"event_rows": n, "unique_applicant_ids": len(ids), "sha256": digest(path)}
    for path in sorted(DATA.glob("*smoke*x.csv")) + [OUT / "llm/sensitivity.csv"]:
        relative = path.relative_to(ROOT).as_posix()
        ids = _read_ids(path, "observation_id" if path.name == "sensitivity.csv" else "id")
        ids_by_source[relative] = ids
        counts[relative] = {"unique_applicant_ids": len(ids), "sha256": digest(path)}
    for name in ("system_only", "format_hypotheses"):
        path = OUT / name / "events.jsonl"
        records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        if any("observation_id" in row or row.get("per_applicant_calls") != 0 for row in records):
            raise ValueError(f"{name}: global ledger contains per-applicant activity")
        counts[path.relative_to(ROOT).as_posix()] = {
            "event_rows": len(records), "unique_applicant_ids": 0, "sha256": digest(path),
        }
    return set().union(*ids_by_source.values()), counts


def _write_once(path, blob):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != blob:
            raise ValueError(f"Existing cohort artifact differs: {path}")
        return
    with path.open("xb") as file:
        file.write(blob)


def _table():
    if not SOURCE.is_file() or digest(SOURCE) != ARCHIVE_HASH:
        raise ValueError("Expected the archived source snapshot locally")
    workbook = sheet()
    headers = [workbook.cell_value(1, j) for j in range(24)]
    expected = {"ID", *FIELDS}
    if len(set(headers)) != 24 or set(headers) != expected:
        raise ValueError("Source input headers 0–23 differ from the original schema")
    x = pd.DataFrame({name: workbook.col_values(j, start_rowx=2) for j, name in enumerate(headers)})
    if x.ID.isna().any() or not (x.ID % 1 == 0).all():
        raise ValueError("Invalid source ID")
    x["ID"] = x.ID.astype("int64")
    group, _ = groups(x)
    occurrence = x.groupby("ID").cumcount().astype(str)
    ids = (x.ID.astype(str) + "/" + occurrence).map(lambda value: key("observation", value))
    result = x.assign(id=ids, group=group).set_index("id", verify_integrity=True)
    return result[["group", *FIELDS]]


def build():
    freeze_path = OUT / "freeze.json"
    freeze = json.loads(freeze_path.read_text(encoding="utf-8"))
    split_path = DATA / "splits.csv"
    split_relative = split_path.relative_to(ROOT).as_posix()
    split_hash = digest(split_path)
    if freeze["files"][split_relative] != split_hash or freeze["files"].get(
        SOURCE.relative_to(ROOT).as_posix()
    ) != ARCHIVE_HASH:
        raise ValueError("Source or previous split is not bound to the previous freeze")
    old = pd.read_csv(split_path, usecols=["id", "group", "split"], dtype=str).set_index("id", verify_integrity=True)
    if set(old["split"]) != {"dev", "holdout", "external"}:
        raise ValueError("Unexpected prior splits")
    table = _table()
    pd.testing.assert_series_equal(table.loc[old.index, "group"], old["group"])
    exposed_ids, exposure = _exposure()
    if exposed_ids.difference(table.index):
        raise ValueError("Historical applicant ID cannot be mapped to the source records")
    for path, stats in exposure.items():
        if path in freeze["files"] and "sha256" in stats and freeze["files"][path] != stats["sha256"]:
            raise ValueError(f"Previous frozen exposure differs: {path}")
    prior_groups = set(old.group) | set(table.loc[sorted(exposed_ids), "group"])
    unused = table.loc[~table.index.isin(old.index)]
    if len(unused) != 4_455:
        raise ValueError("Expected the 4,455 unselected source rows")
    clean = unused.loc[~unused["group"].isin(prior_groups) & ~unused.index.isin(exposed_ids)]
    eligible = clean.loc[
        raw_view(clean).notna().all(axis=1)
        & np.isfinite(clean.loc[:, list(DEMOGRAPHICS)]).all(axis=1)
    ].copy()
    eligible["group_order"] = eligible["group"].map(lambda g: key(f"{SEED}/fresh/group", g))
    eligible["within_group_order"] = eligible.index.map(lambda i: key(f"{SEED}/fresh/row", i))
    ranked = eligible.sort_values(["group_order", "within_group_order", "group"], kind="stable")
    cohort = ranked.loc[~ranked.group.duplicated()].head(SIZE)[["group", *FIELDS]]
    if (len(cohort) != SIZE or not cohort.group.is_unique or set(cohort.group) & prior_groups
            or set(cohort.index) & (set(old.index) | exposed_ids)):
        raise ValueError("Fresh sample cannot meet the size or independence constraints")
    _write_once(X_PATH, cohort.to_csv(lineterminator="\n").encode())
    derived = build_features(cohort)
    manifest = {
        "snapshot": "2005-09 existing Taiwan issuer credit cards, April through September input history",
        "source_sha256": ARCHIVE_HASH,
        "previous_freeze_sha256": digest(freeze_path),
        "previous_splits_sha256": split_hash,
        "source_rows": len(table),
        "old_split_counts": old["split"].value_counts().to_dict(),
        "initial_unused_rows": len(unused),
        "excluded_group_or_exposure_rows": len(unused) - len(clean),
        "excluded_incomplete_rows": len(clean) - len(eligible),
        "eligible_rows": len(eligible),
        "eligible_groups": eligible.group.nunique(),
        "fresh_rows": len(cohort),
        "fresh_groups": cohort.group.nunique(),
        "previous_applicant_ids_audited": len(exposed_ids),
        "previous_applicant_ids_outside_old_splits": len(exposed_ids.difference(old.index)),
        "previous_exposure_sources": exposure,
        "seed": SEED,
        "selection": "Sort groups by prepare.key('20261201/fresh/group', group). "
                     "Use one account per group, with lowest prepare.key('20261201/fresh/row', id). "
                     "Take the first 1000 groups. This limits repetition of the same financial profile.",
        "unit": "Account snapshot. One group per account in this sample, no identified cross-market comparison.",
        "columns": ["id", "group", *FIELDS],
        "workbook_access": "Header and values in columns 0 through 23 only. No target access.",
        "canonical_financial_missing": int(raw_view(cohort).isna().to_numpy().sum()),
        "derived_missing_by_field": {name: int(n) for name, n in derived.isna().sum().items() if n},
        "derived_columns": len(derived.columns),
        "x_sha256": digest(X_PATH),
        "id_sorted_sha256": hashlib.sha256("\n".join(sorted(cohort.index)).encode()).hexdigest(),
    }
    _write_once(MANIFEST_PATH, (json.dumps(manifest, ensure_ascii=False, indent=2) + "\n").encode())
    return manifest


if __name__ == "__main__":
    result = build()
    print(json.dumps({key: value for key, value in result.items()
                      if key.endswith(("sha256", "_rows", "_groups"))}, indent=2))
