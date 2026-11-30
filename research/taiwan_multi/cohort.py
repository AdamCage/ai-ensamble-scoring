"""Draw a third independent set of cards from unused UCI Taiwan financial groups."""

import hashlib
import json
import sqlite3
from contextlib import closing

import numpy as np
import pandas as pd

from research.taiwan.features import build_features, raw_view
from research.taiwan.prepare import ARCHIVE_HASH, DATA, OUT, ROOT, SOURCE, digest, key
from research.taiwan_fresh.cohort import DEMOGRAPHICS, FIELDS, _exposure, _table, _write_once


SIZE = 1000
SEED = 2026120102
X_PATH = DATA / "multi/x.csv"
MANIFEST_PATH = OUT / "multi/cohort.json"


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _binding(manifest, path):
    relative = path.relative_to(ROOT).as_posix()
    fingerprint = digest(path)
    if _read(manifest)["files"].get(relative) != fingerprint:
        raise ValueError(f"{relative} differs from its previous manifest")
    return fingerprint


def _fresh_exposure():
    store = OUT / "fresh"
    responses = store / "responses.jsonl"
    fingerprint = _binding(store / "freeze.json", responses)
    with responses.open(encoding="utf-8") as file:
        released = [(row["id"], row["variant"]) for row in map(json.loads, (line for line in file if line.strip()))]
    journal = store / "attempts.sqlite3"
    with closing(sqlite3.connect(journal.resolve().as_uri() + "?mode=ro", uri=True, timeout=60)) as conn:
        attempted = conn.execute("SELECT id, variant FROM attempts").fetchall()
    if len(released) != len(set(released)) or not set(released).issubset(attempted):
        raise ValueError("The previous fresh responses do not match their attempt journal")
    ids = {account for account, _ in attempted} | {account for account, _ in released}
    return ids, {"responses": len(released), "attempts": len(attempted), "ids": len(ids),
                 "responses_sha256": fingerprint}


def build():
    old_freeze = OUT / "freeze.json"
    fresh_registration = OUT / "fresh/registration.json"
    fresh_freeze = OUT / "fresh/freeze.json"
    split = DATA / "splits.csv"
    fresh = DATA / "fresh/x.csv"
    source_hash = _binding(old_freeze, SOURCE)
    if source_hash != ARCHIVE_HASH:
        raise ValueError("Expected the original archived UCI snapshot")
    split_hash = _binding(old_freeze, split)
    prior_fresh_hash = _binding(fresh_registration, fresh)
    _binding(fresh_freeze, fresh_registration)
    original = pd.read_csv(split, usecols=["id", "group", "split"], dtype=str).set_index("id")
    followup = pd.read_csv(fresh, usecols=["id", "group"], dtype=str).set_index("id")
    if (not original.index.is_unique or not followup.index.is_unique
            or set(original.index) & set(followup.index) or set(original.group) & set(followup.group)):
        raise ValueError("Previous cohorts overlap")
    table = _table()
    for prior in (original, followup):
        pd.testing.assert_series_equal(table.loc[prior.index, "group"], prior.group)
    original_ids, original_operations = _exposure()
    fresh_ids, fresh_operations = _fresh_exposure()
    exposures = original_ids | fresh_ids
    if exposures - set(table.index):
        raise ValueError("A prior journal ID cannot be mapped to the source records")
    past_ids = set(original.index) | set(followup.index) | exposures
    past_groups = set(table.loc[sorted(past_ids), "group"])
    unused = table.loc[~table.index.isin(original.index) & ~table.index.isin(followup.index)]
    clean = unused.loc[~unused.index.isin(exposures) & ~unused.group.isin(past_groups)]
    complete = raw_view(clean).notna().all(axis=1) & np.isfinite(clean[list(DEMOGRAPHICS)]).all(axis=1)
    eligible = clean.loc[complete].copy()
    eligible["group_order"] = eligible.group.map(lambda g: key(f"{SEED}/multi/group", g))
    eligible["row_order"] = eligible.index.map(lambda i: key(f"{SEED}/multi/row", i))
    ordered = eligible.sort_values(["group_order", "row_order", "group"], kind="stable")
    cohort = ordered.loc[~ordered.group.duplicated()].head(SIZE)[["group", *FIELDS]]
    if (len(cohort) != SIZE or not cohort.group.is_unique or not cohort.index.is_unique
            or set(cohort.group) & past_groups or set(cohort.index) & past_ids):
        raise ValueError("New cohort cannot satisfy size or independence constraints")
    if (len(cohort.columns) - 1 + len(build_features(cohort).columns)) != 84:
        raise ValueError("Unexpected factual-card width")
    _write_once(X_PATH, cohort.to_csv(lineterminator="\n").encode())
    derived_missing = build_features(cohort).isna().sum()
    manifest = {
        "snapshot": "Existing Taiwan issuer cards, September 2005 snapshot, April–September history",
        "source_sha256": source_hash,
        "previous_freeze_sha256": digest(old_freeze),
        "previous_splits_sha256": split_hash,
        "previous_fresh_x_sha256": prior_fresh_hash,
        "previous_fresh_freeze_sha256": digest(fresh_freeze),
        "previous_counts": {**original["split"].value_counts().to_dict(), "fresh": len(followup)},
        "source_rows": len(table),
        "unused_rows_before_group_and_journal_filter": len(unused),
        "group_or_journal_excluded_rows": len(unused) - len(clean),
        "incomplete_rows_excluded": len(clean) - len(eligible),
        "eligible_rows": len(eligible),
        "eligible_groups": eligible.group.nunique(),
        "selected_rows": len(cohort),
        "selected_groups": cohort.group.nunique(),
        "prior_exposed_ids": len(exposures),
        "prior_applicant_ids_outside_previous_cohorts": len(exposures - set(original.index) - set(followup.index)),
        "prior_exposure_sources": {**original_operations, "fresh_attempts": fresh_operations},
        "seed": SEED,
        "selection_rule": "Sort groups by prepare.key('2026120102/multi/group', group). "
                          "Choose the smallest prepare.key('2026120102/multi/row', id) in each group. Take the first 1000.",
        "columns": ["id", "group", *FIELDS],
        "payload_fields": "23 observed fields plus the same 61 deterministic financial derivations",
        "undefined_derived_counts": {name: int(n) for name, n in derived_missing.items() if n},
        "schema_reference": "schema/taiwan/fresh/card.md",
        "workbook_access": "Header and values in columns 0–23 only. No target access.",
        "x_sha256": digest(X_PATH),
        "id_sorted_sha256": hashlib.sha256("\n".join(sorted(cohort.index)).encode()).hexdigest(),
    }
    _write_once(MANIFEST_PATH, (json.dumps(manifest, ensure_ascii=False, indent=2) + "\n").encode())
    return manifest


if __name__ == "__main__":
    print(json.dumps({k: v for k, v in build().items() if k.endswith(("sha256", "_rows", "_groups"))}, indent=2))
