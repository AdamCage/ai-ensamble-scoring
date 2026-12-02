"""Blindly select new groups; tie the input, contract and prior journals to a manifest."""
import json
import sqlite3
from contextlib import closing
from pathlib import Path

import numpy as np
import pandas as pd
from research.llm import canonical
from research.taiwan.llm import observations, FEATURE_COLUMNS, RAW_COLUMNS
from research.taiwan.prepare import DATA, OUT, ROOT, SOURCE, digest, key
from research.taiwan_fresh.cohort import DEMOGRAPHICS, _table, _write_once, _exposure
from research.taiwan_multi.cohort import _binding, _fresh_exposure

STORE = OUT / "decision"
X = DATA / "decision/x.csv"
CARDS = STORE / "cards.jsonl"
REG = STORE / "registration.json"
CODE = ROOT / "research/taiwan_decision"


def register():
    all_x = _table()
    old_ids, original = _exposure()
    fresh_ids, fresh = _fresh_exposure()
    prior = [DATA / name for name in ["splits.csv", "fresh/x.csv", "multi/x.csv"]]
    blocked = set(old_ids) | fresh_ids
    for path in prior:
        _binding(OUT / "multi/registration.json", path)
        tab = pd.read_csv(path, usecols=["id", "group"]).set_index("id")
        pd.testing.assert_series_equal(all_x.loc[tab.index, "group"], tab.group)
        blocked.update(tab.index)
    db = OUT / "multi/ledger.sqlite3"
    with closing(sqlite3.connect(db.resolve().as_uri() + "?mode=ro", uri=True)) as conn:
        multi = dict(conn.execute("SELECT id, count(*) FROM attempts GROUP BY id"))
    if len(multi) != 1000 or set(multi.values()) != {16} or set(multi) != set(tab.index):
        raise ValueError("Previous 4x4 attempt ID set changed")
    blocked.update(multi)
    used_groups = all_x.loc[sorted(blocked), "group"]
    clean = all_x[~all_x.group.isin(used_groups) & np.isfinite(all_x.drop(columns="group")).all(axis=1)].copy()
    clean["row_order"] = [key("decision-20261202/row", i) for i in clean.index]
    clean["group_order"] = clean.group.map(lambda g: key("decision-20261202/group", g))
    ordered = clean.sort_values(["group_order", "row_order"]).drop_duplicates("group")
    x = ordered.iloc[:2000].drop(columns=["group_order","row_order"]).copy()
    if len(x) != 2000 or not x.group.is_unique:
        raise ValueError("Insufficient unused groups")
    x.insert(1, "split", ["calibration"] * 1000 + ["test"] * 1000)
    _write_once(X, x.to_csv(lineterminator="\n").encode())
    rows = []
    for record in observations(X):
        i = record["id"]
        facts = record["fields"]
        raw = {f:facts[f] for f in RAW_COLUMNS}
        raw.update({f:int(x.at[i, f]) for f in DEMOGRAPHICS})
        state = canonical({"raw":raw,"derived":{f:facts[f] for f in FEATURE_COLUMNS}})
        rows.append({"id":i, "group":x.at[i, "group"], "split":x.at[i, "split"], "state":state})
    _write_once(CARDS, "".join(canonical(r)+"\n" for r in rows).encode())
    paths = [*prior, SOURCE, X, CARDS, CODE/"contract.py", CODE/"protocol.md", Path(__file__).resolve()]
    paths += [ROOT / n for n in ["research/taiwan/features.py","research/taiwan/llm.py",
                                  "research/taiwan_multi/runner.py","research/taiwan_fresh/requests.py"]]
    manifest = {"eligible_groups": len(ordered), "split":x.split.value_counts().to_dict(),
                "previous_journals":{"multi":sum(multi.values()), "fresh":fresh, "original":original},
                "files":{p.relative_to(ROOT).as_posix():digest(p) for p in paths}}
    _write_once(REG, json.dumps(manifest, indent=2).encode())
    return manifest


def verify():
    manifest = json.loads(REG.read_bytes())
    for name, fingerprint in manifest["files"].items():
        if digest(ROOT / name) != fingerprint:
            raise ValueError(f"Changed registered input: {name}")
    return manifest


if __name__ == "__main__":
    print(register()["split"])

