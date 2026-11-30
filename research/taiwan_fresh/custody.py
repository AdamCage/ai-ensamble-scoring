"""Bind the new design, forecasts and independent review to the released outcomes."""
import argparse
import json
from collections import Counter
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from research.taiwan.prepare import DATA, OUT, ROOT, SOURCE, digest, key, sheet
from research.taiwan.seal import write_once


STORE = OUT / "fresh"
X = DATA / "fresh/x.csv"
Y = DATA / "fresh/y.csv"
FORMS = ("probability", "binary", "ordinal5", "ordinal10")


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def stamp(path, **body):
    if path.exists():
        prior = load(path)
        if any(prior.get(k) != v for k, v in body.items()):
            raise ValueError(f"Different content at {path}")
        return prior
    data = {"utc": datetime.now(timezone.utc).isoformat(), **body}
    write_once(path, json.dumps(data, ensure_ascii=False, indent=2) + "\n")
    return data


def files(paths):
    return {p.relative_to(ROOT).as_posix(): digest(p) for p in paths}


def verify_files(path):
    manifest = load(path)
    if any(digest(ROOT / filename) != sha for filename, sha in manifest["files"].items()):
        raise ValueError(f"A file differs from {path}")
    return manifest


def register():
    if Y.exists():
        raise ValueError("New outcomes already exist")
    initial = [X, STORE/"protocol.md", STORE/"cohort.json", STORE/"catalog.json", STORE/"inputs.jsonl",
               ROOT/"research/taiwan_fresh/cohort.py", ROOT/"research/taiwan_fresh/requests.py",
               ROOT/"research/taiwan_fresh/custody.py", ROOT/"research/taiwan_fresh/evaluation.py",
               ROOT/"research/taiwan_fresh/controls.py", STORE/"controls.csv", STORE/"controls_metadata.json",
               ROOT/"schema/taiwan/fresh/card.md", SOURCE, OUT/"freeze.json", DATA/"splits.csv"]
    cohort = pd.read_csv(X, dtype={"id":str,"group":str})
    old = pd.read_csv(DATA/"splits.csv", usecols=["id","group"])
    if (len(cohort) != 1000 or not cohort.id.is_unique or not cohort.group.is_unique or
            set(cohort.id)&set(old.id) or set(cohort.group)&set(old.group) or "y" in cohort):
        raise ValueError("Invalid new cohort")
    return stamp(STORE/"registration.json", n=len(cohort), per_id_calls=4, files=files(initial))


def freeze():
    if Y.exists():
        raise ValueError("Cannot create a freeze after release")
    reg = STORE/"registration.json"
    verify_files(reg)
    review = load(STORE/"design_review.json")
    if review.get("registration_sha256") != digest(reg) or review.get("dispatch") is not True:
        raise ValueError("Missing review of the registered design")
    cohort = pd.read_csv(X).set_index("id").sort_index()
    predictions = pd.read_csv(STORE/"predictions.csv").set_index("id").sort_index()
    controls = pd.read_csv(STORE/"controls.csv").set_index("id").sort_index()
    if (not cohort.index.equals(predictions.index) or not cohort.index.equals(controls.index)
            or not cohort.group.equals(predictions.group)
            or not np.isfinite(controls[["logistic","boosting","expert","logistic_full","boosting_full"]]).all().all()):
        raise ValueError("Incomplete paired forecasts")
    events = [json.loads(line) for line in (STORE/"responses.jsonl").read_text(encoding="utf-8").splitlines()]
    if len(events) != 4*len(cohort):
        raise ValueError("Customer-format attempts are incomplete")
    for form in FORMS:
        if not (predictions[form+"_status"].eq("scored") == predictions[form].notna()).all():
            raise ValueError(f"Invalid coverage in {form}")
    artifacts = [reg, STORE/"design_review.json", STORE/"controls.csv", STORE/"controls_metadata.json",
                 STORE/"responses.jsonl", STORE/"predictions.csv", *sorted((ROOT/"research/taiwan_fresh").glob("*.py"))]
    return stamp(STORE/"freeze.json", n=len(cohort), responses=len(events), files=files(artifacts))


def release():
    manifest = STORE/"freeze.json"
    verify_files(STORE/"registration.json")
    verify_files(manifest)
    review = STORE/"release_review.json"
    if load(review).get("release") is not True or load(review).get("freeze_sha256") != digest(manifest):
        raise ValueError("Missing independent release approval")
    ids = set(pd.read_csv(X).id)
    s = sheet()
    occurrence, result = Counter(), {}
    for i in range(2, s.nrows):
        original = int(s.cell_value(i, 0))
        ident = key("observation", f"{original}/{occurrence[original]}")
        occurrence[original] += 1
        if ident in ids:
            label = s.cell_value(i, 24)
            if label not in (0, 1) or ident in result:
                raise ValueError("Invalid outcome in original workbook")
            result[ident] = int(label)
    if set(result) != ids:
        raise ValueError("Source ID mismatch")
    write_once(Y, "id,y\n" + "".join(f"{i},{result[i]}\n" for i in sorted(ids)))
    stamp(STORE/"release.json", freeze_sha256=digest(manifest), review_sha256=digest(review),
          y_sha256=digest(Y), n=len(result))


def verify():
    verify_files(STORE/"registration.json")
    verify_files(STORE/"freeze.json")
    marker = load(STORE/"release.json")
    review = load(STORE/"release_review.json")
    if (review.get("release") is not True or review.get("freeze_sha256") != digest(STORE/"freeze.json")
            or marker["freeze_sha256"] != review["freeze_sha256"] or marker["review_sha256"] != digest(STORE/"release_review.json")
            or marker["y_sha256"] != digest(Y)):
        raise ValueError("Incorrect signed release")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("register","freeze","release","verify"))
    step = parser.parse_args().step
    {"register":register, "freeze":freeze, "release":release, "verify":verify}[step]()
