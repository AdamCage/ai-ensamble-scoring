"""Register the repeated-format design and release outcomes after independent review."""

import argparse
import hashlib
import json
import math
import sqlite3
from collections import Counter
from contextlib import closing
from itertools import product

import numpy as np
import pandas as pd

from research.taiwan.prepare import ARCHIVE_HASH, DATA, OUT, ROOT, SOURCE, digest, key, sheet
from research.taiwan_fresh.custody import load, stamp, write_once


STORE = OUT / "multi"
CODE = ROOT / "research/taiwan_multi"
X = DATA / "multi/x.csv"
Y = DATA / "multi/y.csv"
REGISTRATION = STORE / "registration.json"
DESIGN_REVIEW = STORE / "design_review.json"
FREEZE = STORE / "freeze.json"
RELEASE_REVIEW = STORE / "release_review.json"
RELEASE = STORE / "release.json"
LEDGER = STORE / "ledger.sqlite3"
FORMS = ("probability", "binary", "ordinal5", "ordinal10")
REPEATS = range(1, 5)
SIZE = 1000
ATTEMPTS = SIZE * len(FORMS) * len(REPEATS)


def registered_files():
    return [X, SOURCE, DATA / "splits.csv", DATA / "fresh/x.csv", OUT / "freeze.json",
            *[OUT / "fresh" / name for name in ("registration.json", "freeze.json", "catalog.json",
                                                "dispatch_summary.json", "shap_full_booster.txt")],
            ROOT / "schema/taiwan/fresh/card.md",
            *[ROOT / "research" / name for name in ("taiwan/features.py", "taiwan/prepare.py", "evaluate.py",
                                                    "taiwan/classification_atlas.py", "taiwan_fresh/requests.py",
                                                    "llm_routerai.py")],
            *[STORE / name for name in ("cohort.json", "protocol.md", "inputs.jsonl", "prompts.json",
                                       "controls.csv", "controls_metadata.json")],
            *[CODE / name for name in ("cohort.py", "controls.py", "custody.py", "evaluation.py", "runner.py")]]


def frozen_files():
    return [REGISTRATION, DESIGN_REVIEW, LEDGER,
            *[STORE / name for name in ("responses.jsonl", "predictions.csv", "runtime.json")]]


def fingerprints(paths):
    return {path.relative_to(ROOT).as_posix(): digest(path) for path in paths}


def verify_manifest(path, artifacts):
    manifest = load(path)
    if manifest["files"] != fingerprints(artifacts):
        raise ValueError(f"Artifact fingerprints differ from {path.name}")
    if manifest["n"] != SIZE or manifest["attempts"] != ATTEMPTS:
        raise ValueError(f"Invalid registered cohort or attempt counts in {path.name}")
    return manifest


def jsonl(path):
    with path.open(encoding="utf-8") as file:
        yield from map(json.loads, file)


def cohort():
    data = pd.read_csv(X, dtype={"id": str, "group": str}).set_index("id")
    manifest = load(STORE / "cohort.json")
    if (len(data) != SIZE or not data.index.is_unique or not data.group.is_unique or "y" in data
            or not data.index.to_series().str.fullmatch(r"[0-9a-f]{32}", na=False).all()
            or not data.group.str.fullmatch(r"[0-9a-f]{32}", na=False).all()
            or digest(X) != manifest["x_sha256"]):
        raise ValueError("Invalid blind cohort")
    return data


def blind_inputs(data):
    inputs = {}
    for row in jsonl(STORE / "inputs.jsonl"):
        ident = row["id"]
        if (ident not in data.index or ident in inputs or row["group"] != data.at[ident, "group"]
                or row["user_sha256"] != hashlib.sha256(row["user_json"].encode()).hexdigest()):
            raise ValueError("Input ID, group or serialized payload differs from the blind cohort")
        inputs[ident] = row["user_sha256"]
    if set(inputs) != set(data.index):
        raise ValueError("Missing blind inputs")
    return inputs


def register():
    if Y.exists():
        raise ValueError("Outcomes already released")
    if not REGISTRATION.exists() and any((STORE / name).exists() for name in (
            "ledger.sqlite3", "responses.jsonl", "predictions.csv", "runtime.json", "freeze.json")):
        raise ValueError("Registration must precede dispatch and exported predictions")
    if digest(SOURCE) != ARCHIVE_HASH:
        raise ValueError("Expected archived UCI snapshot")
    data = cohort()
    for prior in (DATA / "splits.csv", DATA / "fresh/x.csv"):
        past = pd.read_csv(prior, usecols=["id", "group"], dtype=str)
        if set(data.index) & set(past.id) or set(data.group) & set(past.group):
            raise ValueError(f"New cohort overlaps {prior}")
    blind_inputs(data)
    controls = pd.read_csv(STORE / "controls.csv", dtype={"id": str}).set_index("id")
    columns = ["expert", "boosting", "logistic", "boosting_full", "logistic_full"]
    if (not controls.index.is_unique or set(controls.index) != set(data.index)
            or not np.isfinite(controls[columns]).all().all()):
        raise ValueError("Incomplete blind control forecasts")
    return stamp(REGISTRATION, n=SIZE, attempts=ATTEMPTS, files=fingerprints(registered_files()))


def verify_design():
    registration = verify_manifest(REGISTRATION, registered_files())
    review = load(DESIGN_REVIEW)
    if review.get("dispatch_allowed") is not True or review.get("registration_sha256") != digest(REGISTRATION):
        raise ValueError("Missing independent approval of this version of the registration")
    return registration


def valid_score(form, value):
    if type(value) not in (int, float) or not math.isfinite(value):
        return False
    if form == "probability":
        return 0 <= value <= 1
    if form == "binary":
        return value in (0, 1)
    return value == int(value) and 1 <= value <= (5 if form == "ordinal5" else 10)


def validate_forecasts(data):
    inputs = blind_inputs(data)
    combinations = list(product(FORMS, REPEATS))
    expected = {(ident, form, repeat) for ident in inputs for form, repeat in combinations}
    events = {}
    for row in jsonl(STORE / "responses.jsonl"):
        token = (row["id"], row["variant"], row["repeat"])
        status, value = row["status"], row["value"]
        if (token not in expected or token in events or row["user_sha256"] != inputs[row["id"]]
                or not isinstance(status, str) or status in ("", "reserved", "pending", "unattempted")
                or not row["terminal_utc"]):
            raise ValueError("Invalid or duplicated terminal response")
        if (status == "scored" and not valid_score(row["variant"], value)) or (status != "scored" and value is not None):
            raise ValueError("Response status and native score do not match")
        events[token] = row
    if events.keys() != expected:
        raise ValueError("All 16,000 registered attempts must have a terminal response")

    prediction = pd.read_csv(STORE / "predictions.csv", dtype={"id": str}).set_index("id")
    columns = [name for form, repeat in combinations
               for name in (f"{form}_r{repeat}", f"{form}_r{repeat}_status")]
    if not prediction.index.is_unique or set(prediction.index) != set(inputs) or set(prediction.columns) != set(columns):
        raise ValueError("Invalid paired prediction table")
    for (ident, form, repeat), row in events.items():
        column = f"{form}_r{repeat}"
        value = prediction.at[ident, column]
        if (prediction.at[ident, f"{column}_status"] != row["status"]
                or (row["value"] is None and not pd.isna(value))
                or (row["value"] is not None and not math.isclose(value, row["value"], abs_tol=1e-15, rel_tol=0))):
            raise ValueError("Prediction differs from terminal response")

    if LEDGER.with_name(f"{LEDGER.name}-wal").is_file() and LEDGER.with_name(f"{LEDGER.name}-wal").stat().st_size:
        raise ValueError("Close the scoring ledger and checkpoint SQLite before freezing")
    with closing(sqlite3.connect(LEDGER.as_uri() + "?mode=ro", uri=True)) as db:
        found = set()
        for ident, form, repeat, request, result in db.execute("SELECT id, variant, repeat, request, result FROM attempts"):
            token = (ident, form, repeat)
            if token not in events or token in found or result is None:
                raise ValueError("Unexpected, duplicated or unfinished ledger attempt")
            expected_row = {**json.loads(request), **json.loads(result)}
            if any(field not in events[token] or events[token][field] != value for field, value in expected_row.items()):
                raise ValueError("Terminal export differs from the scoring ledger")
            found.add(token)
    if found != expected:
        raise ValueError("Scoring ledger does not cover the frozen experiment")

    counts = Counter(row["status"] for row in events.values())
    runtime = load(STORE / "runtime.json")
    if (runtime["attempted"], runtime["terminal"], runtime["scored"]) != (ATTEMPTS, ATTEMPTS, counts["scored"]):
        raise ValueError("Runtime totals differ from the terminal attempt records")
    return dict(counts)


def freeze():
    verify_design()
    if FREEZE.exists():
        return verify_manifest(FREEZE, frozen_files())
    if Y.exists():
        raise ValueError("Outcomes already released")
    before = fingerprints(frozen_files())
    counts = validate_forecasts(cohort())
    if fingerprints(frozen_files()) != before:
        raise ValueError("An export or the ledger changed during validation")
    return stamp(FREEZE, n=SIZE, attempts=ATTEMPTS, responses=ATTEMPTS, statuses=counts, files=before)


def verify_release_review():
    verify_design()
    verify_manifest(FREEZE, frozen_files())
    review = load(RELEASE_REVIEW)
    if review.get("release") is not True or review.get("freeze_sha256") != digest(FREEZE):
        raise ValueError("Missing independent release approval of this version of the freeze")
    return review


def release():
    review = verify_release_review()
    ids = set(cohort().index)
    table = sheet()
    occurrences, outcomes = Counter(), {}
    for row in range(2, table.nrows):
        original = int(table.cell_value(row, 0))
        ident = key("observation", f"{original}/{occurrences[original]}")
        occurrences[original] += 1
        if ident in ids:
            label = table.cell_value(row, 24)
            if label not in (0, 1) or ident in outcomes:
                raise ValueError("Unexpected outcome in the archived workbook")
            outcomes[ident] = int(label)
    if outcomes.keys() != ids:
        raise ValueError("Source outcome IDs differ from the registered blind cohort")
    write_once(Y, "id,y\n" + "".join(f"{ident},{outcomes[ident]}\n" for ident in sorted(ids)))
    return stamp(RELEASE, freeze_sha256=review["freeze_sha256"], review_sha256=digest(RELEASE_REVIEW),
                 y_sha256=digest(Y), n=SIZE)


def verify():
    review = verify_release_review()
    marker = load(RELEASE)
    if (marker.get("freeze_sha256") != review["freeze_sha256"]
            or marker.get("review_sha256") != digest(RELEASE_REVIEW)
            or marker.get("y_sha256") != digest(Y) or marker.get("n") != SIZE):
        raise ValueError("Outcome release differs from the signed snapshot")
    return marker


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = {"register": register, "freeze": freeze, "release": release, "verify": verify}
    parser.add_argument("step", choices=commands)
    commands[parser.parse_args().step]()
