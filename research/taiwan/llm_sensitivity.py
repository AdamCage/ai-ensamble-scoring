"""Replay a label-blind PAY_0 intervention and exact JSON repeat on dev accounts."""

import argparse
import csv
import io
import sqlite3
import statistics
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from research.llm import MODELS, canonical, read_events

from . import llm_ollama as ollama
from .llm import OPTIONS, RAW_COLUMNS, VERSION, has_minimum_evidence, observations, render, validate

PREFIX = "sensitivity/"


def select(dev, events):
    frame = pd.read_csv(dev, usecols=["id", "group", *RAW_COLUMNS], dtype={"id": "string", "group": "string"})
    other_ids = {row["observation_id"] for row in events if not row["variant"].startswith(PREFIX)}
    blocked_groups = set(frame.iloc[:28]["group"]) | set(frame.loc[frame.id.isin(other_ids), "group"])
    eligible = frame.loc[~frame.group.isin(blocked_groups) & frame.group.notna() & frame.PAY_0.isin([-1, 0])]
    groups_used = set()
    chosen = []
    for baseline_status in (-1, 0):
        subset = eligible.loc[eligible.PAY_0.eq(baseline_status)].sort_values("id", kind="stable")
        subset = subset.loc[~subset.group.isin(groups_used)].drop_duplicates("group").head(6)
        if len(subset) != 6:
            raise ValueError(f"Fewer than six distinct unused dev groups with PAY_0={baseline_status}")
        groups_used.update(subset.group)
        chosen.append(subset)
    sample = pd.concat(chosen).sort_values("id", kind="stable")
    modified = sample.assign(PAY_0=2)
    baseline = list(observations(io.StringIO(sample.to_csv(index=False))))
    changed = list(observations(io.StringIO(modified.to_csv(index=False))))
    return list(zip(baseline, changed, sample.group, strict=True))


def plan(cohort):
    repeat = {original["id"]: tuple(MODELS)[index % len(MODELS)] for index, (original, _, _) in enumerate(cohort)}
    for model in MODELS:
        for baseline, counterfactual, group in cohort:
            if not all(has_minimum_evidence(record["fields"]) for record in (baseline, counterfactual)):
                raise ValueError("Selected dev record fails the frozen completeness gate")
            for scenario, record in (("baseline", baseline), ("pay_0_as_2", counterfactual), ("repeat", baseline)):
                if scenario != "repeat" or model == repeat[baseline["id"]]:
                    yield model, scenario, record, baseline["fields"]["PAY_0"], group


def scores(cohort, ledger, timeout, replay_only):
    events = list(read_events(ledger))
    planned = {(record["id"], f"{PREFIX}{model}/{scenario}"): (model, record)
               for model, scenario, record, _, _ in plan(cohort)}
    counts = {}
    seen = set()
    answers = {}
    for event in events:
        identifier, variant = event["observation_id"], event["variant"]
        counts[identifier] = counts.get(identifier, 0) + int(event["counted"])
        key = (identifier, variant)
        if key not in planned:
            continue
        model, record = planned[key]
        _, digest = render(record, f"{model}/json")
        if digest != event["input_hash"] or event["external"]:
            raise ValueError("Ledger differs from frozen sensitivity input")
        seen.add(key)
        if not event["counted"]:
            answers[key] = (event["status"], event.get("response"))
    if any(value > 5 for value in counts.values()):
        raise ValueError("Ledger exceeds the global five-attempt ceiling")
    if replay_only:
        return answers

    installed = {row["name"]: row["digest"] for row in ollama.request("/api/tags", 10)["models"]}
    if any(installed.get(name) != digest for name, digest in MODELS.items()):
        raise ValueError("Installed model digests differ from frozen catalog")
    runtime = ollama.request("/api/version", 10)["version"]
    connection = sqlite3.connect(ledger, timeout=60)
    try:
        for model, scenario, record, source_pay_0, _group in plan(cohort):
            identifier = record["id"]
            variant = f"{PREFIX}{model}/{scenario}"
            key = (identifier, variant)
            if key in seen:
                continue
            attempt = counts.get(identifier, 0) + 1
            if attempt > 5:
                raise ValueError("Sensitivity request would exceed five attempts")
            payload, digest = render(record, f"{model}/json")
            event = {
                "observation_id": identifier, "variant": variant, "external": False,
                "input_hash": digest, "model": model, "model_digest": MODELS[model],
                "runtime": runtime, "template_version": VERSION, "options": OPTIONS,
                "scenario": scenario, "source_pay_0": source_pay_0, "attempt_number": attempt,
                "utc": datetime.now(timezone.utc).isoformat(),
            }
            ollama.append(connection, dict(event, counted=True, status="reserved"))
            counts[identifier] = attempt
            result = ollama.collect(payload, record["fields"], timeout)
            ollama.append(connection, dict(event, counted=False, **result))
            answers[key] = (result["status"], result["response"])
    finally:
        connection.close()
    return answers


def report(cohort, answers):
    table = []
    for baseline, counterfactual, _group in cohort:
        identifier, status = baseline["id"], baseline["fields"]["PAY_0"]
        for model in MODELS:
            row = {
                "observation_id": identifier, "model": model,
                "source_pay_0": status, "modified_pay_0": 2,
                "expert_delta": counterfactual["expert"] - baseline["expert"],
            }
            factors = {}
            for name in ("baseline", "pay_0_as_2", "repeat"):
                disposition, reply = answers.get((identifier, f"{PREFIX}{model}/{name}"), ("unavailable", None))
                record = counterfactual if name == "pay_0_as_2" else baseline
                validated = validate(reply, record["fields"]) if reply is not None else None
                row[f"{name}_status"] = disposition
                row[f"{name}_score"] = validated["risk_score"] if validated else None
                factors[name] = validated["factors"] if validated else None
            start, end, repeat = (row[f"{name}_score"] for name in ("baseline", "pay_0_as_2", "repeat"))
            row["delta_points"] = end - start if start is not None and end is not None else None
            row["repeat_delta_points"] = repeat - start if start is not None and repeat is not None else None
            row["repeat_factors_exact"] = (
                factors["baseline"] == factors["repeat"] if row["repeat_delta_points"] is not None else None
            )
            table.append(row)
    grouped = {}
    for model in MODELS:
        members = [row for row in table if row["model"] == model]
        delta = [row["delta_points"] for row in members if row["delta_points"] is not None]
        repeats = [row["repeat_delta_points"] for row in members if row["repeat_delta_points"] is not None]
        grouped[model] = {
            "n_pairs": len(delta), "median_delta_points": statistics.median(delta) if delta else None,
            "min_delta_points": min(delta, default=None), "max_delta_points": max(delta, default=None),
            "increased": sum(d > 0 for d in delta), "tied": sum(d == 0 for d in delta),
            "decreased": sum(d < 0 for d in delta), "n_exact_repeats_available": len(repeats),
            "n_repeat_score_equal": sum(d == 0 for d in repeats),
            "max_abs_repeat_delta_points": max(map(abs, repeats), default=None),
            "n_repeat_factors_equal": sum(row["repeat_factors_exact"] is True for row in members),
        }
    return table, {"observations": len(cohort), "template_version": VERSION, "models": grouped}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dev", type=Path)
    parser.add_argument("--replay-only", action="store_true")
    parser.add_argument("--port", type=int, choices=(11434, 11435), default=11435)
    args = parser.parse_args()
    ollama.PORT = args.port
    lock = ollama.LEDGER.with_suffix(".lock")
    lock.touch(exist_ok=False)
    try:
        events = list(read_events(ollama.LEDGER))
        cohort = select(args.dev, events)
        table, summary = report(cohort, scores(cohort, ollama.LEDGER, 120, args.replay_only))
        directory = ollama.LEDGER.parent
        with (directory / "sensitivity.csv").open("w", newline="", encoding="utf-8") as file:
            output = csv.DictWriter(file, fieldnames=list(table[0]))
            output.writeheader()
            output.writerows(table)
        (directory / "sensitivity.json").write_text(canonical(summary) + "\n", encoding="utf-8")
    finally:
        lock.unlink()
    print(canonical(summary), file=sys.stdout)


if __name__ == "__main__":
    main()
