"""Reproduce Taiwan ensemble predictions from the local attempt ledger."""

import argparse
import hashlib
import statistics
from pathlib import Path

from research.llm import EXTERNAL_VARIANTS, MODELS, canonical, read_events

from .llm import FIELDS, RUNNER, VARIANTS, VERSION, observations, render, validate
from .llm_ollama import LEDGER


def catalog():
    return {
        "runner": RUNNER, "template_version": VERSION, "variants": list(VARIANTS),
        "fields": list(FIELDS), "model_digests": MODELS,
        "catalog_hash": hashlib.sha256(Path(__file__).with_name("llm.py").read_bytes()).hexdigest(),
        "features_hash": hashlib.sha256(Path(__file__).with_name("features.py").read_bytes()).hexdigest(),
    }


def replay(records, events, *, variants=VARIANTS, render_input=render, runner=RUNNER):
    rows = {record["id"]: record for record in records}
    components = {identifier: dict.fromkeys(variants) for identifier in rows}
    statuses = {identifier: dict.fromkeys(variants, "unattempted") for identifier in rows}
    totals = dict.fromkeys(rows, 0)
    for event in events:
        identifier, variant = event["observation_id"], event["variant"]
        if identifier not in rows:
            continue
        if event["variant"]=="deepseek-flash-latest/json" and event["external"] and event["attempt_number"]==5:
            continue
        record = rows[identifier]
        _, digest = render_input(record, variant)
        if event["input_hash"] != digest or event["external"] != (runner == "routerai"):
            raise ValueError("Attempt differs from the frozen Taiwan inputs or runner")
        status = event["status"]
        statuses[identifier][variant] = status
        totals[identifier] += int(event["counted"])
        if totals[identifier] > 5:
            raise ValueError("Five-attempt limit exceeded")
        if status in {"scored", "abstain"}:
            response = validate(event["response"], record["fields"])
            if response["status"] != status:
                raise ValueError("Response and journal status disagree")
            if status == "scored":
                components[identifier][variant] = response["risk_score"] / 100
    for identifier, record in rows.items():
        expert = record["expert"]
        member_scores = components[identifier]
        output = {
            "id": identifier, "observation_id": identifier, "runner": runner, "expert": expert,
            "attempts": totals[identifier], "external_attempts": totals[identifier] if runner == "routerai" else 0, "components": member_scores,
            "statuses": statuses[identifier], "components_fallback": {
                key: value if value is not None else expert for key, value in member_scores.items()
            },
        }
        for form in ("json", "text"):
            valid = [value for variant, value in member_scores.items() if variant.endswith("/" + form)]
            paired = all(value is not None for value in valid)
            mean = statistics.mean(valid) if paired else None
            available = [value for value in valid if value is not None]
            output[form] = {
                "mean_valid": mean, "mean_fallback": mean if paired else expert,
                "mean_quorum_one": statistics.mean(available) if available else expert,
                "vote_valid": sum(v >= 0.5 for v in valid) / 2 if paired else None,
                "vote_fallback": sum(v >= 0.5 for v in valid) / 2 if paired else int(expert >= 0.5),
                "spread": abs(valid[0] - valid[1]) if paired else None,
            }
        yield output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("observations", type=Path)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("--catalog", type=Path)
    parser.add_argument("--runner", choices=("local","routerai"),default="local")
    parser.add_argument("--ledger", type=Path, default=LEDGER)
    args = parser.parse_args()
    if args.runner=="routerai":
        from .remote import build
        rows = replay(observations(args.observations), read_events(args.ledger),
                      variants=EXTERNAL_VARIANTS,render_input=build,runner="routerai")
    else:
        rows = replay(observations(args.observations), read_events(args.ledger))
    output = list(rows)
    if any("reserved" in row["statuses"].values() or "unattempted" in row["statuses"].values() for row in output):
        raise ValueError("The four component attempts must be complete before final export")
    args.predictions.write_text("".join(canonical(row) + "\n" for row in output), encoding="utf-8")
    if args.catalog:
        if args.runner != "local":
            raise ValueError("Remote catalog is exported through export_inputs")
        args.catalog.write_text(canonical(catalog()) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
