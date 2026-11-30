"""Run and replay the fifth, separately versioned Taiwan DeepSeek attempt."""
import argparse
import hashlib
import json
import sqlite3
import time
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import closing
from datetime import datetime, timezone
from decimal import Decimal
from urllib.parse import quote

import pandas as pd

from research import llm_routerai as provider
from research.llm import EXTERNAL_VARIANTS, canonical
from . import llm
from .llm_ollama import LEDGER
from .prepare import DATA, OUT, ROOT, digest

DEST = OUT / "deepseek"
ALIAS = "~deepseek/deepseek-v4-flash-latest"
PINNED = "deepseek/deepseek-v4.1-flash-1017"
ROUTE = "sail-research"
VARIANT = "deepseek-flash-latest/json"
VERSION = "uci350-deepseek-v4.1-flash-1017-v1"
LIMIT = 1_200_000_000
GLOBAL_RESERVE = 150_000_000
GLOBAL_LEDGER = OUT / "system_only" / "events.jsonl"
FORMAT_GLOBAL_RESERVE = 52_000_000
FORMAT_GLOBAL_LEDGER = OUT / "format_hypotheses" / "events.jsonl"
MAX_OUTPUT = 256
EXAMPLE = ('\nReturn a JSON object in this form: '
           '{"status":"scored","risk_score":42,"reason":null,"factors":["LIMIT_BAL"]}. '
           'The example score is illustrative. Choose your score based on the input. '
           'Only use observed facts in factors.')
CITATION = "\nSource: I-Cheng Yeh, UCI Default of Credit Card Clients, doi:10.24432/C55S3H, CC BY 4.0."


def build(record, model=ALIAS, route=ROUTE):
    original, _ = llm.render(record, next(v for v in llm.VARIANTS if v.endswith("/json")))
    messages = [dict(message) for message in original["messages"]]
    messages[0]["content"] += EXAMPLE + CITATION
    payload = {"model": model, "messages": messages, "temperature": 0, "max_tokens": MAX_OUTPUT,
               "reasoning": {"enabled": False}, "stream": False,
               "response_format": {"type": "json_object"}, "provider": {
                   "only": [route], "allow_fallbacks": False, "require_parameters": True,
               }}
    return payload, hashlib.sha256(canonical([VERSION, llm.VERSION, PINNED, payload]).encode()).hexdigest()


def events(db, table="deepseek_events", identifier=None):
    if table not in {"events", "deepseek_events"}:
        raise ValueError("Invalid event table")
    sql = f"SELECT payload FROM {table}"
    if identifier is None:
        rows = db.execute(sql + " ORDER BY seq")
    else:
        rows = db.execute(sql + " WHERE json_extract(payload,'$.observation_id') = ? ORDER BY seq", (identifier,))
    return [json.loads(payload) for payload, in rows]


def read_deepseek_events(ledger=LEDGER):
    with closing(sqlite3.connect(ledger.resolve().as_uri() + "?mode=ro", uri=True, timeout=60)) as db:
        return events(db)


def initialize(db):
    with db:
        db.execute("CREATE TABLE IF NOT EXISTS deepseek_events(seq INTEGER PRIMARY KEY,payload TEXT NOT NULL)")
        db.execute("CREATE INDEX IF NOT EXISTS deepseek_observation ON deepseek_events(json_extract(payload,'$.observation_id'))")


def eligible(primary, required):
    counted = [row for row in primary if row["counted"]]
    finished = {(row["variant"], row["attempt_number"]) for row in primary
                if not row["counted"] and row.get("attempt_number") is not None}
    return (len(counted) == 4 and {row["variant"] for row in counted} == set(required)
            and {row["attempt_number"] for row in counted} == {1, 2, 3, 4}
            and {(row["variant"], row["attempt_number"]) for row in counted} == finished)


def cohort(name):
    x = {"smoke": "external_smoke_x.csv", "external": "external_x.csv", "holdout": "holdout_x.csv"}[name]
    manifest = json.loads((OUT / "input_manifest.json").read_text(encoding="utf-8"))
    path = DATA / x
    if name != "smoke" and digest(path) != manifest["files"][x]:
        raise ValueError("Frozen cohort file differs from its manifest")
    records = sorted(llm.observations(path), key=lambda r: r["id"])
    split = pd.read_csv(DATA / "splits.csv", usecols=["id", "split"], dtype={"id": str}).set_index("id")
    expected = "dev" if name == "smoke" else name
    if not split.index.is_unique or not split.loc[[r["id"] for r in records], "split"].eq(expected).all():
        raise ValueError("Cohort membership mismatch")
    if name == "smoke" and len(records) != 4:
        raise ValueError("Unexpected external smoke size")
    return records


def preflight(token, route_tag=ROUTE):
    routes = {}
    for model in (ALIAS, PINNED):
        response = provider.get_json(f"/models/{model}/endpoints", 20, token)["data"]
        if response["id"] != model or (model == ALIAS and "1017" not in response["name"]):
            raise ValueError("Latest alias no longer resolves to the registered snapshot")
        route, = [r for r in response["endpoints"] if r["tag"] == route_tag]
        if (route["status"] != 0 or route["variable_pricings"]
                or not {"max_tokens", "temperature", "response_format", "reasoning"}
                <= set(route["supported_parameters"])):
            raise ValueError("Pinned provider route is unavailable")
        routes[model] = {"id": response["id"], "name": response["name"], "route": route}
    route = routes[ALIAS]["route"]
    prices = route["pricing"]
    if any(v != "token" for v in route["pricing_units"].values()) or set(prices) != {
        "prompt", "completion", "input_cache_read",
    }:
        raise ValueError("Route tariff shape differs from expected static text prices")
    terms = {
        "prompt_micro_per_token": provider.micro_rub(prices["prompt"] + prices["input_cache_read"]),
        "output_micro_per_token": provider.micro_rub(prices["completion"]),
        "fixed_micro_per_request": 0,
        "max_prompt_tokens": int(route["context_length"]), "max_output_tokens": MAX_OUTPUT,
        "returned_aliases": [ALIAS, PINNED, PINNED.removeprefix("deepseek/")],
        "returned_model": PINNED,
    }
    template, _ = build({"fields": dict.fromkeys(llm.FIELDS)}, route=route_tag)
    snapshot = {"version": VERSION, "local_template": llm.VERSION, "variant": VARIANT,
                "routes": routes, "terms": terms, "fields": list(llm.FIELDS), "template": template,
                "client_limit_rub": LIMIT / 1e6, "provider_source": provider.API}
    stamp = DEST / ("catalog.json" if route_tag == ROUTE else f"catalog_{route_tag}.json")
    serial = json.loads(json.dumps(snapshot, default=str))
    if stamp.exists():
        previous = json.loads(stamp.read_text(encoding="utf-8"))
        if any(previous[key] != serial[key] for key in ("terms", "template", "version", "fields")):
            raise ValueError("Frozen DeepSeek route tariff or prompt changed")
    else:
        stamp.write_text(json.dumps(serial, indent=2) + "\n", encoding="utf-8")
    return terms


def outstanding(primary, extra):
    exposures = {}
    for row in [*primary, *extra]:
        if not row.get("external") or not row.get("attempt_number"):
            continue
        key = (row["observation_id"], row["variant"], row["attempt_number"])
        if row["counted"]:
            exposures[key] = row["reserved_micro_rub"]
        elif row.get("billing_verified"):
            exposures[key] = provider.micro_rub(Decimal(row["cost_rub"]))
    return sum(exposures.values())


def reserve(db, meta, required, limit, accrued=None, primary_watermark=None):
    identifier = meta["observation_id"]
    db.execute("BEGIN IMMEDIATE")
    try:
        if events(db, identifier=identifier) or not eligible(events(db, "events", identifier), required):
            return False
        if primary_watermark is not None and db.execute(
            """SELECT 1 FROM events WHERE seq > ? AND json_extract(payload,'$.external') = 1 LIMIT 1""",
            (primary_watermark,),
        ).fetchone():
            raise RuntimeError("The original external ledger changed during this batch")
        total = outstanding(events(db, "events"), events(db)) if accrued is None else accrued
        if total + meta["reserved_micro_rub"] > limit:
            raise RuntimeError("Client operating cap would be exceeded")
        db.execute("INSERT INTO deepseek_events(payload) VALUES (?)",
                   (canonical(dict(meta, counted=True, status="reserved")),))
        db.commit()
        return True
    finally:
        if db.in_transaction:
            db.rollback()


def receipt(event, token):
    ident = event.get("request_id")
    if not ident:
        raise ValueError("No generation ID in billed response")
    detail = provider.get_json("/generation?id=" + quote(ident), 25, token)["data"]
    usage = detail["usage"]
    cached = usage.get("input_cached_tokens", 0)
    if (detail["model"] not in (PINNED, PINNED.removeprefix("deepseek/"))
            or Decimal(event["cost_rub"]) != Decimal(str(detail["total_cost"]))
            or event["prompt_tokens"] not in (usage["input_tokens"], usage["input_tokens"] + cached)
            or usage["output_tokens"] != event["output_tokens"]):
        raise ValueError("Generation receipt differs from the billed model response")
    return {"model": detail["model"], "total_cost_rub": str(detail["total_cost"]),
            "input_tokens": usage["input_tokens"], "input_cached_tokens": cached,
            "output_tokens": usage["output_tokens"]}


def settle_missing_usage(event, token, terms):
    detail = provider.get_json("/generation?id=" + quote(event["request_id"]), 25, token)["data"]
    prompt = detail["usage"]["input_tokens"] + detail["usage"].get("input_cached_tokens", 0)
    completion = detail["usage"]["output_tokens"]
    cost = provider.nonnegative_number(detail["total_cost"])
    model = detail["model"]
    if (model not in (PINNED, PINNED.removeprefix("deepseek/"))
            or not 0 <= prompt <= terms["max_prompt_tokens"]
            or not 0 <= completion <= terms["max_output_tokens"]
            or provider.micro_rub(cost) > provider.reservation(terms)):
        raise ValueError("Invalid generated charge for missing usage response")
    return {"returned_model": model, "cost_rub": str(cost), "prompt_tokens": prompt,
            "output_tokens": completion, "billing_verified": True,
            "billing_disposition": "generation_receipt_only"}


def reconcile_prior_receipts(token):
    dest = DEST / "receipts_reconciled.json"
    receipts = json.loads(dest.read_text(encoding="utf-8")) if dest.exists() else {}
    before = len(receipts)
    for event in read_deepseek_events():
        if event.get("receipt_error") and event["request_id"] not in receipts:
            receipts[event["request_id"]] = receipt(event, token)
    if len(receipts) != before:
        dest.write_text(json.dumps(receipts, indent=2) + "\n", encoding="utf-8")


def predictions(name, ledger=LEDGER):
    rows = cohort(name)
    matched = {}
    for row in read_deepseek_events(ledger):
        if row["cohort"] == name:
            matched[row["observation_id"]] = row
    scores = []
    for record in rows:
        event = matched.get(record["id"], {})
        score = None
        status = event.get("status", "unattempted")
        if status != "unattempted":
            _, expected = build(record, event["model"], event["provider"])
            if event["input_hash"] != expected:
                raise ValueError("DeepSeek replay input hash mismatch")
        if status == "scored":
            value = llm.validate(event["response"], record["fields"])
            score = value["risk_score"] / 100
        scores.append({"id": record["id"], "score_valid": score,
                       "score_fallback": record["expert"] if score is None else score, "status": status})
    return pd.DataFrame(scores)


def publish(name):
    scores = predictions(name)
    scores.to_csv(DEST / f"{name}_scores.csv", index=False)
    subset = [row for row in read_deepseek_events() if not row["counted"] and row["cohort"] == name]
    pd.DataFrame(subset).to_csv(DEST / f"cost_latency_{name}.csv", index=False)
    return scores.status.value_counts().to_dict()


def budget_summary(ledger=LEDGER, dest=DEST / "budget_summary.json"):
    with closing(sqlite3.connect(ledger, timeout=60)) as db:
        db.execute("BEGIN")
        initial, supplementary = events(db, "events"), events(db)
        db.rollback()
    legacy_receipts = OUT / "routerai" / "billing_reconciliation.json"
    receipts = json.loads(legacy_receipts.read_text(encoding="utf-8")) if legacy_receipts.exists() else {}
    attempts, settled = {}, {}
    for event in [*initial, *supplementary]:
        if not event.get("attempt_number"):
            continue
        key = (event["observation_id"], event["variant"], event["attempt_number"])
        if event["counted"]:
            attempts[key] = event
        else:
            settled[key] = event
    stats = {}
    upper = 0
    total = Decimal(0)
    for group, selector in (("primary_local", lambda event: not event["external"]),
                            ("primary_external", lambda event: event["external"] and event["variant"] != VARIANT),
                            ("deepseek_smoke", lambda event: event.get("cohort") == "smoke"),
                            ("deepseek_external", lambda event: event.get("cohort") == "external"),
                            ("deepseek_holdout", lambda event: event.get("cohort") == "holdout")):
        verified = Decimal(0)
        unknown = unresolved = held = count = 0
        statuses = Counter()
        for key, attempt in attempts.items():
            if not selector(attempt):
                continue
            count += 1
            event = settled.get(key)
            if event is None:
                unresolved += 1
                held += attempt.get("reserved_micro_rub", 0)
                continue
            statuses[event["status"]] += 1
            if not attempt["external"]:
                continue
            if event.get("billing_verified") and event.get("cost_rub") is not None:
                verified += Decimal(event["cost_rub"])
            elif event.get("request_id") in receipts and Decimal(receipts[event["request_id"]]["total_cost_rub"]) == Decimal(event["cost_rub"]):
                verified += Decimal(event["cost_rub"])
            else:
                unknown += 1
                held += attempt["reserved_micro_rub"]
        total += verified
        upper += provider.micro_rub(verified) + held
        stats[group] = {
            "attempts": count, "settled": count - unresolved, "statuses": dict(statuses),
            "verified_billed_rub": str(verified), "unpriced_settled_external_attempts": unknown,
            "unsettled_attempts": unresolved, "conservative_reservations_rub": held / 1e6,
        }
    global_details, global_verified, global_upper = global_budget()
    format_details, format_verified, format_upper = global_budget(
        FORMAT_GLOBAL_LEDGER, expected_external=4, planned_reserve=FORMAT_GLOBAL_RESERVE)
    total += global_verified + format_verified
    upper += global_upper + format_upper
    per_account_attempts = sum(value["attempts"] for value in stats.values())
    summary = {
        "study_attempts": per_account_attempts + global_details["attempts"] + format_details["attempts"],
        "per_applicant_attempts": per_account_attempts,
        "verified_external_charges_rub": str(total),
        "unpriced_settled_external_attempts": (
            sum(value["unpriced_settled_external_attempts"] for value in stats.values())
            + global_details["unpriced_settled_external_attempts"]
            + format_details["unpriced_settled_external_attempts"]
        ),
        "conservative_total_upper_micro_rub": upper,
        "conservative_total_upper_rub": upper / 1e6,
        "operating_limit_rub": LIMIT / 1e6, "user_limit_rub": 1500,
        "upper_bound_method": "Verified RUB charges, including matching authenticated generation receipts, plus the full "
        "pre-POST reservations for every externally billed attempt lacking a verified charge or still unsettled. "
        "Treat unknown charges as unresolved rather than zero. Local inference contributes no RouterAI charges.",
        "branches": stats,
        "global_system_only": global_details,
        "global_answer_formats": format_details,
    }
    dest.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def global_budget(path=GLOBAL_LEDGER, expected_external=3, planned_reserve=GLOBAL_RESERVE):
    rows = []
    if path.exists():
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    reservations, terminals = {}, {}
    for row in rows:
        if row.get("observation_id") is not None or row.get("per_applicant_calls") != 0:
            raise ValueError("Global budget receives only no-observation attempts")
        key = row["variant"]
        target = reservations if row["counted"] else terminals
        if key in target:
            raise ValueError("Duplicate global system-only reservation or settlement")
        target[key] = row
    if set(terminals) - set(reservations):
        raise ValueError("Global settlement without reservation")
    verified = Decimal(0)
    held = unknown = 0
    external_calls = 0
    for key, row in reservations.items():
        if not row["external"]:
            continue
        external_calls += 1
        terminal = terminals.get(key, {})
        if terminal.get("billing_verified") and terminal.get("cost_rub") is not None:
            verified += Decimal(terminal["cost_rub"])
        else:
            held += row["reserved_micro_rub"]
            unknown += int(bool(terminal))
    upper = provider.micro_rub(verified) + held
    if external_calls > expected_external:
        raise ValueError("Unexpected additional global system-only attempts")
    if external_calls < expected_external or len(terminals) != len(reservations):
        upper = max(upper, planned_reserve)
    return {
        "attempts": len(reservations), "settled": len(terminals), "external_attempts": external_calls,
        "per_applicant_calls": 0, "verified_billed_rub": str(verified),
        "unpriced_settled_external_attempts": unknown, "upper_rub": upper / 1e6,
        "planned_reserve_rub": planned_reserve / 1e6,
    }, verified, upper


def holdout_progress(rows):
    with closing(sqlite3.connect(LEDGER, timeout=60)) as db:
        primary = {}
        for event in events(db, "events"):
            primary.setdefault(event["observation_id"], []).append(event)
        used = {row["observation_id"] for row in events(db)}
    ready = terminal = 0
    requested = set(llm.VARIANTS)
    for row in rows:
        ident = row["id"]
        logged = primary.get(ident, [])
        terminal += {event["variant"] for event in logged
                     if not event["counted"] and event["variant"] in requested} == requested
        ready += ident not in used and eligible(logged, requested)
    return int(ready), int(terminal)


def send(name, workers, limit, route=ROUTE):
    rows = cohort(name)
    required = llm.VARIANTS if name == "holdout" else EXTERNAL_VARIANTS
    with closing(sqlite3.connect(LEDGER, timeout=60)) as reader:
        initialize(reader)
        reader.execute("BEGIN")
        primary_events, deepseek_events = events(reader, "events"), events(reader)
        primary_watermark = reader.execute("SELECT COALESCE(MAX(seq),0) FROM events").fetchone()[0]
        reader.rollback()
    initial = {}
    for event in primary_events:
        initial.setdefault(event["observation_id"], []).append(event)
    used = {event["observation_id"] for event in deepseek_events}
    rows = [row for row in rows
            if row["id"] not in used and eligible(initial.get(row["id"], ()), required)]
    if not rows:
        return
    exposure = outstanding(primary_events, deepseek_events)
    token = provider.read_api_key(ROOT / ".env")
    terms = preflight(token, route)
    api_remaining, _ = provider.key_remaining(token, 15)
    held = provider.reservation(terms)
    if api_remaining is not None and api_remaining < held * workers:
        raise RuntimeError("RouterAI key remaining allowance is insufficient for concurrent reservations")
    with closing(sqlite3.connect(LEDGER, timeout=60)) as db, ThreadPoolExecutor(max_workers=workers) as pool:
        initialize(db)
        reconcile_prior_receipts(token)
        pending = {}
        failure = None
        completed = 0
        receipt_confirmed = False

        def finish(futures):
            nonlocal completed, failure, receipt_confirmed, exposure
            for future in futures:
                record, meta = pending.pop(future)
                try:
                    result = future.result()
                except Exception as error:
                    result = {"status": "worker_error", "error_type": type(error).__name__, "billing_verified": False}
                if not result.get("billing_verified") and result.get("request_id"):
                    try:
                        result.update(settle_missing_usage(result, token, terms))
                    except Exception as error:
                        result["receipt_lookup_error"] = type(error).__name__
                if result.get("billing_verified") and (
                    name == "smoke" or not receipt_confirmed or result.get("returned_model") == ALIAS
                ):
                    try:
                        result["receipt"] = receipt(result, token)
                        receipt_confirmed = True
                    except Exception as error:
                        result["receipt_error"] = type(error).__name__
                        failure = "Billed response requires generation receipt reconciliation"
                if not result.get("billing_verified"):
                    # Pending reservations remain charged against the operating cap.
                    result["billing_disposition"] = "full_reservation_retained"
                    if name == "smoke":
                        failure = "Smoke response lacks verifiable external billing"
                if result["status"] == "unexpected_model":
                    failure = "Unexpected DeepSeek snapshot"
                with db:
                    db.execute("INSERT INTO deepseek_events(payload) VALUES (?)",
                               (canonical(dict(meta, counted=False, **result)),))
                if result.get("billing_verified"):
                    exposure -= meta["reserved_micro_rub"]
                    exposure += provider.micro_rub(Decimal(result["cost_rub"]))
                completed += 1
                if name == "smoke" or completed % 50 == 0:
                    print(name, completed, result["status"], result.get("returned_model"),
                          result.get("cost_rub"), flush=True)

        started = 0
        try:
            for record in rows:
                if limit is not None and started >= limit:
                    break
                if len(pending) >= workers:
                    finish(wait(pending, return_when=FIRST_COMPLETED)[0])
                if failure:
                    break
                if not llm.has_minimum_evidence(record["fields"]):
                    continue
                payload, fingerprint = build(record, route=route)
                meta = {"cohort": name, "observation_id": record["id"], "variant": VARIANT,
                        "model": ALIAS, "resolved_snapshot": PINNED, "provider": route,
                        "attempt_number": 5, "external": True, "input_hash": fingerprint,
                        "template_version": VERSION, "reserved_micro_rub": held,
                        "utc": datetime.now(timezone.utc).isoformat()}
                if reserve(db, meta, required, LIMIT - GLOBAL_RESERVE, exposure, primary_watermark):
                    exposure += held
                    job = pool.submit(provider.collect, payload, record["fields"], terms, token, 75, llm.validate)
                    pending[job] = (record, meta)
                    started += 1
        finally:
            while pending:
                finish(wait(pending, return_when=FIRST_COMPLETED)[0])
            print(name, publish(name), flush=True)
        if failure:
            raise RuntimeError(failure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cohort", choices=("smoke", "external", "holdout", "budget"))
    parser.add_argument("--workers", type=int, default=8, choices=range(1, 13))
    parser.add_argument("--provider", choices=(ROUTE, "deepinfra", "fireworks"), default="deepinfra")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--replay", action="store_true")
    parser.add_argument("--follow", action="store_true",
                        help="Wait for the independent local holdout runner and score newly eligible ID batches")
    args = parser.parse_args()
    if args.follow and (args.cohort != "holdout" or args.limit is not None or args.replay):
        parser.error("--follow runs an unrestricted holdout cohort")
    DEST.mkdir(parents=True, exist_ok=True)
    if args.cohort == "budget":
        print(json.dumps(budget_summary(), indent=2))
        return
    if args.replay:
        print(publish(args.cohort))
        return
    lock = DEST / "run.lock"
    lock.touch(exist_ok=False)
    try:
        if args.follow:
            rows = cohort("holdout")
            while True:
                ready, terminal = holdout_progress(rows)
                if ready:
                    send("holdout", args.workers, None, args.provider)
                elif terminal == len(rows):
                    print("holdout final", publish("holdout"), flush=True)
                    break
                else:
                    print(f"holdout waiting for local completion ({terminal}/{len(rows)})", flush=True)
                    time.sleep(20)
        else:
            send(args.cohort, args.workers, args.limit, args.provider)
    finally:
        lock.unlink()


if __name__ == "__main__":
    main()
