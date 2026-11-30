"""Blind RouterAI scoring with four frozen formats and a shared monetary ledger."""
import argparse
import csv
import hashlib
import json
import sqlite3
import time
import urllib.error
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import closing
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from urllib.parse import quote

import pandas as pd

from research import llm_routerai as provider
from research.llm import canonical
from research.taiwan import llm
from research.taiwan.llm_ollama import LEDGER as HISTORICAL_LEDGER

ROOT = Path(__file__).resolve().parents[2]
INPUT = ROOT / "data/taiwan/fresh/x.csv"
OUT = ROOT / "results/taiwan/fresh"
DB = OUT / "attempts.sqlite3"
OLD_UPPER, INCREMENT, TOTAL_CAP = 415_306_009, 1_050_000_000, 1_500_000_000
MODEL = "deepseek/deepseek-v4.1-flash-1017"
ALIAS = "~deepseek/deepseek-v4-flash-latest"
ROUTE, VERSION, MAX_TOKENS = "deepinfra", "market-blind-84-fields-v1", 128
DEMOGRAPHICS = ("AGE", "EDUCATION", "MARRIAGE", "SEX")
FIELDS = tuple(llm.RAW_COLUMNS) + DEMOGRAPHICS + tuple(llm.FEATURE_COLUMNS)
COMMON = """Assess next-month payment default for this single existing credit-card account.
Use only the individual's observed application fields and six months of their own
card history. Ground the assessment in observed payment status, balances, credit
limit and payments. Age, sex and family status must not substitute for individual
financial evidence or be the basis for stereotyped conclusions. Use no other
customers, external information, examples, portfolio frequencies or market history.
LIMIT_BAL is the account credit limit. BILL_AMT1 through BILL_AMT6 are monthly
bills from latest to oldest, and PAY_AMT1 through PAY_AMT6 are monthly payments
in the same order. Amounts use a common unit. A negative bill is a credit balance.
PAY_0 then PAY_2 through PAY_6 describe monthly payment status from latest to
oldest. Code -1 means paid on time, 1..8 mean that many months late, and 9 means
at least nine months late. Codes -2 and 0 are undocumented. AGE is in years.
SEX uses 1 male and 2 female. EDUCATION uses 1 graduate school, 2 university,
3 high school and 4 other. MARRIAGE uses 1 married, 2 single and 3 other.
Missing values and other demographic codes are unknown.
Derived delay features use recorded positive delays, with zero meaning no
recorded positive delay and recency 6 indicating none in the six-month window.
Derived utilization is bill divided by credit limit, clipped below at zero
unless marked net. Coverage uses payment divided by the preceding positive
bill. Payment effort is payment divided by limit. Ratios are fractions.
Derived features summarize the same facts, so avoid double-counting."""
INSTRUCTIONS = {
    "probability": "Estimate the probability of default next month. Return a JSON object with the sole key value and a numeric probability between 0 and 1 inclusive.",
    "binary": "Predict the class directly. Return a JSON object with the sole key value and an integer class. 1 means predicted default next month and 0 means predicted no default next month.",
    "ordinal5": "Assign one ordered risk category. Return a JSON object with the sole key value and an integer between 1 and 5 inclusive. 1 means lowest risk and 5 means highest risk.",
    "ordinal10": "Assign one ordered risk category. Return a JSON object with the sole key value and an integer between 1 and 10 inclusive. 1 means lowest risk and 10 means highest risk.",
}
BOUNDS = {"probability": (0, 1), "binary": (0, 1), "ordinal5": (1, 5), "ordinal10": (1, 10)}


def sha(value):
    return hashlib.sha256(value).hexdigest()


def stamp():
    return datetime.now(timezone.utc).isoformat()


def validate(text, variant):
    row = llm.loads(text)
    if not isinstance(row, dict) or set(row) != {"value"}:
        raise ValueError("Wrong result structure")
    value = row["value"]
    lo, hi = BOUNDS[variant]
    allowed = (int, float) if variant == "probability" else (int,)
    if type(value) not in allowed or not lo <= value <= hi:
        raise ValueError("Wrong result type or range")
    return value


def payload(user, variant):
    lo, hi = BOUNDS[variant]
    schema = {"type": "object", "required": ["value"], "additionalProperties": False,
              "properties": {"value": {"type": "number" if variant == "probability" else "integer",
                                      "minimum": lo, "maximum": hi}}}
    return {
        "model": MODEL, "messages": [
            {"role": "system", "content": COMMON + "\n\n" + INSTRUCTIONS[variant]},
            {"role": "user", "content": user}],
        "max_tokens": MAX_TOKENS, "stream": False, "reasoning": {"enabled": False}, "temperature": 0,
        "response_format": {"type": "json_schema", "json_schema": {
            "name": "risk_assessment", "strict": True, "schema": schema}},
        "provider": {"only": [ROUTE], "allow_fallbacks": False, "require_parameters": True},
    }


def preflight():
    entries = {}
    need = {"max_tokens", "temperature", "reasoning", "response_format", "structured_outputs"}
    for model in (MODEL, ALIAS):
        entry = provider.get_json(f"/models/{model}/endpoints", 20)["data"]
        route, = [endpoint for endpoint in entry["endpoints"] if endpoint["tag"] == ROUTE]
        if (entry["id"] != model or "1017" not in entry["name"] or route["status"] != 0
                or route["variable_pricings"] != [] or not need <= set(route["supported_parameters"])):
            raise ValueError("Pinned model/route/parameters are unavailable")
        prices = route["pricing"]
        if set(prices) != {"prompt", "completion", "input_cache_read"} or route["pricing_units"] != dict.fromkeys(prices, "token"):
            raise ValueError("Unbounded tariff shape")
        entries[model] = {"name": entry["name"], "route": route}
    route = entries[MODEL]["route"]
    prices = route["pricing"]
    terms = {
        "prompt_micro_per_token": provider.micro_rub(prices["prompt"] + prices["input_cache_read"]),
        "output_micro_per_token": provider.micro_rub(prices["completion"]),
        "max_prompt_tokens": int(route["context_length"]), "max_output_tokens": MAX_TOKENS,
        "fixed_micro_per_request": 0,
    }
    if terms["max_prompt_tokens"] != 1_048_576 or route["max_completion_tokens"] < MAX_TOKENS:
        raise ValueError("Published context or generation bounds changed")
    return entries, terms


def prepare_inputs():
    demo = pd.read_csv(INPUT, usecols=["id", "group", *DEMOGRAPHICS], dtype={"id": str, "group": str})
    if len(demo) != 1000 or demo.id.isna().any() or demo.group.isna().any() or not demo.id.is_unique:
        raise ValueError("Expected 1,000 distinct fresh IDs and known groups")
    demo = demo.set_index("id")
    rows = []
    for record in llm.observations(INPUT):
        ident, facts = record["id"], record["fields"]
        demographic = {}
        for key in DEMOGRAPHICS:
            value = demo.at[ident, key]
            if not pd.isna(value) and value != int(value):
                raise ValueError("Unexpected demographic field value")
            demographic[key] = None if pd.isna(value) else int(value)
        raw = {key: facts[key] for key in llm.RAW_COLUMNS}
        derived = {key: facts[key] for key in llm.FEATURE_COLUMNS}
        user = canonical({"raw": {**raw, **demographic}, "derived": derived})
        rows.append({"id": ident, "group": demo.at[ident, "group"], "user_json": user, "user_sha256": sha(user.encode())})
    with closing(sqlite3.connect(HISTORICAL_LEDGER.resolve().as_uri() + "?mode=ro", uri=True)) as old:
        for table in ("events", "deepseek_events"):
            existed = old.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (table,)).fetchone()
            if existed:
                used = {ident for (ident,) in old.execute(f"SELECT DISTINCT json_extract(payload,'$.observation_id') FROM {table}")}
                if used & set(demo.index):
                    raise ValueError("An ID has earlier study calls")
    return sorted(rows, key=lambda row: row["id"])


def jsonl_bytes(rows):
    return "".join(canonical(row) + "\n" for row in rows).encode()


def frozen_catalog(inputs, terms):
    return {
        "version": VERSION, "model": MODEL, "alias_checked": ALIAS, "route": ROUTE,
        "fields": list(FIELDS), "input_manifest_sha256": sha(inputs),
        "cohort_x_sha256": sha(INPUT.read_bytes()), "terms": terms,
        "old_upper_micro_rub": OLD_UPPER, "fresh_limit_micro_rub": INCREMENT,
        "project_cap_micro_rub": TOTAL_CAP,
        "payload_templates": {variant: payload("", variant) for variant in INSTRUCTIONS},
        "source_attribution": "I-Cheng Yeh, UCI Default of Credit Card Clients, doi:10.24432/C55S3H, CC BY 4.0. Financial features derived.",
        "catalog_source": provider.API + "/models/{model}/endpoints",
    }


def prepare():
    entries, terms = preflight()
    rows = prepare_inputs()
    inputs = jsonl_bytes(rows)
    catalog = frozen_catalog(inputs, terms)
    items = {
        "inputs.jsonl": inputs, "catalog.json": (canonical(catalog) + "\n").encode(),
        "public_preflight.json": (json.dumps({"utc":stamp(), "entries":entries}, default=str) + "\n").encode(),
    }
    for name, value in items.items():
        path = OUT / name
        if name != "public_preflight.json" and path.exists() and path.read_bytes() != value:
            raise ValueError(f"Existing frozen artifact differs: {name}")
        path.write_bytes(value)
    print({"observations": len(rows), "fields": len(FIELDS), "planned": len(rows) * len(INSTRUCTIONS),
           "held_rub": provider.reservation(terms) / 1e6}, flush=True)


def verify_dispatch():
    from .custody import verify_files

    path = OUT / "registration.json"
    registration = path.read_bytes()
    review = json.loads((OUT / "design_review.json").read_bytes())
    if review.get("registration_sha256") != sha(registration) or review.get("dispatch") is not True:
        raise ValueError("Signed registered design does not permit dispatch")
    if verify_files(path) != json.loads(registration):
        raise ValueError("Registration changed during dispatch verification")


def billed_usage(result, terms, *, prompt, completion, currency, cost):
    result.update(prompt_tokens=prompt if type(prompt) is int else None,
                  output_tokens=completion if type(completion) is int else None, currency=currency)
    try:
        cost = provider.nonnegative_number(cost)
    except ValueError:
        return
    result["observed_cost"] = str(cost)
    if currency == "RUB" and provider.micro_rub(cost) > provider.reservation(terms):
        result["billing_bound_breach"] = True
    elif (currency == "RUB" and type(prompt) is int and 0 <= prompt <= terms["max_prompt_tokens"]
          and type(completion) is int and 0 <= completion <= terms["max_output_tokens"]):
        result.update(cost_rub=str(cost), billing_verified=True)


def collect(body, variant, token, terms):
    start = time.monotonic()
    result = {"status": "invalid_response", "value": None, "visible_response": None,
              "billing_verified": False, "cost_rub": None}
    try:
        reply = provider.post(body, token, 90)
        result.update(request_id=reply.get("id"), returned_model=reply.get("model"),
                      system_fingerprint=reply.get("system_fingerprint"), http_status=200)
        choices = reply.get("choices")
        if isinstance(choices, list) and len(choices) == 1 and isinstance(choices[0], dict):
            message = choices[0].get("message") or {}
            content = message.get("content")
            result.update(visible_response=content if type(content) is str else None,
                          finish_reason=choices[0].get("finish_reason"))
        usage = reply.get("usage")
        if isinstance(usage, dict):
            billed_usage(result, terms, prompt=usage.get("prompt_tokens"), completion=usage.get("completion_tokens"),
                         currency=usage.get("currency", reply.get("currency", "RUB")), cost=usage.get("cost"))
        returned = reply.get("model")
        known_models = (MODEL, MODEL.removeprefix("deepseek/"), ALIAS, "deepseek-v4-flash-latest", None)
        if (returned in known_models and result.get("request_id") and not result.get("billing_bound_breach")
                and (not result["billing_verified"] or returned in (ALIAS, "deepseek-v4-flash-latest", None))):
            try:
                receipt = provider.get_json("/generation?id=" + quote(result["request_id"]), 20, token)["data"]
                result["receipt_model"] = receipt.get("model")
                if receipt.get("model"):
                    returned = receipt["model"]
                if not result["billing_verified"]:
                    billed_usage(result, terms, prompt=receipt["usage"]["input_tokens"] + receipt["usage"].get("input_cached_tokens", 0),
                                 completion=receipt["usage"]["output_tokens"],
                                 currency=receipt.get("currency", "RUB"), cost=receipt.get("total_cost"))
            except (OSError, ValueError, KeyError, TypeError, ArithmeticError, AttributeError) as error:
                result["receipt_error"] = type(error).__name__
        if not returned:
            result["status"] = "provider_error" if reply.get("error") else "invalid_response"
        elif returned not in (MODEL, MODEL.removeprefix("deepseek/")):
            result["status"] = "unexpected_model"
        elif result.get("finish_reason") == "stop" and result["visible_response"] is not None:
            result.update(status="scored", value=validate(result["visible_response"], variant))
    except urllib.error.HTTPError as error:
        result.update(status="transport_error", http_status=error.code)
    except TimeoutError:
        result["status"] = "timeout"
    except OSError:
        result["status"] = "transport_error"
    except (ValueError, KeyError, TypeError, ArithmeticError, AttributeError):
        pass
    result.update(latency_ms=round((time.monotonic() - start) * 1000), terminal_utc=stamp())
    return result


def open_ledger():
    db = sqlite3.connect(DB, timeout=60, isolation_level=None)
    db.execute("PRAGMA journal_mode=WAL")
    db.execute("""CREATE TABLE IF NOT EXISTS attempts (
       id TEXT NOT NULL, variant TEXT NOT NULL, reserved INTEGER NOT NULL,
       exposure INTEGER NOT NULL, request TEXT NOT NULL, result TEXT,
       PRIMARY KEY(id,variant)) WITHOUT ROWID""")
    return db


def reserve(db, row, variant, terms, body):
    held = provider.reservation(terms)
    meta = {"id": row["id"], "variant": variant, "user_sha256": row["user_sha256"],
            "input_sha256": sha(canonical(body).encode()), "model": MODEL, "route": ROUTE,
            "reserved_micro_rub": held, "version": VERSION, "submitted_utc": stamp()}
    db.execute("BEGIN IMMEDIATE")
    try:
        if db.execute("SELECT 1 FROM attempts WHERE id=? AND variant=?", (row["id"], variant)).fetchone():
            return None
        total, count = db.execute(
            "SELECT COALESCE(SUM(exposure),0), COALESCE(SUM(id=?),0) FROM attempts", (row["id"],)).fetchone()
        if count >= 4 or total + held > INCREMENT or OLD_UPPER + total + held > TOTAL_CAP:
            raise ValueError("Per-ID or project cap prevents new reservation")
        db.execute("INSERT INTO attempts VALUES(?,?,?,?,?,NULL)",
                   (row["id"], variant, held, held, canonical(meta)))
        db.commit()
        return meta
    finally:
        if db.in_transaction:
            db.rollback()


def settle(db, meta, result):
    held = meta["reserved_micro_rub"]
    charge = held
    if result["billing_verified"]:
        charge = provider.micro_rub(Decimal(result["cost_rub"]))
    elif result.get("billing_bound_breach"):
        charge = max(held, provider.micro_rub(Decimal(result["observed_cost"])))
    updated = db.execute("UPDATE attempts SET exposure=?,result=? WHERE id=? AND variant=? AND result IS NULL",
                         (charge, canonical(result), meta["id"], meta["variant"]))
    if updated.rowcount != 1:
        raise ValueError("Terminal event has no unique reservation")


def load_frozen():
    inputs = (OUT / "inputs.jsonl").read_bytes()
    catalog = json.loads((OUT / "catalog.json").read_text(encoding="utf-8"))
    if catalog != frozen_catalog(inputs, catalog["terms"]):
        raise ValueError("Frozen cohort, request template or budget changed")
    return [json.loads(line) for line in inputs.splitlines()], catalog["terms"]


def run(workers):
    verify_dispatch()
    rows, frozen = load_frozen()
    _, terms = preflight()
    if terms != frozen:
        raise ValueError("Current route price differs from frozen ceiling")
    token = provider.read_api_key(ROOT / ".env")
    remaining, _ = provider.key_remaining(token, 20)
    with closing(open_ledger()) as db, ThreadPoolExecutor(max_workers=workers) as pool:
        baseline = db.execute("SELECT COALESCE(SUM(exposure),0) FROM attempts").fetchone()[0]
        pending = {}
        failure = None
        done = db.execute("SELECT COUNT(result) FROM attempts").fetchone()[0]
        started = db.execute("SELECT COUNT(*) FROM attempts").fetchone()[0]
        early = [json.loads(result) for (result,) in db.execute(
            "SELECT result FROM attempts WHERE result IS NOT NULL ORDER BY json_extract(request, '$.submitted_utc') LIMIT 12")]
        early_scored = sum(result["status"] == "scored" for result in early)
        consecutive_429 = 0
        if done >= 12 and not early_scored:
            raise ValueError("Zero useful scores in the first 12 completed attempts")

        def finish(futures):
            nonlocal done, failure, early_scored, consecutive_429
            for future in futures:
                meta = pending.pop(future)
                result = future.result()
                settle(db, meta, result)
                done += 1
                if result["status"] == "unexpected_model":
                    failure = "Actual model snapshot differed from the frozen model"
                if result.get("billing_bound_breach"):
                    failure = "A billed response exceeded its conservative reservation"
                if result.get("http_status") in {400, 401, 402, 403, 404, 422}:
                    failure = f"Provider rejected the frozen request with HTTP {result['http_status']}"
                consecutive_429 = consecutive_429 + 1 if result.get("http_status") == 429 else 0
                if consecutive_429 >= 3:
                    failure = "Provider repeatedly rate-limited the frozen requests"
                if done <= 12:
                    early_scored += int(result["status"] == "scored")
                if done == 12 and not early_scored:
                    failure = "Zero useful scores in the first 12 completed attempts"
                if done % 100 == 0:
                    total = db.execute("SELECT SUM(exposure) FROM attempts").fetchone()[0]
                    print(f"{done}/4000 terminal, {total / 1e6:.3f} RUB confirmed or held", flush=True)

        try:
            for row in rows:
                if failure:
                    break
                for variant in INSTRUCTIONS:
                    if started >= 12 and done < 12 and pending:
                        finish(wait(pending).done)
                    if len(pending) >= workers:
                        finish(wait(pending, return_when=FIRST_COMPLETED).done)
                    if failure:
                        break
                    if remaining is not None:
                        used = db.execute("SELECT COALESCE(SUM(exposure),0) FROM attempts").fetchone()[0] - baseline
                        if used + provider.reservation(terms) > remaining:
                            raise ValueError("Key allowance prevents new reservation")
                    body = payload(row["user_json"], variant)
                    meta = reserve(db, row, variant, terms, body)
                    if meta:
                        started += 1
                        pending[pool.submit(collect, body, variant, token, terms)] = meta
        finally:
            finish(wait(pending).done)
    if failure:
        raise ValueError(failure)


def replay():
    rows, _ = load_frozen()
    with closing(open_ledger()) as db:
        logged = {(ident, variant): (json.loads(request), json.loads(result) if result else None, exposure)
                  for ident, variant, request, result, exposure in db.execute(
                      "SELECT id,variant,request,result,exposure FROM attempts")}
    scores, responses = [], []
    for row in rows:
        output = {"id": row["id"], "group": row["group"]}
        for variant in INSTRUCTIONS:
            key = row["id"], variant
            if key not in logged:
                result = {"status": "unattempted"}
            else:
                meta, result, exposure = logged[key]
                result = result or {"status": "reserved_without_terminal"}
                if (meta["user_sha256"] != row["user_sha256"]
                        or meta["input_sha256"] != sha(canonical(payload(row["user_json"], variant)).encode())):
                    raise ValueError("Frozen request byte parity failed")
                if result["status"] == "scored" and validate(result["visible_response"], variant) != result["value"]:
                    raise ValueError("Ledger score differs from visible response")
                responses.append({**meta, **result, "exposure_micro_rub": exposure})
            output[variant], output[variant + "_status"] = result.get("value"), result["status"]
        scores.append(output)
    (OUT / "responses.jsonl").write_bytes(jsonl_bytes(responses))
    with (OUT / "predictions.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(scores[0]))
        writer.writeheader()
        writer.writerows(scores)
    print(f"{len(scores)} predictions, {len(responses)} counted attempts", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "run", "replay"))
    parser.add_argument("--workers", type=int, default=12, choices=range(1, 13))
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.command == "prepare":
        prepare()
    elif args.command == "replay":
        replay()
    else:
        lock = OUT / "run.lock"
        lock.touch(exist_ok=False)
        try:
            run(args.workers)
        finally:
            lock.unlink()
            replay()


if __name__ == "__main__":
    main()
