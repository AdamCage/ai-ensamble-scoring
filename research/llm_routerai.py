"""RouterAI batch scoring on a confirmed external-only cohort."""

import argparse
import hashlib
import json
import math
import os
import re
import sqlite3
import time
import urllib.error
import urllib.request
from contextlib import closing
from datetime import datetime, timedelta, timezone
from decimal import Decimal, ROUND_CEILING
from pathlib import Path

if __package__:
    from .llm import (EXTERNAL_MODELS, EXTERNAL_VARIANTS, FIELDS, MAX_COMPLETION_TOKENS,
                      ROUTERAI_VERSION, canonical, fraction, read_events, render, validate)
    from .llm_ollama import JOURNAL, OPENER, append
else:
    from llm import (EXTERNAL_MODELS, EXTERNAL_VARIANTS, FIELDS, MAX_COMPLETION_TOKENS,
                     ROUTERAI_VERSION, canonical, fraction, read_events, render, validate)
    from llm_ollama import JOURNAL, OPENER, append

URL = "https://routerai.ru/api/v1/chat/completions"
API = "https://routerai.ru/api/v1"
KEY_NAME = "ROUTERAI_API_KEY"
MICRO_PER_RUB = 1_000_000
BUDGET = 1500 * MICRO_PER_RUB
# Public rates rounded up to micro-RUB/token. Output includes reasoning.
PUBLIC_FLOORS = {"openai/gpt-4.1-mini": (42, 171), "google/gemini-3.1-flash-lite": (26, 160)}
# Public model pages report 1M context. Use the full rounded-up context in planning
# until an enforceable tighter billable-input cap has been verified.
CONTEXT_RESERVE = 1_100_000
NO_PRICE = "RouterAI route tariff or token bounds could not be verified"
IDENTIFIER = re.compile(r"[A-Za-z0-9._:/-]{1,140}")
DEFAULT_CEILINGS = {
    "openai/gpt-4.1-mini": (60, 180, 33_000, 1_300_000),
    "google/gemini-3.1-flash-lite": (45, 350, 66_000, 1_700_000),
}


def safe_identifier(value):
    return value if isinstance(value, str) and IDENTIFIER.fullmatch(value) else None


def create_approved_scope(snapshot):
    models = {}
    for model, (prompt, output, max_output, fixed) in DEFAULT_CEILINGS.items():
        models[model] = {
            "provider": EXTERNAL_MODELS[model], "returned_model": model,
            "billing_bound_source": f"{API}/models/{model}/endpoints",
            "prompt_micro_per_token": prompt, "output_micro_per_token": output,
            "fixed_micro_per_request": fixed, "max_prompt_tokens": CONTEXT_RESERVE,
            "max_output_tokens": max_output,
        }
    return {
        "external_data_approved": True,
        "fields": list(FIELDS), "template_version": ROUTERAI_VERSION,
        "observations_sha256": hashlib.sha256(snapshot).hexdigest(),
        "tariff_valid_until_utc": (datetime.now(timezone.utc) + timedelta(days=1)).isoformat(),
        "models": models,
    }


def load_scope(path, observations):
    scope = json.loads(path.read_text(encoding="utf-8-sig"))
    if scope["external_data_approved"] is not True or scope["fields"] != list(FIELDS):
        raise ValueError("Scope does not admit the frozen data fields")
    if scope["observations_sha256"] != hashlib.sha256(observations).hexdigest():
        raise ValueError("Observations differ from the approved snapshot")
    if scope["template_version"] != ROUTERAI_VERSION:
        raise ValueError("Scope and prompt versions differ")
    check_expiry(scope)
    if set(scope["models"]) != set(EXTERNAL_MODELS):
        raise ValueError("Tariff scope must cover both frozen models")
    for model, terms in scope["models"].items():
        if terms["provider"] != EXTERNAL_MODELS[model] or not terms["billing_bound_source"]:
            raise ValueError("Pinned route or verified tariff basis is missing")
        for key, floor in zip(
            ("prompt_micro_per_token", "output_micro_per_token", "max_prompt_tokens", "max_output_tokens",
             "fixed_micro_per_request"),
            (*PUBLIC_FLOORS[model], CONTEXT_RESERVE, MAX_COMPLETION_TOKENS, 0), strict=True,
        ):
            if type(terms[key]) is not int or terms[key] < floor:
                raise ValueError("A tariff or billable quantity ceiling is missing or below its floor")
        if safe_identifier(terms["returned_model"]) is None:
            raise ValueError("Expected RouterAI model identifier is missing")
    return scope


def check_expiry(scope):
    expires = datetime.fromisoformat(scope["tariff_valid_until_utc"])
    if expires.tzinfo is None or expires <= datetime.now(timezone.utc):
        raise ValueError("The billing ceilings are expired or lack a timezone")


def reservation(terms):
    return (
        terms["prompt_micro_per_token"] * terms["max_prompt_tokens"]
        + terms["output_micro_per_token"] * terms["max_output_tokens"]
        + terms["fixed_micro_per_request"]
    )


def read_api_key(dotenv):
    key = os.getenv(KEY_NAME)
    if not key and dotenv is not None:
        for line in dotenv.read_text(encoding="utf-8-sig").splitlines():
            name, sep, value = line.partition("=")
            if sep and name.strip().removeprefix("export ").strip() == KEY_NAME:
                key = value.strip()
                if len(key) >= 2 and key[0] == key[-1] and key[0] in ("'", '"'):
                    key = key[1:-1]
                break
    if not key or not key.isascii() or any(char.isspace() for char in key):
        raise ValueError("RouterAI API authentication is missing or invalid")
    return key


def post(payload, token, timeout):
    outgoing = urllib.request.Request(
        URL, data=canonical(payload).encode(),
        headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
    )
    with OPENER.open(outgoing, timeout=timeout) as response:
        obj = json.load(response, parse_float=Decimal)
        if isinstance(obj, dict):
            obj["_header_generation_id"] = safe_identifier(response.headers.get("X-Generation-Id"))
            obj["_header_request_id"] = safe_identifier(response.headers.get("X-Request-Id"))
        return obj


def get_json(path, timeout, token=None):
    headers = {"Authorization": f"Bearer {token}"} if token is not None else {}
    outgoing = urllib.request.Request(API + path, headers=headers)
    with OPENER.open(outgoing, timeout=timeout) as response:
        return json.load(response, parse_float=Decimal)


def nonnegative_number(value):
    if type(value) not in (int, float, Decimal):
        raise ValueError("Expected numeric RUB value or rate")
    number = Decimal(str(value))
    if not number.is_finite() or number < 0:
        raise ValueError("Expected finite nonnegative RUB value or rate")
    return number


def micro_rub(value):
    return int((nonnegative_number(value) * MICRO_PER_RUB).to_integral_value(rounding=ROUND_CEILING))


def live_route_bound(model, terms, timeout):
    entry = get_json(f"/models/{model}/endpoints", timeout)["data"]
    if entry["id"] != model:
        raise ValueError(NO_PRICE)
    route, = [endpoint for endpoint in entry["endpoints"] if endpoint["tag"] == terms["provider"]]
    if route["status"] != 0 or route["variable_pricings"] != []:
        raise ValueError(NO_PRICE)
    if not {"max_tokens", "temperature", "response_format"} <= set(route["supported_parameters"]):
        raise ValueError(NO_PRICE)
    prices, units = route["pricing"], route["pricing_units"]
    if not {"prompt", "completion"} <= prices.keys() or prices.keys() != units.keys():
        raise ValueError(NO_PRICE)
    input_price = Decimal(0)
    output_price = Decimal(0)
    fixed_price = Decimal(0)
    for kind, raw_rate in prices.items():
        rate = nonnegative_number(raw_rate)
        if units[kind] == "request":
            # Include even the published web-search fee once although no tool is enabled.
            fixed_price += rate
        elif units[kind] != "token":
            raise ValueError(NO_PRICE)
        elif kind in {"prompt", "input_cache_read", "input_cache_write"}:
            input_price += rate
        elif kind in {"completion", "internal_reasoning"}:
            output_price += rate
        elif kind not in {"audio", "image", "input_audio_cache"}:
            raise ValueError(NO_PRICE)
    context = route["context_length"]
    output = route["max_completion_tokens"]
    if type(context) is not int or type(output) is not int or context <= 0 or output < MAX_COMPLETION_TOKENS:
        raise ValueError(NO_PRICE)
    verified = {
        "prompt_micro_per_token": micro_rub(input_price), "output_micro_per_token": micro_rub(output_price),
        "fixed_micro_per_request": micro_rub(fixed_price),
        "max_prompt_tokens": context, "max_output_tokens": output,
    }
    if any(ceiling > terms[key] for key, ceiling in verified.items()):
        raise ValueError(NO_PRICE)
    return verified


def key_remaining(token, timeout):
    key = get_json("/key", timeout, token)["data"]
    limit = nonnegative_number(key["limit"])
    if limit == 0:
        remaining_value = key["limit_remaining"]
        if remaining_value is None or Decimal(str(remaining_value)) in (0, -nonnegative_number(key["usage_monthly"])):
            return None, None
        raise ValueError("Inconsistent remaining allowance for an unlimited key")
    remaining = nonnegative_number(key["limit_remaining"])
    usage = nonnegative_number(key["usage_monthly"])
    reset = key["limit_reset"]
    if limit <= 0 or remaining > limit:
        raise ValueError("Expected a limited RouterAI key with consistent billed usage")
    # A reset can replenish the allowance after the last preflight check.
    # Near any Moscow midnight use the full key limit as a conservative allowance.
    if reset not in {"day", "daily", "week", "weekly", "month", "monthly"}:
        raise ValueError("RouterAI key reset interval is unrecognized")
    if reset in {"month", "monthly"} and abs(max(limit - usage, 0) - remaining) > Decimal("0.01"):
        raise ValueError("RouterAI monthly key usage and remaining allowance disagree")
    now = datetime.now(timezone(timedelta(hours=3)))
    midnight = (now + timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0)
    window_allowance = limit if (midnight - now).total_seconds() <= 2 * timeout + 60 else remaining
    return micro_rub(remaining), micro_rub(window_allowance)


def collect(payload, features, terms, token, timeout, validate_response=validate):
    start = time.monotonic()
    result = {
        "status": "invalid_response", "http_status": None, "response": None,
        "cost_rub": None, "billing_verified": False,
    }
    try:
        returned = post(payload, token, timeout)
        result["http_status"] = 200
        # Capture receipt identifiers before parsing optional usage, including upstream error envelopes.
        if isinstance(returned, dict):
            result.update(request_id=safe_identifier(returned.get("id")) or returned.get("_header_generation_id"),
                          http_request_id=returned.get("_header_request_id"), returned_model=safe_identifier(returned.get("model")))
            error = returned.get("error")
            if isinstance(error, dict):
                result.update(status="provider_error", provider_error_code=safe_identifier(str(error.get("code",""))))
            if not isinstance(returned.get("usage"), dict):
                result["has_usage"] = False
        usage = returned["usage"]
        prompt = usage["prompt_tokens"]
        output = usage["completion_tokens"]
        cost = Decimal(str(usage["cost"]))
        model = safe_identifier(returned["model"])
        currency = usage.get("currency", returned.get("currency", "RUB"))
        if cost.is_finite() and cost >= 0:
            result.update(cost_reported=str(cost))
            if isinstance(currency, str) and currency.upper() == "RUB":
                result.update(cost_rub=str(cost), currency="RUB")
        result.update(
            request_id=safe_identifier(returned.get("id")) or returned.get("_header_generation_id"), returned_model=model,
            system_fingerprint=safe_identifier(returned.get("system_fingerprint")),
            prompt_tokens=prompt if type(prompt) is int and prompt >= 0 else None,
            output_tokens=output if type(output) is int and output >= 0 else None,
        )
        if (
            type(prompt) is int and 0 <= prompt <= terms["max_prompt_tokens"]
            and type(output) is int and 0 <= output <= terms["max_output_tokens"]
            and result["cost_rub"] is not None and cost * MICRO_PER_RUB <= reservation(terms)
        ):
            result.update(billing_verified=True)
            if model not in terms.get("returned_aliases", [terms["returned_model"]]):
                result.update(status="unexpected_model")
                result["latency_ms"] = round((time.monotonic() - start) * 1000)
                return result
            choice, = returned["choices"]
            result["done_reason"] = safe_identifier(choice["finish_reason"])
            message = choice["message"]
            if message.get("refusal") or choice["finish_reason"] == "content_filter":
                result["status"] = "provider_refusal"
            elif choice["finish_reason"] == "stop":
                try:
                    value = validate_response(json.loads(message["content"]), features)
                except (ValueError, KeyError, TypeError) as error:
                    result["validation_error"] = type(error).__name__ + ": " + str(error)[:160]
                    if terms.get("save_invalid") and isinstance(message.get("content"), str):
                        result["invalid_output"] = message["content"][:4000]
                    raise
                result.update(status=value["status"], response=value)
    except urllib.error.HTTPError as error:
        result.update(status="transport_error", http_status=error.code)
    except TimeoutError:
        result["status"] = "timeout"
    except urllib.error.URLError as error:
        result["status"] = "timeout" if isinstance(error.reason, TimeoutError) else "transport_error"
    except OSError:
        result["status"] = "transport_error"
    except (ValueError, KeyError, TypeError, ArithmeticError, AttributeError):
        pass
    result["latency_ms"] = round((time.monotonic() - start) * 1000)
    return result


def run(records, journal, scope, timeout, dotenv, require_key_backstop=False):
    seen = {}
    unsettled = {}
    spent = 0
    ids = {record["observation_id"] for record in records}
    if len(ids) != len(records) or any(type(identifier) is not str or not identifier for identifier in ids):
        raise ValueError("Expected unique nonempty stable pseudo-IDs")
    requests = {}
    for record in records:
        fraction(record["expert_score"])
        for variant in EXTERNAL_VARIANTS:
            requests[(record["observation_id"], variant)] = render(record, variant)
    for event in read_events(journal):
        identifier, variant = event["observation_id"], event["variant"]
        if event["external"]:
            attempt = (identifier, event["attempt_number"])
            if event.get("counted", True):
                held = event.get("reserved_micro_rub")
                if type(held) is not int or held <= 0 or attempt in unsettled:
                    raise ValueError("An external attempt has no unique auditable reservation")
                unsettled[attempt] = held
            elif event.get("billing_verified") is True:
                held = unsettled.pop(attempt)
                cost = Decimal(event["cost_rub"]) * MICRO_PER_RUB
                if not cost.is_finite() or not 0 <= cost <= held or event.get("currency") != "RUB":
                    raise ValueError("Confirmed expense violates its reservation")
                spent += int(cost.to_integral_value(rounding=ROUND_CEILING))
        if identifier in ids and not event["external"]:
            raise ValueError("An observation already belongs to the Ollama cohort")
        if identifier in ids:
            key = (identifier, variant)
            if requests[key][1] != event["input_hash"]:
                raise ValueError("The journaled request does not match the frozen input")
            seen[key] = seen.get(key, 0) + int(event.get("counted", True))
    if unsettled:
        return "billing_unverified"
    if spent > BUDGET:
        raise ValueError("Journaled expenses exceed 1500 RUB")
    max_final_request = max(reservation(terms) for terms in scope["models"].values())
    for record in records:
        identifier = record["observation_id"]
        used = sum(seen.get((identifier, variant), 0) for variant in EXTERNAL_VARIANTS)
        if used > 5:
            raise ValueError("A journaled observation exceeded five attempts")
        if all(value is None for value in record["features"].values()):
            continue
        for variant in EXTERNAL_VARIANTS:
            key = (identifier, variant)
            if key in seen or used >= 5:
                continue
            payload, digest = requests[key]
            model = payload["model"]
            terms = scope["models"][model]
            check_expiry(scope)
            verified_route = live_route_bound(model, terms, timeout)
            reserved = reservation(verified_route)
            if spent + reserved > BUDGET:
                return "budget_exhausted"
            token = read_api_key(dotenv)
            remaining, allowance = key_remaining(token, timeout)
            if require_key_backstop and (allowance is None or spent + allowance + max_final_request > BUDGET):
                return "key_budget_unsafe"
            if remaining is not None and remaining < reserved:
                return "key_budget_exhausted"
            check_expiry(scope)
            metadata = {
                "observation_id": identifier, "variant": variant, "external": True,
                "input_hash": digest, "template_version": ROUTERAI_VERSION, "model": model,
                "provider": terms["provider"], "tariff_ceiling": terms,
                "verified_route_upper": verified_route, "preflight_key_remaining_micro_rub": remaining,
                "preflight_final_request_reserve_micro_rub": max_final_request,
                "key_backstop_required": require_key_backstop,
                "attempt_number": used + 1, "utc": datetime.now(timezone.utc).isoformat(),
            }
            append(journal, dict(metadata, status="reserved", counted=True, reserved_micro_rub=reserved))
            used += 1
            result = collect(payload, record["features"], dict(terms, **verified_route), token, timeout)
            append(journal, dict(metadata, counted=False, **result))
            if not result["billing_verified"]:
                return "billing_unverified"
            spent += int((Decimal(result["cost_rub"]) * MICRO_PER_RUB).to_integral_value(rounding=ROUND_CEILING))
            if result["status"] == "invalid_response":
                return "invalid_response"
    return "complete"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("observations", type=Path)
    scope_args = parser.add_mutually_exclusive_group(required=True)
    scope_args.add_argument("--approved-scope", type=Path)
    scope_args.add_argument(
        "--create-approved-scope", type=Path,
        help="Create a manifest only after authorization to send this dataset and selected fields",
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--require-key-backstop", action="store_true")
    parser.add_argument("--dotenv", type=Path)
    parser.add_argument("--timeout", type=float, default=120)
    args = parser.parse_args()
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("--timeout must be finite and positive")
    snapshot = args.observations.read_bytes()
    if args.create_approved_scope:
        with args.create_approved_scope.open("x", encoding="utf-8") as file:
            file.write(canonical(create_approved_scope(snapshot)) + "\n")
        return
    scope = load_scope(args.approved_scope, snapshot)
    rows = [json.loads(line) for line in snapshot.decode("utf-8-sig").splitlines() if line.strip()]
    if not args.dry_run:
        with closing(sqlite3.connect(JOURNAL)) as connection, connection:
            connection.execute("CREATE TABLE IF NOT EXISTS events(seq INTEGER PRIMARY KEY, payload TEXT NOT NULL)")
        lock = JOURNAL.with_suffix(".lock")
        lock.touch(exist_ok=False)
        try:
            status = run(rows, JOURNAL, scope, args.timeout, args.dotenv, args.require_key_backstop)
        finally:
            lock.unlink()
        print(status)
        if status != "complete":
            raise SystemExit(2)
        return
    ids = set()
    scored = 0
    for row in rows:
        identifier = row["observation_id"]
        if not isinstance(identifier, str) or not identifier or identifier in ids:
            raise ValueError("Expected unique nonempty stable pseudo-IDs")
        ids.add(identifier)
        fraction(row["expert_score"])
        for variant in EXTERNAL_VARIANTS:
            render(row, variant)
        scored += any(value is not None for value in row["features"].values())
    full_row_reservation = 2 * sum(reservation(terms) for terms in scope["models"].values())
    print(canonical({
        "status": "dry_run", "observations": len(rows), "potential_calls": scored * len(EXTERNAL_VARIANTS),
        "project_cap_rub": 1500, "fresh_cohort_full_reservation_rub": str(
            Decimal(scored * full_row_reservation) / MICRO_PER_RUB
        ),
        "live_preflight": "Both the current route tariff and API-key spending limit are checked before POST",
    }))


if __name__ == "__main__":
    main()
