"""Frozen Home Credit zero-shot rendering and replay. No network or outcome access."""

import argparse
import hashlib
import json
import math
import sqlite3
import statistics
from contextlib import closing
from pathlib import Path

VERSION = "home-credit-payment-difficulties-v3"
ABSTAIN_REASON = "insufficient_evidence"
FIELDS = {
    "AMT_INCOME_TOTAL": "Reported income (source units)",
    "AMT_CREDIT": "Loan amount in the formulated credit offer (source units)",
    "AMT_ANNUITY": "Loan annuity (source units)",
    "AMT_GOODS_PRICE": "Price of goods financed (source units)",
    "NAME_CONTRACT_TYPE": "Contract type in the formulated credit offer (cash or revolving)",
    "DAYS_EMPLOYED": "Employment start in days relative to application (nonpositive)",
    "CNT_FAM_MEMBERS": "Number of household members (count)",
    "annuity_to_income": "Loan annuity / reported income (ratio in source units)",
    "credit_to_income": "Loan amount / reported income (ratio in source units)",
    "credit_to_goods_price": "Loan amount / goods price (ratio in source units)",
    "employment_tenure_years": "Employment tenure (years)",
    "household_member_count": "Number of household members (count)",
    "income_per_household_member": "Reported income / household member count (source income units)",
    "contract_type": "Contract type in the formulated credit offer (cash or revolving)",
}
MODELS = {
    "gemma3:4b": "a2af6cc3eb7fa8be8504abaf9b04e88f17a119ec3f04a3addf55f92841195f5a",
    "gemma4:e4b": "c6eb396dbd5992bbe3f5cdb947e8bbc0ee413d7c17e2beaae69f5d569cf982eb",
}
OPTIONS = {"temperature": 0, "seed": 20261130, "num_predict": 256, "num_ctx": 4096}
SYSTEM = """You rank the relative risk of payment difficulties for one loan application
from the facts available once the credit offer has been formulated and before the
outcome occurs. The exact event threshold and horizon are unspecified.
Use only the supplied financial observations. A missing value is unknown.
Consider the loan amount and annuity relative to reported income, and the amount
financed relative to the goods price. Context from tenure, household resources
and contract type may qualify those signals. The time bases of the source amounts are
unspecified. Use the ratios as supplied and avoid interpreting them as monthly
debt-to-income ratios or presuming a standard currency or underwriting cutoff.
Raw and derived fields can represent the same fact. Avoid double-counting it.
Use an integer score between 0 and 100: higher means higher relative risk.
This is an ordinal score, not a probability. Use the range to distinguish
risk levels: 0 is minimal, 25 low, 50 moderate, 75 high, 100 extreme.
Output exactly one JSON object. Include status, risk_score, factors and reason.
If there is enough evidence, use status "scored", an integer risk_score,
reason null and up to three distinct field keys used in the assessment as factors.
Only cite supplied fields with non-missing values. If evidence is insufficient,
use status "abstain", risk_score null, an empty factors array and reason
"insufficient_evidence"."""
VARIANTS = {
    f"{model}/{form}": (model, form)
    for form in ("json", "text")
    for model in MODELS
}
PRIMARY = tuple(variant for variant in VARIANTS if variant.endswith("/json"))
EXTERNAL_MODELS = {
    "openai/gpt-4.1-mini": "openai",
    "google/gemini-3.1-flash-lite": "google-ai-studio",
}
EXTERNAL_VARIANTS = {
    f"{model}/{form}": (model, form)
    for form in ("json", "text")
    for model in EXTERNAL_MODELS
}
ROUTERAI_VERSION = VERSION + "-routerai-v2"
MAX_COMPLETION_TOKENS = 256
STATUSES = {
    "scored", "abstain", "invalid_response", "timeout", "transport_error",
    "provider_refusal", "input_missing", "budget_exhausted", "reserved",
}


def canonical(value):
    return json.dumps(value, ensure_ascii=True, separators=(",", ":"), allow_nan=False)


def fraction(value):
    if type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError("Expert score must be a finite number in [0,1]")
    return value


def render(record, variant):
    routerai = variant in EXTERNAL_VARIANTS
    model, form = (EXTERNAL_VARIANTS if routerai else VARIANTS)[variant]
    supplied = record["features"]
    if supplied.keys() != FIELDS.keys():
        raise ValueError("Features must match the frozen whitelist")
    features = {key: supplied[key] for key in FIELDS}
    for key, value in features.items():
        if value is None:
            continue
        if key in {"contract_type", "NAME_CONTRACT_TYPE"}:
            if value not in ("cash", "revolving"):
                raise ValueError("Invalid contract type")
        elif type(value) not in (int, float) or not math.isfinite(value):
            raise ValueError("Each observation must be finite numeric or null")
    dictionary = "\n".join(f"{key}: {label}" for key, label in FIELDS.items())
    if form == "json":
        observation = canonical(features)
    else:
        observation = "\n".join(
            f"{key}: {'unknown' if value is None else canonical(value)}"
            for key, value in features.items()
        )
    user = f"Field definitions:\n{dictionary}\n\nObservation:\n{observation}\n\nReturn the risk assessment."
    response_schema = {
        "type": "object",
        "additionalProperties": False,
        "required": ["status", "risk_score", "factors", "reason"],
        "properties": {
            "status": {"enum": ["scored", "abstain"]},
            "risk_score": {"anyOf": [{"type": "integer", "minimum": 0, "maximum": 100}, {"type": "null"}]},
            "reason": {"enum": [ABSTAIN_REASON, None]},
            "factors": {
                "type": "array", "maxItems": 3,
                "items": {"enum": list(FIELDS)},
            },
        },
    }
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]
    if routerai:
        payload = {
            "model": model, "messages": messages, "stream": False, "temperature": 0,
            "max_tokens": MAX_COMPLETION_TOKENS,
            "provider": {
                "only": [EXTERNAL_MODELS[model]], "allow_fallbacks": False,
            },
            "response_format": {"type": "json_object"},
        }
        digest = hashlib.sha256(canonical([ROUTERAI_VERSION, payload]).encode()).hexdigest()
        return payload, digest
    payload = {
        "model": model,
        "messages": messages,
        "options": OPTIONS,
        "stream": False,
        "format": response_schema,
        "think": False,
    }
    digest = hashlib.sha256(canonical([VERSION, MODELS[model], payload]).encode()).hexdigest()
    return payload, digest


def validate(value, features=None):
    if not isinstance(value, dict) or set(value) != {"status", "risk_score", "factors", "reason"}:
        raise ValueError("Invalid response fields")
    status, score, factors = (value[key] for key in ("status", "risk_score", "factors"))
    if status == "abstain" and score is None and factors == [] and value["reason"] == ABSTAIN_REASON:
        return value
    available = FIELDS if features is None else {key for key, v in features.items() if v is not None}
    if (
        status == "scored" and type(score) is int and 0 <= score <= 100 and value["reason"] is None
        and isinstance(factors, list) and len(factors) <= 3
        and all(isinstance(key, str) and key in available for key in factors)
        and len(set(factors)) == len(factors)
    ):
        return value
    raise ValueError("Invalid response content")


def variants_for(runner):
    return {"local": VARIANTS, "routerai": EXTERNAL_VARIANTS}[runner]


def replay(records, attempts, runner="local"):
    variants = variants_for(runner)
    by_id = {}
    for row in records:
        identifier = row["observation_id"]
        if identifier in by_id:
            raise ValueError("Duplicate observation")
        by_id[identifier] = row
    scores = {identifier: {} for identifier in by_id}
    external = {identifier: 0 for identifier in by_id}
    total = {identifier: 0 for identifier in by_id}
    for row in attempts:
        identifier = row["observation_id"]
        if identifier not in by_id:
            continue
        if row.get("counted", True):
            total[identifier] += 1
            if total[identifier] > 5:
                raise ValueError("Global attempt limit exceeded")
        if row["external"] and row.get("counted", True):
            external[identifier] += 1
            if external[identifier] > 5:
                raise ValueError("Global external attempt limit exceeded")
        status, variant = row["status"], row["variant"]
        if status not in STATUSES or variant not in variants:
            raise ValueError("Unknown attempt status or variant")
        _, digest = render(by_id[identifier], variant)
        if row["input_hash"] != digest:
            raise ValueError("Attempt is not tied to the frozen input")
        if status in {"scored", "abstain"}:
            response = validate(row["response"], by_id[identifier]["features"])
            if response["status"] != status:
                raise ValueError("Attempt status conflicts with response")
            if scores[identifier].get(variant) is None and status == "scored":
                scores[identifier][variant] = response["risk_score"] / 100
    for identifier, record in by_id.items():
        expert = fraction(record["expert_score"])
        components = {variant: scores[identifier].get(variant) for variant in variants}
        output = {
            "observation_id": identifier, "expert": expert, "runner": runner,
            "attempts": total[identifier], "external_attempts": external[identifier],
        }
        output["components"] = components
        output["components_fallback"] = {
            key: value if value is not None else expert for key, value in components.items()
        }
        for form in ("json", "text"):
            valid = [components[variant] for variant in variants if variant.endswith("/" + form)]
            paired = all(value is not None for value in valid)
            mean = statistics.mean(valid) if paired else None
            output[form] = {
                "mean_valid": mean,
                "mean_fallback": mean if paired else expert,
                "mean_quorum_one": statistics.mean([v for v in valid if v is not None])
                if any(v is not None for v in valid) else expert,
                "vote_valid": sum(v >= 0.5 for v in valid) / 2 if paired else None,
                "vote_fallback": sum(v >= 0.5 for v in valid) / 2 if paired else int(expert >= 0.5),
                "spread": abs(valid[0] - valid[1]) if paired else None,
            }
        yield output


def read_jsonl(path):
    with path.open(encoding="utf-8-sig") as file:
        for line in file:
            if line.strip():
                yield json.loads(line)


def read_events(path):
    if path.suffix != ".sqlite3":
        yield from read_jsonl(path)
        return
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as connection:
        for (payload,) in connection.execute("SELECT payload FROM events ORDER BY seq"):
            yield json.loads(payload)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("observations", type=Path)
    parser.add_argument("attempts", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--runner", choices=("local", "routerai"), default="local")
    args = parser.parse_args()
    rows = list(replay(read_jsonl(args.observations), read_events(args.attempts), args.runner))
    args.out.write_text("".join(canonical(row) + "\n" for row in rows), encoding="utf-8")


if __name__ == "__main__":
    main()
