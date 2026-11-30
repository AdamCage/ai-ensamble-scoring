"""Frozen Taiwan local LLM contract, input export and response validation."""

import hashlib
import json

import pandas as pd

from research.llm import MODELS, canonical, fraction

from .features import (
    BILL_COLUMNS, FEATURE_COLUMNS, PAYMENT_COLUMNS, RAW_COLUMNS, STATUS_COLUMNS,
    build_features, expert_score, raw_view,
)

VERSION = "taiwan-next-month-default-v3"
RUNNER = "local"
FIELDS = tuple(RAW_COLUMNS) + tuple(FEATURE_COLUMNS)
VARIANTS = {f"{model}/{form}": (model, form) for model in MODELS for form in ("json", "text")}
OPTIONS = {"temperature": 0, "seed": 20261130, "num_predict": 128, "num_ctx": 4096}
REASON = "insufficient_evidence"
SYSTEM = """Rank one existing Taiwan credit card account by relative risk of payment
default next month, using only financial observations available at this snapshot.
The history has six monthly observations from September to April. PAY_0 is the
latest status, then PAY_2 through PAY_6 from recent to old. Positive status codes
are months delayed, with 9 meaning 9 or more. Code -1 is timely. Codes -2 and 0
are undocumented. Derived delay fields count recorded positive delays and treat
nonpositive codes as zero recorded positive delay. Recency 6 means no recorded
positive delay in the six months. BILL_AMT1 through
BILL_AMT6 are monthly billed balances and PAY_AMT1 through PAY_AMT6 are monthly
payments, both recent to old. LIMIT_BAL is the credit limit. Monetary values use
the same original currency. A negative bill is a credit balance. Null means
unknown. Ratios are fractions. Utilization is bill divided by credit limit,
clipped below at zero except for net utilization. Coverage is payment divided
by the preceding positive bill. Payment effort is payment divided by limit.
Derived fields summarize the same financial facts. Avoid double-counting them.
Consider the recency, severity and persistence of arrears, ability to repay
relative to bills, and utilization relative to the limit. Net utilization can be
negative, and utilization can exceed one. High utilization alone is weaker than
recent arrears.
Use any supplied values in either section. Give an integer score from 0 to 100,
where higher is higher relative risk: 0 minimal, 25 low, 50 moderate, 75 high,
100 extreme. The score is ordinal, not a probability.
Every observation sent to you has already passed a minimum financial-input
check. Give the best rank score available from the supplied data even when
some fields are null. Return exactly one JSON object with status scored,
risk_score as an integer, reason null, and factors as up to three distinct
known-value field keys used in the assessment."""
def response_schema(status, score, factors, reason):
    return {
        "type": "object", "additionalProperties": False,
        "required": ["status", "risk_score", "factors", "reason"],
        "properties": {
            "status": {"enum": [status]}, "risk_score": score, "factors": factors, "reason": reason,
        },
    }


SCHEMA = response_schema(
    "scored", {"type": "integer", "minimum": 0, "maximum": 100},
    {"type": "array", "maxItems": 3, "items": {"enum": list(FIELDS)}}, {"type": "null"},
)


def has_minimum_evidence(fields):
    status = sum(fields[key] is not None for key in STATUS_COLUMNS) >= 2
    exposure = fields["LIMIT_BAL"] is not None and sum(fields[key] is not None for key in BILL_COLUMNS) >= 2
    repayment = any(
        fields[payment] is not None and fields[bill] is not None and fields[bill] > 0
        for payment, bill in zip(PAYMENT_COLUMNS[:5], BILL_COLUMNS[1:], strict=True)
    )
    return sum((status, exposure, repayment)) >= 2


def observations(path):
    frame = pd.read_csv(path, usecols=["id", *RAW_COLUMNS], dtype={"id": "string"})
    if frame.id.isna().any() or frame.id.duplicated().any():
        raise ValueError("Expected distinct nonmissing stable observation IDs")
    derived = build_features(frame)
    facts = pd.concat([raw_view(frame), derived], axis=1)
    if tuple(facts.columns) != FIELDS:
        raise ValueError("FE and prompt whitelists differ")
    for identifier, expert, row in zip(
        frame.id, expert_score(derived), facts.to_dict(orient="records"), strict=True
    ):
        cleaned = {
            key: None if pd.isna(value) else int(value) if int(value) == value else float(value)
            for key, value in row.items()
        }
        yield {"id": str(identifier), "expert": fraction(expert), "fields": cleaned}


def render(record, variant):
    model, form = VARIANTS[variant]
    fields = record["fields"]
    if tuple(fields) != FIELDS:
        raise ValueError("Observation does not match the ordered whitelist")
    raw = {name: fields[name] for name in RAW_COLUMNS}
    derived = {name: fields[name] for name in FEATURE_COLUMNS}
    if form == "json":
        user = canonical({"raw": raw, "derived": derived})
    else:
        raw_text = " ".join(f"{key}={canonical(value)}" for key, value in raw.items())
        derived_text = " ".join(f"{key}={canonical(value)}" for key, value in derived.items())
        user = f"raw\n{raw_text}\nderived\n{derived_text}"
    payload = {
        "model": model, "options": OPTIONS, "stream": False, "think": False,
        "format": SCHEMA, "keep_alive": "5m",
        "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}],
    }
    digest = hashlib.sha256(canonical([VERSION, MODELS[model], payload]).encode()).hexdigest()
    return payload, digest


def validate(value, fields):
    if not isinstance(value, dict) or set(value) != {"status", "risk_score", "factors", "reason"}:
        raise ValueError("Invalid response shape")
    if value == {"status": "abstain", "risk_score": None, "factors": [], "reason": REASON}:
        return value
    score, factors = value["risk_score"], value["factors"]
    if (
        value["status"] == "scored" and value["reason"] is None
        and type(score) is int and 0 <= score <= 100 and isinstance(factors, list)
        and len(factors) <= 3
        and all(isinstance(field, str) and field in fields and fields[field] is not None for field in factors)
        and len(set(factors)) == len(factors)
    ):
        return value
    raise ValueError("Invalid response contents")


def loads(text):
    def unique(pairs):
        response = dict(pairs)
        if len(response) != len(pairs):
            raise ValueError("Duplicate response keys")
        return response

    return json.loads(text, object_pairs_hook=unique)
