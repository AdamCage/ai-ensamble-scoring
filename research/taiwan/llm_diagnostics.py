"""Summarize Taiwan LLM operations and agreement from blinded artifacts."""

import argparse
from collections import Counter
from itertools import combinations
from pathlib import Path

import pandas as pd

from research.llm import canonical, read_events, read_jsonl

from .llm import VARIANTS
from .llm_ollama import LEDGER


def analyze(predictions, events):
    rows = list(predictions)
    if not rows:
        raise ValueError("No predictions")
    identifiers = {row["observation_id"] for row in rows}
    terminal = {}
    charged = 0
    for event in events:
        identifier, variant = event["observation_id"], event["variant"]
        if identifier in identifiers and not event["counted"]:
            terminal[(identifier, variant)] = event
            charged += event.get("cost_rub", 0)
    components = pd.DataFrame.from_records([row["components"] for row in rows]).astype(float)
    components.index = [row["observation_id"] for row in rows]
    ensemble = pd.DataFrame.from_records([
        {form: row[form]["mean_valid"] for form in ("json", "text")} for row in rows
    ]).astype(float)
    ensemble.index = components.index
    score_matrix = pd.concat([components, ensemble.rename(columns=lambda form: f"ensemble/{form}")], axis=1)
    operational = {}
    for variant in VARIANTS:
        metrics = pd.DataFrame([event for (_, key), event in terminal.items() if key == variant])
        latency = metrics.get("latency_ms", pd.Series(dtype=float)).dropna()
        usage = metrics.reindex(columns=["prompt_tokens", "output_tokens"]).sum().fillna(0)
        status = pd.Series([row["statuses"][variant] for row in rows])
        values = components[variant].dropna()
        unique_counts = values.value_counts()
        reasons = Counter(
            event.get("reason") or (event.get("response") or {}).get("reason")
            for (_, key), event in terminal.items() if key == variant
        )
        factors = Counter(
            factor for (_, key), event in terminal.items() if key == variant
            for factor in (event.get("response") or {}).get("factors", [])
        )
        operational[variant] = {
            "status_counts": status.value_counts().to_dict(),
            "valid_rate": float(components[variant].notna().mean()),
            "schema_valid_rate": float(status.isin(["scored", "abstain"]).mean()),
            "insufficient_input_rate": float(status.eq("input_missing").mean()),
            "p50_ms": float(latency.quantile(0.5)) if len(latency) else None,
            "p95_ms": float(latency.quantile(0.95)) if len(latency) else None,
            "prompt_tokens": int(usage["prompt_tokens"]), "output_tokens": int(usage["output_tokens"]),
            "distinct_scores": len(unique_counts),
            "share_in_score_ties": float(unique_counts[unique_counts > 1].sum() / len(values)) if len(values) else None,
            "reason_counts": {reason: count for reason, count in sorted(reasons.items(), key=lambda item: str(item[0]))
                              if reason is not None},
            "stated_factor_counts": dict(sorted(factors.items())),
        }
    agreement = []
    for a, b in combinations(score_matrix.columns, 2):
        pair = score_matrix[[a, b]].dropna()
        result = {"a": a, "b": b, "paired_count": len(pair)}
        if len(pair):
            quota = max(1, round(0.10 * len(pair)))
            left = set(pair.sort_index().sort_values(a, ascending=False, kind="stable").head(quota).index)
            right = set(pair.sort_index().sort_values(b, ascending=False, kind="stable").head(quota).index)
            result.update(
                exact_match=float(pair[a].eq(pair[b]).mean()),
                mean_abs_gap=float(pair[a].sub(pair[b]).abs().mean()),
                top_decile_overlap=len(left & right) / quota,
            )
            for name in ("spearman", "kendall"):
                result[name] = (
                    float(pair[a].corr(pair[b], method=name))
                    if min(pair[a].nunique(), pair[b].nunique()) > 1 else None
                )
        agreement.append(result)
    return {
        "observations": len(rows), "cost_rub": charged, "external_attempts": 0,
        "local_attempts": sum(row["attempts"] for row in rows),
        "operational": operational, "pairwise_agreement": agreement,
        "ensemble_coverage": {form: float(ensemble[form].notna().mean()) for form in ensemble},
        "ensemble_fallback_rate": {form: float(ensemble[form].isna().mean()) for form in ensemble},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    result = analyze(read_jsonl(args.predictions), read_events(LEDGER))
    args.out.write_text(canonical(result) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
