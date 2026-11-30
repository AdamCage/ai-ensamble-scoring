"""Reconcile each dispatched payload and billed response without reading fresh outcomes."""
import json
from collections import Counter
from decimal import Decimal

import pandas as pd

from research.llm import canonical
from research.taiwan.prepare import OUT
from research.taiwan_fresh.requests import MODEL, sha, validate
from research.taiwan_fresh.custody import FORMS, STORE, load


def build():
    catalog = load(STORE/"catalog.json")
    applications = {r["id"]:r for r in map(json.loads,(STORE/"inputs.jsonl").read_text(encoding="utf-8").splitlines())}
    responses = list(map(json.loads,(STORE/"responses.jsonl").read_text(encoding="utf-8").splitlines()))
    predictions = pd.read_csv(STORE/"predictions.csv",index_col="id")
    seen, old_budget = set(), load(OUT/"deepseek/budget_summary.json")
    if set(applications) != set(predictions.index) or not predictions.index.is_unique:
        raise ValueError("Invalid prediction index")
    known, unknown_hold, upper = Decimal(0),0,0
    first_id = sorted(applications)[0]
    example = {"local_join_id":first_id, "selection":"first pseudonymous ID in lexical order",
               "user_sha256":applications[first_id]["user_sha256"],"calls":[]}
    counts, dates = Counter(), []
    for r in responses:
        i, v = r["id"], r["variant"]
        row, state = applications[i], r["status"]
        if (i,v) in seen or v not in FORMS or state in ("reserved_without_terminal","unattempted"):
            raise ValueError("Duplicate or incomplete attempt")
        seen.add((i,v))
        payload = dict(catalog["payload_templates"][v])
        payload["messages"] = [dict(msg) for msg in payload["messages"]]
        payload["messages"][1]["content"] = row["user_json"]
        if (r["input_sha256"] != sha(canonical(payload).encode()) or r["user_sha256"] != sha(row["user_json"].encode())
                or r["user_sha256"] != row["user_sha256"] or r["model"] != MODEL
                or predictions.at[i,v+"_status"] != state):
            raise ValueError("Input or policy mismatch")
        if state=="scored":
            value = validate(r["visible_response"],v)
            resolved = r.get("receipt_model") or r.get("returned_model")
            if (resolved not in (MODEL,MODEL.removeprefix("deepseek/")) or
                    abs(predictions.at[i,v]-value)>1.e-12 or not pd.notna(predictions.at[i,v])):
                raise ValueError("Response or snapshot mismatch")
        elif pd.notna(predictions.at[i,v]):
            raise ValueError("Score from a non-scored response")
        if i==first_id:
            example["calls"].append({"format":v,"transmitted_payload":payload,"input_sha256":r["input_sha256"],
                                      "visible_response":r.get("visible_response"),"status":state})
        if r["billing_verified"]:
            known += Decimal(r["cost_rub"])
        else:
            unknown_hold += r["reserved_micro_rub"]
        upper += r["exposure_micro_rub"]
        counts[i] += 1
        dates.extend([(r["submitted_utc"],1),(r["terminal_utc"],-1)])
    if set(counts)!=set(applications) or set(counts.values())!={4}:
        raise ValueError("Expected exactly four terminal calls per fresh card")
    open_count,peak=0,0
    for _,step in sorted(dates):
        open_count+=step
        peak=max(peak,open_count)
    if peak>12 or open_count:
        raise ValueError("Invalid concurrency")
    prior_upper=Decimal(str(old_budget["conservative_total_upper_rub"]))
    project_upper=prior_upper+Decimal(upper)/1_000_000
    if project_upper>1500 or upper>catalog["fresh_limit_micro_rub"]:
        raise ValueError("Exceeded registered budget")
    summary = {"fresh_n":len(applications),"external_attempts":len(responses),"max_per_card":max(counts.values()),
               "peak_parallel":peak,"fresh_confirmed_rub":str(known),"fresh_unpriced":sum(not r["billing_verified"] for r in responses),
               "fresh_unpriced_reserve_rub":unknown_hold/1.e6,"fresh_upper_rub":upper/1.e6,
               "previous_upper_rub":str(prior_upper),"combined_confirmed_rub":str(known+Decimal(old_budget["verified_external_charges_rub"])),
               "combined_upper_rub":str(project_upper),"combined_unpriced":sum(not r["billing_verified"] for r in responses)+old_budget["unpriced_settled_external_attempts"],
               "user_limit_rub":1500}
    (STORE/"operations.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    (STORE/"example_request.json").write_text(json.dumps(example,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    details=pd.DataFrame(responses)
    details.groupby(["variant","status"],dropna=False).agg(n=("id","size"),latency_p50_ms=("latency_ms","median"),
            latency_p95_ms=("latency_ms",lambda s:s.quantile(.95)),verified=("billing_verified","sum"),
            upper_micro_rub=("exposure_micro_rub","sum")).to_csv(STORE/"operational_status.csv")
    return summary


if __name__=="__main__":
    print(build())
