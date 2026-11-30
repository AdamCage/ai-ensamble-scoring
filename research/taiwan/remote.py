"""Run the predeclared RouterAI cohort and reuse its replies without sending customer IDs."""
import argparse
import hashlib
import json
import sqlite3
import urllib.parse
from decimal import Decimal
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from research import llm_routerai as provider
from research.llm import EXTERNAL_MODELS, EXTERNAL_VARIANTS, canonical, read_events
from . import llm
from .prepare import DATA, OUT, ROOT, digest
from .llm_ollama import LEDGER

REMOTE = OUT / "routerai"
VERSION = "uci350-routerai-v1"
# Unallocated 300 RUB below the user's total cap. All concurrent calls keep full-context
# reservations until settled. Preflight prices are published quotes, not contractual locks.
OPERATING_LIMIT = 1_200_000_000
ALIASES = {
    "openai/gpt-4.1-mini": ["openai/gpt-4.1-mini", "gpt-4.1-mini", "gpt-4.1-mini-2025-04-14"],
    "google/gemini-3.1-flash-lite": ["google/gemini-3.1-flash-lite", "gemini-3.1-flash-lite"],
}


def receipt(event, token):
    dest = REMOTE/"billing_reconciliation.json"
    previous = json.loads(dest.read_text()) if dest.exists() else {}
    ident = event["request_id"]
    if ident not in previous:
        detail = provider.get_json("/generation?id=" + urllib.parse.quote(ident), 20, token)["data"]
        if (detail["model"] != event["model"] or Decimal(event["cost_rub"]) != detail["total_cost"]
                or detail["usage"]["input_tokens"] != event["prompt_tokens"]
                or detail["usage"]["output_tokens"] != event["output_tokens"]):
            raise ValueError("Generation receipt differs from the original response")
        previous[ident] = {"model": detail["model"], "total_cost_rub": str(detail["total_cost"]),
                           "usage": detail["usage"], "source": "authenticated /generation"}
        dest.write_text(json.dumps(previous, indent=2)+"\n")
    return Decimal(previous[ident]["total_cost_rub"]) == Decimal(event["cost_rub"])


def build(record, variant):
    model, form = EXTERNAL_VARIANTS[variant]
    source = next(v for v in llm.VARIANTS if v.endswith("/" + form))
    local, _ = llm.render(record, source)
    messages = [dict(message) for message in local["messages"]]
    messages[0]["content"] += ("\nSource: I-Cheng Yeh, UCI Default of Credit Card Clients, "
                               "doi:10.24432/C55S3H, CC BY 4.0. Financial ratios derived from source amounts.")
    body = {"model": model, "messages": messages, "temperature": 0, "max_tokens": 256, "stream": False,
            "response_format": {"type":"json_object"}, "provider":{"only":[EXTERNAL_MODELS[model]],
            "allow_fallbacks":False,"require_parameters":True}}
    return body, hashlib.sha256(canonical([VERSION,llm.VERSION,body]).encode()).hexdigest()


def cohort(which):
    manifest = json.loads((OUT/"input_manifest.json").read_text(encoding="utf-8"))
    name = "dev.csv" if which=="smoke" else "external_x.csv"
    if digest(DATA/name) != manifest["files"][name]:
        raise ValueError("Frozen cohort file has changed")
    if which=="smoke":
        sample = pd.read_csv(DATA/name, usecols=["id",*llm.RAW_COLUMNS]).iloc[12:16]
        path=DATA/"external_smoke_x.csv"
        sample.to_csv(path,index=False)
    else:
        path=DATA/name
    records=list(llm.observations(path))
    split=pd.read_csv(DATA/"splits.csv").set_index("id",verify_integrity=True)
    if set(split.loc[[r["id"] for r in records],"split"]) != {"dev" if which=="smoke" else "external"}:
        raise ValueError("Unexpected overlap between primary and secondary cohorts")
    return records


def send(which, workers):
    rows=cohort(which)
    if not llm.VERSION.endswith("v3"):
        raise ValueError("Freeze the complete-input policy before scoring")
    REMOTE.mkdir(parents=True,exist_ok=True)
    terms=provider.create_approved_scope(b"taiwan")["models"]
    token=provider.read_api_key(ROOT/".env")
    remaining,_=provider.key_remaining(token,15)
    ext_ids={r["id"] for r in rows}
    budget=0
    done_keys=set()
    ongoing={}
    counts={}
    with closing(sqlite3.connect(LEDGER,timeout=60)) as db:
        db.execute("PRAGMA journal_mode=WAL")
        db.execute("CREATE TABLE IF NOT EXISTS events(seq INTEGER PRIMARY KEY,payload TEXT NOT NULL)")
        for event in read_events(LEDGER):
            ident=event["observation_id"]
            if not event["external"]:
                if ident in ext_ids: raise ValueError("ID already used by local runner")
                continue
            k=(ident,event["variant"])
            if event["counted"]:
                counts[ident]=counts.get(ident,0)+1
                if k in done_keys:raise ValueError("Unexpected repeat")
                ongoing[k]=event["reserved_micro_rub"]
                done_keys.add(k)
            elif event["status"]!="input_missing":
                if k not in ongoing or not (event.get("billing_verified") or receipt(event, token)):
                    raise ValueError("An earlier external charge needs reconciliation")
                del ongoing[k]
                budget+=provider.micro_rub(Decimal(event["cost_rub"]))
        if ongoing:
            raise ValueError("Unsettled external reservation before resume")

        def append(evt):
            with db: db.execute("INSERT INTO events(payload) VALUES (?)",(canonical(evt),))

        pending={}
        failure=None
        processed=0
        def finish(futures):
            nonlocal processed,budget,failure
            for f in futures:
                meta,held=pending.pop(f)
                result=f.result()
                append(dict(meta,counted=False,**result))
                budget-=held
                if result.get("billing_verified"):
                    budget+=provider.micro_rub(Decimal(result["cost_rub"]))
                    if result["status"]=="unexpected_model":
                        failure="Unexpected returned model identifier"
                else:
                    budget+=held
                    failure="Unverified external billing; outstanding reservation retained"
                processed+=1
                if processed%100==0:print(f"{processed} settled, verified charges and open reservations {budget/1e6:.2f} RUB",flush=True)

        with ThreadPoolExecutor(max_workers=workers) as pool:
            for row in rows:
                if not llm.has_minimum_evidence(row["fields"]):
                    raise ValueError("Unsupported incomplete external record; apply frozen no-call fallback")
                for variant,(model,form) in EXTERNAL_VARIANTS.items():
                    if failure:break
                    k=(row["id"],variant)
                    if k in done_keys:continue
                    if len(pending)>=workers:finish(wait(pending,return_when=FIRST_COMPLETED)[0])
                    if failure:break
                    body,input_hash=build(row,variant)
                    bound=provider.live_route_bound(model,terms[model],20)
                    held=provider.reservation(bound)
                    if budget+held>OPERATING_LIMIT:
                        if pending:finish(wait(pending)[0])
                        if failure or budget+held>OPERATING_LIMIT:
                            failure="Reached the prespecified cash reserve";break
                    if remaining is not None and remaining<held:
                        remaining,_=provider.key_remaining(token,15)
                        if remaining is not None and remaining<held:
                            failure="Insufficient provider key headroom";break
                    number=counts.get(row["id"],0)+1
                    if number>5:raise ValueError("Maximum cumulative attempt count")
                    meta=dict(observation_id=row["id"],variant=variant,model=model,provider=EXTERNAL_MODELS[model],
                              external=True,template_version=VERSION,local_template=llm.VERSION,input_hash=input_hash,
                              attempt_number=number,utc=datetime.now(timezone.utc).isoformat())
                    append(dict(meta,counted=True,status="reserved",reserved_micro_rub=held,route_bound=bound))
                    budget+=held
                    counts[row["id"]]=number
                    done_keys.add(k)
                    limit=dict(terms[model],returned_aliases=ALIASES[model],save_invalid=True,**bound)
                    future=pool.submit(provider.collect,body,row["fields"],limit,token,75,llm.validate)
                    pending[future]=(meta,held)
                if failure:break
            if pending: finish(wait(pending)[0])
        if failure:raise RuntimeError(failure)
        print(f"Finished {which}, {processed} new attempts; total verified {budget/1e6:.4f} RUB")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cohort",choices=["smoke","external"]);parser.add_argument("--workers",type=int,default=5)
    args=parser.parse_args()
    if not 1<=args.workers<=8:parser.error("Supported concurrency: 1 to 8")
    REMOTE.mkdir(parents=True,exist_ok=True)
    lock=REMOTE/"run.lock"
    lock.touch(exist_ok=False)
    try:send(args.cohort,args.workers)
    finally:lock.unlink()
