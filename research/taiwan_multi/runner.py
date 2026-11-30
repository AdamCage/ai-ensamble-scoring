"""Replayable, separately metered DeepSeek generations. No outcome input."""
import argparse
import csv
import json
import sqlite3
import threading
import time
import urllib.error
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import closing
from decimal import Decimal
from unittest.mock import patch

import httpx

from research.taiwan_fresh import requests as base
from research.taiwan.prepare import DATA, OUT, ROOT
from research.llm import canonical

STORE = OUT / "multi"
X = DATA / "multi/x.csv"
FORMS = tuple(base.INSTRUCTIONS)
OLD, CAP = 678_262_728, 820_000_000
LIMIT, OUTPUT = 32768, 128
DB = STORE / "ledger.sqlite3"


def body(user, form):
    request = base.payload(user, form)
    request["temperature"] = 0.7
    if len(canonical(request).encode()) > 8192:
        raise ValueError("Frozen request exceeds short-text input limit")
    return request


def prepare():
    entries, tariff = base.preflight()
    terms = {**tariff, "max_prompt_tokens": LIMIT}
    with patch.object(base, "INPUT", X):
        rows = base.prepare_inputs()
    sizes = [len(canonical(body(r["user_json"], f)).encode()) for r in rows for f in FORMS]
    prompts = {"model": base.MODEL, "resolved_alias": base.ALIAS, "route": base.ROUTE,
               "temperature": 0.7, "repeats": 4, "per_card": 16, "fields": list(base.FIELDS),
               "payload_templates": {f: body("", f) for f in FORMS}, "terms": terms,
               "full_context_terms": tariff, "max_actual_request_bytes": max(sizes),
               "increment_micro_rub": CAP, "prior_upper_micro_rub": OLD,
               "max_workers": 256, "schedule_salt": "uci350-multi-2026120102"}
    for name, value in (("inputs.jsonl", base.jsonl_bytes(rows)),
                        ("prompts.json", (canonical(prompts)+"\n").encode())):
        path = STORE/name
        if path.exists() and path.read_bytes() != value:
            raise ValueError(f"{name} already contains different frozen data")
        path.write_bytes(value)
    (STORE/"public_preflight.json").write_text(json.dumps(entries, default=str, indent=2), encoding="utf-8")
    print({"cards":len(rows), "max_request_bytes":max(sizes), "per_slot_reserve_micro_rub":base.provider.reservation(terms)})


def database():
    db = sqlite3.connect(DB, timeout=30)
    db.execute("PRAGMA journal_mode=WAL")
    db.execute("""CREATE TABLE IF NOT EXISTS attempts (
       id TEXT NOT NULL, variant TEXT NOT NULL, repeat INTEGER NOT NULL CHECK(repeat BETWEEN 1 AND 4),
       reserved INTEGER NOT NULL, exposure INTEGER NOT NULL, request TEXT NOT NULL, result TEXT,
       PRIMARY KEY(id,variant,repeat)) WITHOUT ROWID""")
    return db


class Transport:
    def __init__(self, client):
        self.client = client
        self.local = threading.local()
        self.lock = threading.Lock()
        self.active = self.peak = 0

    def post(self, payload, token, timeout):
        start = time.time_ns()
        with self.lock:
            self.active += 1
            self.peak = max(self.peak, self.active)
        try:
            response = self.client.post(base.provider.URL, content=canonical(payload).encode(),
                                        headers={"Authorization":"Bearer "+token, "Content-Type":"application/json"},
                                        timeout=timeout)
            if response.status_code != 200:
                raise urllib.error.HTTPError(base.provider.URL, response.status_code, "provider status", None, None)
            return json.loads(response.content, parse_float=Decimal)
        except httpx.TimeoutException as exc:
            raise TimeoutError("request timeout") from exc
        except httpx.HTTPError as exc:
            raise OSError("request transport") from exc
        finally:
            with self.lock:
                self.active -= 1
            self.local.interval = (start, time.time_ns())

    def collect(self, request, form, token, terms):
        self.local.interval = (None, None)
        result = base.collect(request, form, token, terms)
        result["post_start_ns"], result["post_end_ns"] = self.local.interval
        return result


def usage(token):
    info = base.provider.get_json("/key", 20, token)["data"]
    return base.provider.nonnegative_number(info["usage_monthly"])


def schedule(rows):
    slots = [(row, f, k) for row in rows for f in FORMS for k in range(1,5)]
    return sorted(slots, key=lambda x: base.sha(f"uci350-multi-2026120102/{x[0]['id']}/{x[1]}/{x[2]}".encode()))


def run(workers):
    from .custody import verify_design
    verify_design()
    prompts = json.loads((STORE/"prompts.json").read_bytes())
    _, live = base.preflight()
    terms = prompts["terms"]
    if live != prompts["full_context_terms"] or prompts["payload_templates"] != {f:body("",f) for f in FORMS}:
        raise ValueError("Live terms or frozen payload templates differ")
    held = base.provider.reservation(terms)
    token = base.provider.read_api_key(ROOT/".env")
    remaining, _ = base.provider.key_remaining(token, 20)
    rows = [json.loads(line) for line in (STORE/"inputs.jsonl").read_bytes().splitlines()]
    book = DATA/"multi/private_meter.json"
    initial = usage(token)
    if book.exists():
        initial = Decimal(json.loads(book.read_bytes())["initial_monthly"])
    else:
        book.write_text(json.dumps({"initial_monthly":str(initial), "utc":base.stamp()}), encoding="utf-8")
    client = httpx.Client(limits=httpx.Limits(max_connections=workers,max_keepalive_connections=workers),
                          transport=httpx.HTTPTransport(retries=0, limits=httpx.Limits(
                              max_connections=workers,max_keepalive_connections=workers)), trust_env=False,
                          follow_redirects=False)
    with closing(database()) as db, client, ThreadPoolExecutor(max_workers=workers) as pool:
        known = {(i,f,k) for i,f,k in db.execute("SELECT id,variant,repeat FROM attempts")}
        orphan = {"status":"interrupted_no_retry", "value":None, "billing_verified":False, "cost_rub":None,
                  "terminal_utc":base.stamp(), "visible_response":None}
        with db:
            db.execute("UPDATE attempts SET result=? WHERE result IS NULL", (canonical(orphan),))
        exposure = db.execute("SELECT COALESCE(SUM(exposure),0) FROM attempts").fetchone()[0]
        initial_exposure = exposure
        queue = iter([(r,f,k) for r,f,k in schedule(rows) if (r["id"],f,k) not in known])
        completed = len(known)
        pending = {}
        transport = Transport(client)
        window, until = min(workers,16), 0
        check_at = completed
        observed_delta = 0
        spent_at_check = exposure
        exhausted = False
        failure = None
        completed_since_throttle = 0
        with patch.object(base.provider, "post", transport.post):
            while pending or not exhausted:
                if completed >= check_at and not failure:
                    counter = usage(token)
                    if counter < initial:
                        failure = "Provider monthly meter moved backwards"
                    observed_delta = base.provider.micro_rub(max(Decimal(0),counter-initial))
                    spent_at_check = exposure-sum(v[0]["reserved_micro_rub"] for v in pending.values())
                    check_at = completed + 1024
                available = window if time.monotonic() >= until else 0
                # Include checked provider spend, new ledger spend and all open slots conservatively.
                ceiling = min(CAP, 1_500_000_000-OLD,
                              initial_exposure+remaining if remaining is not None else CAP)
                room = (ceiling-max(exposure, observed_delta+max(0,exposure-spent_at_check)))//held
                take = min(max(0, available-len(pending)), max(0,room))
                planned = []
                if not failure and not exhausted:
                    for _ in range(take):
                        try:
                            r,f,k = next(queue)
                        except StopIteration:
                            exhausted = True
                            break
                        request = body(r["user_json"],f)
                        meta = {"id":r["id"],"variant":f,"repeat":k,"user_sha256":r["user_sha256"],
                                "input_sha256":base.sha(canonical(request).encode()), "model":base.MODEL,
                                "route":base.ROUTE, "reserved_micro_rub":held, "submitted_utc":base.stamp()}
                        planned.append((meta,request))
                    with db:
                        db.executemany("INSERT INTO attempts VALUES(?,?,?,?,?,?,NULL)",
                                       [(m["id"],m["variant"],m["repeat"],held,held,canonical(m)) for m,_ in planned])
                    for m,request in planned:
                        pending[pool.submit(transport.collect,request,m["variant"],token,terms)] = (m,request)
                        exposure += held
                if failure:
                    exhausted = True
                if not pending:
                    if exhausted:
                        break
                    if room < 1:
                        failure = "Budget reached before remaining slots"
                        break
                    time.sleep(max(.05, min(2,until-time.monotonic())))
                    continue
                finished = wait(pending, return_when=FIRST_COMPLETED).done
                interrupted_window = False
                with db:
                    for future in finished:
                        m,_ = pending.pop(future)
                        result = future.result()
                        cost = held
                        if result.get("billing_verified"):
                            cost = base.provider.micro_rub(Decimal(result["cost_rub"]))
                        if result.get("billing_bound_breach"):
                            cost = max(cost,base.provider.micro_rub(Decimal(result["observed_cost"])))
                        exposure += cost-held
                        db.execute("UPDATE attempts SET exposure=?,result=? WHERE id=? AND variant=? AND repeat=?",
                                   (cost,canonical(result),m["id"],m["variant"],m["repeat"]))
                        completed += 1
                        completed_since_throttle += 1
                        if result.get("http_status") == 429:
                            interrupted_window = True
                        if (result.get("billing_bound_breach") or (result.get("prompt_tokens") or 0)>LIMIT
                                or result["status"]=="unexpected_model" or result.get("http_status") in (400,401,402,403,404,422)):
                            failure = "Tariff, permission, parameter, model or billing constraint failed"
                if interrupted_window and time.monotonic() >= until:
                    window = max(1,window//2)
                    until = time.monotonic()+3
                    completed_since_throttle = 0
                elif completed >= 16 and completed_since_throttle >= max(16, 2*window):
                    window = min(workers,window*2)
                    completed_since_throttle = 0
                if completed%500 < len(finished):
                    print(f"{completed}/16000 terminal; active cap {window}; peak {transport.peak}; upper with holds {exposure/1e6:.2f} RUB",flush=True)
        db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    end = usage(token)
    book_data = json.loads(book.read_bytes())
    book_data["last_monthly"] = str(end)
    book.write_text(json.dumps(book_data),encoding="utf-8")
    if end < initial or base.provider.micro_rub(max(Decimal(0),end-initial)) > CAP:
        failure = "Final usage counter outside budget or reset"
    replay()
    if failure:
        raise RuntimeError(failure)


def replay():
    frozen = [json.loads(x) for x in (STORE/"inputs.jsonl").read_bytes().splitlines()]
    with closing(sqlite3.connect(DB.resolve().as_uri()+"?mode=ro",uri=True)) as db:
        records = {(i,f,k):(json.loads(m),json.loads(r),e) for i,f,k,m,r,e in db.execute(
            "SELECT id,variant,repeat,request,result,exposure FROM attempts WHERE result IS NOT NULL")}
    scores, events = [], []
    for row in frozen:
        wide = {"id":row["id"]}
        for f in FORMS:
            fingerprint = base.sha(canonical(body(row["user_json"],f)).encode())
            for k in range(1,5):
                result = {"status":"unattempted","value":None}
                if (row["id"],f,k) in records:
                    meta,result,exposure = records[row["id"],f,k]
                    if (meta["input_sha256"]!=fingerprint or meta["user_sha256"]!=row["user_sha256"]
                            or (result["status"]=="scored" and base.validate(result["visible_response"],f)!=result["value"])):
                        raise ValueError("Frozen request or result mismatch")
                    events.append({**meta,**result,"exposure_micro_rub":exposure})
                col = f"{f}_r{k}"
                wide[col] = result.get("value")
                wide[col+"_status"] = result["status"]
        scores.append(wide)
    (STORE/"responses.jsonl").write_bytes(base.jsonl_bytes(events))
    with (STORE/"predictions.csv").open("w",encoding="utf-8",newline="") as file:
        w = csv.DictWriter(file,fieldnames=scores[0].keys())
        w.writeheader()
        w.writerows(scores)
    marks = sorted((t,v) for e in events for t,v in ((e.get("post_start_ns"),1),(e.get("post_end_ns"),-1)) if t is not None)
    active = peak = 0
    for _,step in marks:
        active += step
        peak=max(peak,active)
    exact=sum((Decimal(e["cost_rub"]) for e in events if e.get("billing_verified")),Decimal(0))
    upper=sum(e["exposure_micro_rub"] for e in events)
    meter_path = DATA/"multi/private_meter.json"
    meter = json.loads(meter_path.read_bytes()) if meter_path.exists() else {}
    delta = (Decimal(meter["last_monthly"])-Decimal(meter["initial_monthly"])) if "last_monthly" in meter else None
    summary = {"attempted":len(records),"terminal":len(events),"scored":sum(e["status"]=="scored" for e in events),
               "status_counts":dict(Counter(e["status"] for e in events)), "max_active_posts":peak,
               "active_measurement":"client requests in progress across POST start/end, excludes receipt GET",
               "elapsed_seconds":(marks[-1][0]-marks[0][0])/1e9 if marks else None,
               "unpriced":sum(not e.get("billing_verified") for e in events),"confirmed_rub":str(exact),
               "branch_upper_rub":upper/1e6,"project_upper_rub":(OLD+upper)/1e6,
               "key_usage_change_rub":str(delta) if delta is not None else None,"branch_limit_rub":820,
               "project_limit_rub":1500}
    # Public replay from a package has no private account readings; retain the published delta.
    dest=STORE/"runtime.json"
    if delta is None and dest.exists():
        summary["key_usage_change_rub"]=json.loads(dest.read_bytes()).get("key_usage_change_rub")
    dest.write_text(json.dumps(summary,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(summary,flush=True)


if __name__=="__main__":
    args=argparse.ArgumentParser(description=__doc__)
    args.add_argument("command",choices=("prepare","run","replay"))
    args.add_argument("--workers",type=int,default=256,choices=range(1,257))
    opt=args.parse_args()
    if opt.command=="run":
        lock=STORE/"run.lock"
        lock.touch(exist_ok=False)
        try:
            run(opt.workers)
        finally:
            lock.unlink()
    elif opt.command=="prepare":
        prepare()
    else:
        replay()
