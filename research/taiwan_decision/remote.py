"""Metered RouterAI requests. Every network POST owns an immutable study slot."""
import argparse
import csv
import json
import math
import sqlite3
import threading
import time
from collections import Counter, deque
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import closing
from decimal import Decimal
from urllib.parse import quote

import httpx

from research import llm_routerai as provider
from research.llm import canonical
from research.taiwan.prepare import ROOT, digest
from research.taiwan_fresh import requests as base
from research.taiwan_multi.runner import body as deepseek_body
from .cohort import CARDS, REG, STORE, verify
from .contract import INSTRUCTION, QUESTION, ROUTES

DB = STORE / "remote.sqlite3"
SMOKE = "@synthetic"
LIMIT = 1_500_000_000
PRIOR = 964_661_541
INPUT_LIMIT = 8192
FIELDS = ["id","split","model","score","status","latency_ms","cost_rub","upper_rub","returned_model","provider","input_tokens","output_tokens","http_status"]


class Pacing:
    """Space calls to the Baseten route, whose upstream 429s can arrive as HTTP 503."""
    def __init__(self):
        self.lock = threading.Lock()
        self.interval = 2.0
        self.next_start = 0.0
        self.successes = 0

    def enter(self):
        while True:
            with self.lock:
                now = time.monotonic()
                delay = self.next_start - now
                if delay <= 0:
                    self.next_start = now + self.interval
                    return
            time.sleep(min(delay, 2))

    def observe(self, response):
        limited = response.status_code == 429 or (response.status_code == 503 and "429" in response.text[:650])
        with self.lock:
            if limited:
                self.interval = min(5.0, self.interval * 1.25)
                hint = response.headers.get("retry-after", "")
                cooldown = max(10, int(hint)) if hint.isdigit() else 10
                self.next_start = max(self.next_start, time.monotonic() + cooldown)
                self.successes = 0
            elif response.is_success:
                self.successes += 1
                if self.successes >= 12:
                    self.interval = max(0.9, self.interval * 0.9)
                    self.successes = 0


BISON_PACE = Pacing()


def connect():
    db = sqlite3.connect(DB, timeout=90)
    db.execute("""CREATE TABLE IF NOT EXISTS slots(id TEXT, split TEXT, model TEXT, body_hash TEXT,
                  exposure INTEGER NOT NULL, response TEXT, PRIMARY KEY(id,model)) WITHOUT ROWID""")
    return db


def tariffs():
    bounds = {}
    for model, (model_id, tag) in ROUTES.items():
        data = provider.get_json("/models/"+model_id+"/endpoints", 30)["data"]
        route, = [r for r in data["endpoints"] if r["tag"] == tag and r["status"] == 0]
        prices = route["pricing"]
        if (set(prices) - {"prompt","completion","input_cache_read"} or route.get("variable_pricings")
                or any(unit != "token" for unit in route["pricing_units"].values())
                or (model != "deepseek" and (prices["completion"] or len(data["endpoints"]) != 1))):
            raise ValueError("Unrecognised tariff or ambiguous route "+model_id)
        bounds[model] = {"prices":{k:str(v) for k,v in prices.items()}, "provider":route["provider_name"],
                         "hold":provider.micro_rub(max(prices["prompt"], prices.get("input_cache_read",0))*INPUT_LIMIT
                                                   + prices["completion"]*128)}
    return bounds


def request(model, state):
    if model == "deepseek":
        return "/chat/completions", deepseek_body(state, "probability")
    return "/decisions", {"model":ROUTES[model][0], "state": INSTRUCTION+"\n"+state,
                         "questions":{"default_next_month":{"type":"noul","instructions":QUESTION}}}


def receipt(client, headers, identifier):
    try:
        r = client.get(provider.API+"/generation?id="+quote(identifier, safe=""), headers=headers, timeout=15)
        return r.json().get("data",{}) if r.is_success else {}
    except (httpx.HTTPError, ValueError):
        return {}


def collect(client, headers, model, target, payload, pin, tariff):
    if model == "bison":
        BISON_PACE.enter()
    started = time.monotonic()
    result = {"status":"invalid_response","score":None}
    try:
        r = client.post(provider.API+target, content=canonical(payload).encode(), headers=headers, timeout=50)
        result["latency_ms"] = round((time.monotonic()-started)*1000)
        if model == "bison":
            BISON_PACE.observe(r)
        result["http_status"] = r.status_code
        if not r.is_success:
            return dict(result,status="http_"+str(r.status_code), diagnostic=r.text[:650])
        reply = r.json()
        result["reply"] = reply
        usage = reply.get("usage") or {}
        details = {}
        identifier = reply.get("id") or r.headers.get("X-Generation-Id")
        if identifier and (usage.get("cost") is None or not reply.get("provider")):
            details = receipt(client,headers,identifier)
        detail_usage = details.get("usage") or {}
        result["receipt"] = details
        actual = reply.get("model") or details.get("model")
        route = reply.get("provider") or details.get("provider_name") or details.get("provider")
        result.update(returned_model=actual, provider=route,
                      input_tokens=usage.get("prompt_tokens",usage.get("input_tokens",detail_usage.get("input_tokens"))),
                      output_tokens=usage.get("completion_tokens",usage.get("output_tokens",detail_usage.get("output_tokens"))))
        cost = details.get("total_cost")
        if cost is None:
            cost = usage.get("cost")
        currency = details.get("currency") or usage.get("currency") or reply.get("currency") or "RUB"
        if cost is not None and currency=="RUB":
            result["cost_rub"] = float(provider.nonnegative_number(cost))
        if ((result["input_tokens"] or 0)>INPUT_LIMIT or
                provider.micro_rub(result.get("cost_rub",0))>tariff["hold"]):
            return dict(result,status="tariff_breach")
        if (not actual or (pin and pin != actual) or
                (route and route.lower() != ROUTES[model][1])):
            return dict(result,status="unexpected_model")
        if model=="deepseek":
            if actual not in (base.MODEL,base.MODEL.split("/")[1]):
                return dict(result,status="unexpected_model")
            item, = reply["choices"]
            if item["finish_reason"]!="stop":
                return result
            score = base.validate(item["message"]["content"],"probability")
        else:
            answer = reply["answers"]["default_next_month"]
            if answer.get("type","noul")!="noul":
                return result
            score = answer["noul"]
        if type(score) in (int,float) and math.isfinite(score) and 0<=score<=1:
            result.update(score=score,status="scored")
    except (httpx.HTTPError, ValueError, TypeError, KeyError, ArithmeticError) as e:
        result.update(status=type(e).__name__)
    result.setdefault("latency_ms",round((time.monotonic()-started)*1000))
    return result


def submit(db, client, headers, row, model, pin, terms, pool):
    target, payload = request(model,row["state"])
    wire = canonical(payload).encode()
    if len(wire)+512 > INPUT_LIMIT:
        raise ValueError("Payload size exceeds frozen short-text bound")
    held = terms[model]["hold"]
    db.execute("BEGIN IMMEDIATE")
    try:
        upper = db.execute("SELECT COALESCE(SUM(exposure),0) FROM slots").fetchone()[0]
        if PRIOR+upper+held > LIMIT:
            raise RuntimeError("Project budget exhausted")
        inserted = db.execute("INSERT OR IGNORE INTO slots VALUES (?,?,?,?,?,NULL)",
                              (row["id"],row["split"],model,base.sha(wire),held)).rowcount
        db.commit()
    finally:
        if db.in_transaction: db.rollback()
    if inserted:
        return pool.submit(collect,client,headers,model,target,payload,pin,terms[model])


def export(db):
    rows = []
    for ident,split,model,upper,blob in db.execute("SELECT id,split,model,exposure,response FROM slots ORDER BY id,model"):
        result = json.loads(blob) if blob else {"status":"interrupted_no_retry"}
        values = {k:result.get(k) for k in FIELDS}
        values.update(id=ident,split=split,model=model,upper_rub=upper/1e6)
        rows.append(values)
    for is_smoke,name in [(True,"remote_smoke.csv"),(False,"remote.csv")]:
        dest = STORE/name
        tmp = dest.with_suffix(".tmp")
        with tmp.open("w",newline="",encoding="utf-8") as f:
            w=csv.DictWriter(f,fieldnames=FIELDS)
            w.writeheader()
            w.writerows(r for r in rows if (r["split"]=="synthetic")==is_smoke)
        tmp.replace(dest)
    return rows


def run(smoke, workers):
    verify()
    terms = tariffs()
    check = STORE/"remote_tariffs.json"
    if check.exists():
        if json.loads(check.read_bytes())!=terms:
            raise ValueError("Routing or tariff changed since the synthetic probe")
    else:
        check.write_text(json.dumps(terms,indent=2),encoding="utf-8")
    token = provider.read_api_key(ROOT/".env")
    headers = {"Authorization":"Bearer "+token,"Content-Type":"application/json"}
    with closing(connect()) as db, httpx.Client(follow_redirects=False,trust_env=False) as client, ThreadPoolExecutor(workers) as pool:
        pins = {}
        if smoke:
            slots = [({"id":SMOKE,"split":"synthetic","state":'{"synthetic":true,"LIMIT_BAL":100000,"PAY_0":0}'},m) for m in ROUTES]
        else:
            for m in ROUTES:
                item=db.execute("SELECT response FROM slots WHERE id=? AND model=?",(SMOKE,m)).fetchone()
                res=json.loads(item[0]) if item and item[0] else {}
                if res.get("status")!="scored":
                    raise ValueError("Synthetic probe required: "+m)
                pins[m]=res["reply"]["model"]
            rows=[json.loads(line) for line in CARDS.read_bytes().splitlines()]
            if len(rows)!=2000 or len({r["id"] for r in rows})!=2000:
                raise ValueError("Expected registered common cohort")
            slots=sorted(((r,m) for r in rows for m in ROUTES),key=lambda s:base.sha((s[0]["id"]+s[1]).encode()))
        seen={(i,m) for i,m in db.execute("SELECT id,model FROM slots")}
        slots=[(r,m) for r,m in slots if (r["id"],m) not in seen]
        queues = {m:deque(r for r,model in slots if model==m) for m in ROUTES}
        ceiling = {m:(1 if m=="bison" else max(1,workers//3)) for m in ROUTES}
        limit = {m:min(2,ceiling[m]) for m in ROUTES}
        cool = Counter()
        count = Counter()
        active = Counter()
        pending = {}
        failure = None
        index = 0
        while pending or (not failure and any(queues.values())):
            for m in ROUTES:
                while (not failure and queues[m] and cool[m]<=time.monotonic()
                       and active[m]<limit[m] and len(pending)<workers):
                    r=queues[m].popleft()
                    fut=submit(db,client,headers,r,m,pins.get(m),terms,pool)
                    if fut is not None:
                        pending[fut]=(r,m)
                        active[m]+=1
            if not pending:
                time.sleep(0.5)
                continue
            for fut in wait(pending,return_when=FIRST_COMPLETED,timeout=1).done:
                r,m=pending.pop(fut)
                active[m]-=1
                res=fut.result()
                actual=provider.micro_rub(res["cost_rub"]) if res.get("cost_rub") is not None else terms[m]["hold"]
                with db:
                    db.execute("UPDATE slots SET exposure=?,response=? WHERE id=? AND model=?",
                               (actual,canonical(res),r["id"],m))
                if res.get("http_status")==429 or (res.get("http_status")==503 and "429" in res.get("diagnostic","")):
                    cool[m]=time.monotonic()+8
                    limit[m]=max(1,limit[m]//2)
                elif res["status"]=="scored":
                    count[m]+=1
                    if count[m]%20==0:
                        limit[m]=min(ceiling[m],limit[m]+1)
                if res["status"] in ("unexpected_model","tariff_breach","http_401","http_402","http_403","http_404","http_422","http_400"):
                    failure=(m,res["status"])
                index+=1
                if index%250==0:
                    print(f"{index}/{len(slots)} terminal",flush=True)
        exported=export(db)
        if failure:
            raise RuntimeError(f"Dispatch stopped {failure}")
        print(dict(Counter(r["status"] for r in exported)),flush=True)

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("phase",choices=["smoke","run","export"])
    parser.add_argument("--workers",type=int,default=20)
    args=parser.parse_args()
    if args.phase=="export":
        with closing(connect()) as db: export(db)
    else:
        run(args.phase=="smoke",args.workers)

