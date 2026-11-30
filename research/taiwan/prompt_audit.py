"""Reconstruct transmitted historical inputs from raw, outcome-free files and compare with request hashes."""
import json
from collections import Counter

import pandas as pd

from research.llm import EXTERNAL_VARIANTS,read_events
from . import deepseek,llm,remote
from .prepare import DATA,OUT
from .llm_ollama import LEDGER


def verify_user(text,form,fields):
    if form=="json":
        sections=json.loads(text)
        if set(sections)!={"raw","derived"} or set(sections["raw"])!=set(llm.RAW_COLUMNS):
            raise ValueError("Unexpected JSON input sections")
        observed={**sections["raw"],**sections["derived"]}
    else:
        sections=text.splitlines()
        if len(sections)!=4 or (sections[0],sections[2])!=("raw","derived"):
            raise ValueError("Unexpected input text sections")
        tokens=(sections[1]+" "+sections[3]).split()
        observed={k:json.loads(v) for k,v in (t.split("=",1) for t in tokens)}
        if len(tokens)!=len(observed):
            raise ValueError("Repeated financial field in text")
    if len(observed)!=80 or observed!=fields:
        raise ValueError("Transmitted values differ from the per-account whitelist")


def build():
    dest=OUT/"prompt_audit";dest.mkdir(exist_ok=True)
    if (DATA/"sealed/attempts.jsonl").is_file():
        events=list(read_events(DATA/"sealed/attempts.jsonl"))
    else:
        events=[*read_events(LEDGER),*deepseek.read_deepseek_events()]
    reservations={(e["observation_id"],e["variant"]):e for e in events if e["counted"]}
    summary=[];details=[];systems={}
    for pool in ("holdout","external"):
        rows=list(llm.observations(DATA/f"{pool}_x.csv"))
        base_variants=llm.VARIANTS if pool=="holdout" else EXTERNAL_VARIANTS
        variants=[*base_variants,deepseek.VARIANT]
        for variant in variants:
            is_extra=variant==deepseek.VARIANT
            seen=set(); ok=0; references=Counter(); roles=set(); directions=set()
            form=variant.rsplit("/",1)[1]
            for record in rows:
                e=reservations.get((record["id"],variant))
                if e is None:
                    continue
                if is_extra:
                    body,h=deepseek.build(record,model=e["model"],route=e["provider"])
                else:
                    body,h=(llm.render if pool=="holdout" else remote.build)(record,variant)
                if h!=e["input_hash"]:
                    raise ValueError("Payload differs from the pre-submission hash")
                messages=body["messages"]
                if [m["role"] for m in messages]!=["system","user"] or set(body).intersection({"tools","web_search_options"}):
                    raise ValueError("Unexpected roles or retrieval configuration")
                system,user=messages[0]["content"],messages[1]["content"]
                verify_user(user,form,record["fields"])
                if record["id"] in system+user or {"id","ID","y","AGE","SEX","EDUCATION","MARRIAGE"}.intersection(record["fields"]):
                    raise ValueError("A forbidden field or record ID entered the payload")
                systems.setdefault(variant,system)
                if systems[variant]!=system:
                    raise ValueError("System message differs between customers")
                references["names_taiwan"]+=int("taiwan" in system.lower())
                references["names_uci"]+=int("uci" in system.lower())
                references["numeric_output_example"]+=int('"risk_score":42' in system)
                ok+=1;seen.add(user);roles.update(m["role"] for m in messages)
                directions.add(body["model"])
                details.append({"cohort":pool,"variant":variant,"id":record["id"],"input_sha256":h,
                                "provider":e.get("provider","ollama"),"expected_inputs_match":True,"user_fields":80})
            summary.append({"cohort":pool,"variant":variant,"declared_n":len(rows),"verified_requests":ok,
                            "distinct_customer_messages":len(seen),"roles":",".join(sorted(roles)),
                            "raw":19,"engineered":61,"training_examples_in_user":0,"target_labels_in_user":0,
                            "id_or_demographic_fields":0,"configured_tools":0,"model_ids":",".join(sorted(directions)),**references})
    pd.DataFrame(summary).to_csv(dest/"cohort_contracts.csv",index=False)
    pd.DataFrame(details).to_csv(dest/"verified_input_hashes.csv",index=False)
    (dest/"systems.json").write_text(json.dumps(systems,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    return pd.DataFrame(summary)


if __name__=="__main__":
    print(build()[["cohort","variant","verified_requests","distinct_customer_messages"]].to_string(index=False))
