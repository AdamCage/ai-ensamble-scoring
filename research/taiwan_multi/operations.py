"""Rebuild independent operating-period and repetition summaries from terminal receipts."""
import json
from decimal import Decimal
from itertools import accumulate

import numpy as np
import pandas as pd

from .runner import FORMS, STORE


def build():
    checkpoint=json.loads((STORE/"pacing_checkpoint.json").read_bytes())
    events=[json.loads(line) for line in (STORE/"responses.jsonl").read_bytes().splitlines()]
    frame=pd.DataFrame(events)
    if len(frame)!=16000 or frame.duplicated(["id","variant","repeat"]).any():
        raise ValueError("Expected complete individual terminal requests")
    frame["period"]=np.where(frame.post_start_ns.le(checkpoint["last_post_start_ns"]),"initial","paced")
    frame["cost"]=frame.cost_rub.map(lambda x: Decimal(x) if pd.notna(x) else Decimal(0))
    summary=[]
    for label,table in [("all",frame),*list(frame.groupby("period"))]:
        for kind,subset in [("all",table),*list(table.groupby("variant"))]:
            marks=sorted([(int(t),1) for t in subset.post_start_ns.dropna()]
                        +[(int(t),-1) for t in subset.post_end_ns.dropna()])
            summary.append(dict(period=label,format=kind,attempts=len(subset),scored=int(subset.status.eq("scored").sum()),
                         throttled=int(subset.http_status.eq(429).sum()),unpriced=int((~subset.billing_verified).sum()),
                         confirmed_rub=str(sum(subset.cost)),upper_rub=subset.exposure_micro_rub.sum()/1e6,
                         peak_active_posts=max(accumulate(s for _,s in marks),default=0),
                         network_p50_ms=(subset.post_end_ns-subset.post_start_ns).median()/1e6,
                         network_p95_ms=(subset.post_end_ns-subset.post_start_ns).quantile(.95)/1e6,
                         max_input_tokens=subset.prompt_tokens.max()))
    pd.DataFrame(summary).to_csv(STORE/"operations_by_period.csv",index=False)
    rows=[]
    for k in range(1,5):
        prefix=frame.loc[frame.repeat.le(k)]
        valid=prefix.status.eq("scored").groupby([prefix.id,prefix.variant]).sum().unstack()
        rows.append(dict(k=k,attempts=len(prefix),scored=int(prefix.status.eq("scored").sum()),
                         cards_each_format=int(valid[list(FORMS)].ge(1).all(axis=1).sum()),
                         cards_all_repeats=int(valid[list(FORMS)].eq(k).all(axis=1).sum()),
                         confirmed_rub=str(sum(prefix.cost)),upper_rub=prefix.exposure_micro_rub.sum()/1e6))
    pd.DataFrame(rows).to_csv(STORE/"cost_by_prefix.csv",index=False)
    ordered=frame.sort_values(["id","variant","post_start_ns","repeat"]).copy()
    ordered["delivery_order"]=ordered.groupby(["id","variant"]).cumcount()+1
    price=[]
    for (form,number),subset in ordered.groupby(["variant","delivery_order"]):
        known=subset.loc[subset.billing_verified]
        price.append(dict(format=form,physical_delivery_number=number,n=len(subset),verified=len(known),
                          scored=int(subset.status.eq("scored").sum()),confirmed_rub=str(sum(known.cost)),
                          mean_rub_per_verified=float(sum(known.cost)/len(known)) if len(known) else None,
                          mean_prompt_tokens=known.prompt_tokens.mean(),mean_output_tokens=known.output_tokens.mean()))
    pd.DataFrame(price).to_csv(STORE/"cost_by_delivery_order.csv",index=False)
    # Select an example using only the already frozen ID order and coverage.
    counts=frame.status.eq("scored").groupby(frame.id).sum()
    eligible=counts[counts.eq(16)].index
    ident=min(eligible) if len(eligible) else min(counts.index)
    info=next(x for x in map(json.loads,(STORE/"inputs.jsonl").read_bytes().splitlines()) if x["id"]==ident)
    templates=json.loads((STORE/"prompts.json").read_bytes())["payload_templates"]
    for template in templates.values():
        template["messages"][1]["content"]=info["user_json"]
    show=[{"variant":x["variant"],"repeat":x["repeat"],"status":x["status"],"native_value":x.get("value"),
           "response":x.get("visible_response"),"request_sha256":x["input_sha256"]} for x in events if x["id"]==ident]
    pd.DataFrame(show).to_csv(STORE/"example_outputs.csv",index=False)
    (STORE/"example_request.json").write_text(json.dumps({"local_id":ident,"selection":"first all-valid pseudonymous ID, label-blind",
                "user_sha256":info["user_sha256"],"templates":templates,"outputs":show},
                ensure_ascii=False,indent=2)+"\n",encoding="utf-8")


if __name__=="__main__":
    build()
