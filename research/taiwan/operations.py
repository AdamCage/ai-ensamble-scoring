"""Reproduce LLM coverage, billed cost, latency and rejection diagnostics without API calls."""
import json
from collections import Counter

import pandas as pd
import plotly.express as px

from research.llm import read_events
from .prepare import DATA, OUT


def rejection(event):
    if event["status"] != "invalid_response":
        return event["status"]
    response = event.get("invalid_output")
    if not response:
        return "invalid, response not retained"
    try:
        obj = json.loads(response)
    except ValueError:
        return "invalid JSON"
    if not isinstance(obj, dict) or set(obj) != {"status","risk_score","factors","reason"}:
        return "unexpected keys or object type"
    if obj["status"] != "scored":
        return "unexpected status value"
    if obj["reason"] is not None:
        return "unexpected reason"
    if type(obj["risk_score"]) is not int or not 0 <= obj["risk_score"] <= 100:
        return "invalid ordinal score"
    return "invalid factors"


def summarize():
    dest = OUT/"operations"
    dest.mkdir(exist_ok=True)
    events = list(read_events(DATA/"sealed/attempts.jsonl"))
    split = pd.read_csv(DATA/"splits.csv").set_index("id").split
    counts = Counter()
    external_counts = Counter()
    factors = Counter()
    rows = []
    for e in events:
        if e["counted"]:
            counts[e["observation_id"]] += 1
            if e["external"]:
                external_counts[e["observation_id"]] += 1
            continue
        ident = e["observation_id"]
        cohort = split.at[ident]
        variant = e["variant"]
        form = variant.rsplit("/",1)[-1]
        if cohort=="dev":
            if variant.startswith("sensitivity/"):
                cohort = "dev_sensitivity"
            else:
                cohort = "dev_"+e["template_version"]
        scored = e["status"] == "scored"
        row = dict(id=ident,cohort=cohort,variant=variant,model=e["model"],form=form,
                   runner="routerai" if e["external"] else "ollama",status=e["status"],
                   diagnostic=rejection(e),scored=int(scored),
                   cost_rub=float(e["cost_rub"]) if e.get("cost_rub") is not None else (float("nan") if e["external"] else 0),
                   latency_s=e.get("latency_ms",0)/1000,prompt_tokens=e.get("prompt_tokens"),
                   output_tokens=e.get("output_tokens"),returned_model=e.get("returned_model"))
        rows.append(row)
        if scored:
            for name in e["response"]["factors"]:
                factors[(cohort,variant,name)] += 1
    frame = pd.DataFrame(rows)
    frame.to_csv(dest/"calls.csv",index=False)
    summary = frame.groupby(["cohort","variant"],as_index=False).agg(
        observations=("id","nunique"), responses=("status","size"), scored=("scored","sum"),
        coverage=("scored","mean"), billed_rub=("cost_rub","sum"),known_cost_responses=("cost_rub","count"),
        median_seconds=("latency_s","median"), p95_seconds=("latency_s", lambda s:s.quantile(.95)),
        input_tokens=("prompt_tokens","sum"), output_tokens=("output_tokens","sum"))
    summary.to_csv(dest/"by_variant.csv",index=False)
    frame.groupby(["cohort","variant","diagnostic"]).size().rename("n").to_csv(dest/"failures.csv")
    pd.DataFrame([(*k,n) for k,n in factors.items()],
                 columns=["cohort","variant","feature","mentions"]).to_csv(dest/"reported_factors.csv",index=False)
    summary = summary[summary.cohort.isin(["holdout","external"])]
    fig = px.scatter(summary,x="median_seconds",y="coverage",color="cohort",symbol="cohort",hover_name="variant",
                     custom_data=["billed_rub","p95_seconds","responses","input_tokens","output_tokens"],
                     labels={"median_seconds":"Медианная длительность запроса, с","coverage":"Доля валидных ответов",
                             "cohort":"Выборка"})
    fig.update_traces(marker_size=13,hovertemplate="%{hovertext}<br>Покрытие %{y:.1%}<br>Медиана %{x:.2f} с"
                      "<br>p95 %{customdata[1]:.2f} с<br>Вызовов %{customdata[2]}<br>Списано %{customdata[0]:.2f} ₽")
    fig.update_layout(template="plotly_white",yaxis_tickformat=".0%")
    fig.write_html(dest/"coverage_cost_latency.html")
    totals = {"known_billed_rub":frame.cost_rub.sum(),"unpriced_terminals":int(frame.cost_rub.isna().sum()),
              "n_reservations":sum(counts.values()),
              "max_attempts":max(counts.values()),"max_external_attempts":max(external_counts.values()),
              "per_id_distribution":dict(sorted(Counter(counts.values()).items()))}
    (dest/"totals.json").write_text(json.dumps(totals,indent=2)+"\n")


if __name__ == "__main__":
    summarize()
