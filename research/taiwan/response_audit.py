"""Explore how external JSON contract failures affect ranking, using saved replies only."""
import json

import pandas as pd

from research.evaluate import compare_auc, indexed_csv
from .prepare import OUT

NAME = "json_score_only_fallback"


def build(events, predictions):
    """Keep only an explicit valid integer risk_score if failure was structural and the answer was saved."""
    relaxed = {}
    for event in events:
        if (event["observation_id"] not in predictions or not event["external"] or event["counted"]
                or not event["variant"].endswith("/json")):
            continue
        score = None
        if event["status"]=="scored":
            score = event["response"]["risk_score"]
        elif event["status"]=="invalid_response" and event.get("invalid_output"):
            try:
                obj = json.loads(event["invalid_output"])
            except ValueError:
                obj = None
            if isinstance(obj,dict) and obj.get("status") != "abstain" and obj.get("reason") is None:
                explicit = obj.get("risk_score")
                if type(explicit) is int and 0 <= explicit <= 100:
                    score = explicit
        relaxed.setdefault(event["observation_id"], {})[event["variant"]] = score
    result = []
    for ident,row in predictions.items():
        scores = list(relaxed[ident].values())
        if len(scores) != 2:
            raise ValueError("Both original JSON calls must have a terminal state")
        complete = all(s is not None for s in scores)
        result.append({"id":ident, NAME:sum(scores)/200 if complete else row["expert"],
                       "relaxed_quorum":complete, "strict_quorum":row["json"]["mean_valid"] is not None})
    return pd.DataFrame(result).set_index("id").sort_index()


def evaluate():
    from .seal import verify
    from .evaluation import checked_pairs
    verify(require_release=True)
    directory = OUT/"evaluation/external"
    result = indexed_csv(OUT/"routerai/score_only_sensitivity.csv")
    frame = checked_pairs("external").join(result, validate="one_to_one")
    comparisons = list(compare_auc(frame,NAME,["llm/json/fallback","boosting_tuned","expert_rule"],
                                   "exploratory_external_score_only"))
    pd.DataFrame(comparisons).to_csv(directory/"score_only_paired.csv",index=False)


if __name__=="__main__":
    evaluate()
