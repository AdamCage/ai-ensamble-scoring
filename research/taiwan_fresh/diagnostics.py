"""Describe disagreement, ties and financial profiles on the frozen same-card forecasts."""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from research.taiwan_fresh.custody import FORMS, STORE, X
from research.taiwan_fresh.evaluation import aligned


def build():
    f, raw, parts, _ = aligned()
    x = pd.read_csv(X,index_col="id").loc[f.index]
    complete = parts.notna().all(axis=1)
    if not complete.any():
        return
    valid = f.loc[complete]
    z = parts.loc[complete]
    profile = x.loc[complete, ["LIMIT_BAL","PAY_0","BILL_AMT1","PAY_AMT1"]]
    profile = profile.join(raw.loc[complete].add_prefix("answer_")).join(valid[["ensemble","boosting_full","expert","y"]])
    profile["spread"] = z.max(axis=1) - z.min(axis=1)
    profile["spread_band"] = pd.cut(profile.spread, [-.001,.25,.5,.75,1],
                                    labels=["0–0.25","0.25–0.50","0.50–0.75","0.75–1.00"])
    profile.groupby("spread_band",observed=False).agg(n=("y","size"),events=("y","sum"),event_rate=("y","mean"),
        mean_score=("ensemble","mean")).to_csv(STORE/"disagreement.csv")
    profile.to_csv(STORE/"application_examples.csv")
    names = [*FORMS,"ensemble","expert","boosting_full","logistic_full"]
    k = int(np.ceil(.10*len(valid)))
    sets = {name:set(valid[name].sort_index().sort_values(ascending=False,kind="stable").head(k).index) for name in names}
    pairs = []
    for i, first in enumerate(names):
        for second in names[i+1:]:
            common = sets[first]&sets[second]
            pairs.append({"first":first,"second":second,"joint_valid_n":len(valid),"top_n":k,
                          "shared":len(common),"overlap_fraction":len(common)/k,
                          "events_shared":int(valid.loc[sorted(common),"y"].sum()),
                          "spearman":valid[first].corr(valid[second], method="spearman"),
                          "kendall":valid[first].corr(valid[second], method="kendall")})
    pd.DataFrame(pairs).to_csv(STORE/"rank_agreement.csv",index=False)
    ties = []
    for name in names:
        score = valid[name]
        cut = score.nlargest(k).iloc[-1]
        higher, at = score>cut, score==cut
        slots = k-higher.sum()
        ties.append({"model":name,"n":len(valid),"top_n":k,"boundary":cut,"tied_at_boundary":int(at.sum()),
                     "remaining_slots":int(slots),"events_id_tiebreak":int(valid.loc[sorted(sets[name]),"y"].sum()),
                     "expected_events_uniform_tie":valid.loc[higher,"y"].sum()+slots*valid.loc[at,"y"].mean()})
    pd.DataFrame(ties).to_csv(STORE/"quota_ties.csv",index=False)
    slices = []
    for label, mask in {"current_delay":x.PAY_0>0,"no_current_delay":x.PAY_0<=0,
            "limit_below_100k":x.LIMIT_BAL<100_000,"limit_100k_or_above":x.LIMIT_BAL>=100_000}.items():
        sub = f.loc[mask]
        for model in names:
            slices.append({"slice":label,"model":model,"n":len(sub),"events":int(sub.y.sum()),
                           "auc":roc_auc_score(sub.y,sub[model]) if sub.y.nunique()==2 else None})
    pd.DataFrame(slices).to_csv(STORE/"financial_slices.csv",index=False)


if __name__=="__main__":
    build()
