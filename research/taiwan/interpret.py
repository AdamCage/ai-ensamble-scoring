"""Plot paired estimates and characterize held-out disagreements using released results."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import roc_auc_score

from research.evaluate import compare_auc, top_ids
from .prepare import DATA, OUT
from .evaluation import checked_pairs
from .seal import verify

JSON = "llm/json/fallback"
BOOST = "boosting_tuned"
EXPERT = "expert_rule"


def describe(cohort, features):
    dest = OUT/"evaluation"/cohort
    score = checked_pairs(cohort)
    x = features.loc[score.index]
    top = {col:set(top_ids(score[col],.1)) for col in (JSON,BOOST,EXPERT)}
    membership = np.select(
        [score.index.isin(top[JSON] & top[BOOST]), score.index.isin(top[JSON]-top[BOOST]),
         score.index.isin(top[BOOST]-top[JSON])],["both","llm_only","boosting_only"],"neither")
    profiles = score[["group","y",JSON,BOOST,"llm/json/spread"]].join(x[[
        "PAY_0","delay_recency_6m","delay_max_6m","delay_count_6m","util_sep","coverage_pooled_5m","LIMIT_BAL"]])
    profiles["top10"] = membership
    profiles["llm_rank_pct"] = score[JSON].rank(pct=True)
    profiles["boosting_rank_pct"] = score[BOOST].rank(pct=True)
    profiles["abs_rank_gap"] = (profiles.llm_rank_pct-profiles.boosting_rank_pct).abs()
    profiles.to_csv(dest/"case_profiles.csv")
    profiles.groupby("top10").agg(n=("y","size"),events=("y","sum"),bad_rate=("y","mean"),
        median_delay=("delay_count_6m","median"),median_util=("util_sep","median"),
        median_coverage=("coverage_pooled_5m","median")).to_csv(dest/"case_summary.csv")
    slices = {"all":np.full(len(x),True),"current_positive":x.PAY_0>0,"current_nonpositive":x.PAY_0<=0,
              "earlier_delay_only":x.delay_recency_6m.between(1,5),"no_recorded_delay":x.delay_recency_6m==6,
              "limit_below_100k":x.LIMIT_BAL<100_000,"limit_100k_or_more":x.LIMIT_BAL>=100_000}
    pairs, rates = [], []
    for label,idx in slices.items():
        subset = score.loc[idx]
        for s in (JSON,BOOST,EXPERT):
            rates.append({"slice":label,"model":s,"n":len(subset),"events":int(subset.y.sum()),
                "event_rate":subset.y.mean(),"auc":roc_auc_score(subset.y,subset[s]) if subset.y.nunique()==2 else None})
        if label!="all":
            pairs.extend(compare_auc(subset,JSON,[BOOST,EXPERT],label))
    pd.DataFrame(rates).to_csv(dest/"economic_slices.csv",index=False)
    pd.DataFrame(pairs).to_csv(dest/"paired_slices.csv",index=False)


def forest():
    rows = []
    for name in ("holdout","external"):
        folder = OUT/"evaluation"/name
        comparison = pd.read_csv(folder/"paired_bootstrap.csv")
        for control in (EXPERT,BOOST):
            row, = comparison.loc[(comparison.scope=="whole") & (comparison.candidate==JSON)
                                  & (comparison.control==control)].to_dict("records")
            rows.append(dict(cohort=name,control=control,estimate=row["delta_auc"],low=row["ci_low"],high=row["ci_high"]))
    data = pd.DataFrame(rows)
    data.to_csv(OUT/"evaluation/figure_contrasts.csv",index=False)
    sns.set_theme(style="whitegrid",font="DejaVu Sans")
    fig,ax=plt.subplots(figsize=(9,3.8))
    for y,row in enumerate(rows):
        x=row["estimate"]
        clr="#146966" if row["cohort"]=="holdout" else "#b05025"
        ax.errorbar(x,y,xerr=[[x-row["low"]],[row["high"]-x]],fmt="o",capsize=4,lw=2,color=clr)
    ax.axvline(0,color="#39424a",lw=1)
    ax.axvline(.02,color="#7f7f7f",ls=":",lw=1.2,label="Порог для основного сравнения с правилом")
    ax.set_yticks(range(4),["Gemma − правило · 1 000","Gemma − LightGBM · 1 000",
                            "RouterAI − правило · 500","RouterAI − LightGBM · 500"])
    ax.invert_yaxis()
    ax.grid(axis="y",visible=False)
    ax.set_xlabel("Разница ROC-AUC и парный 95%-й интервал")
    ax.legend(loc="upper center", bbox_to_anchor=(.5,-.23),frameon=False,fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT/"evaluation/figure_contrasts.png",dpi=180,bbox_inches="tight")
    plt.close(fig)


if __name__=="__main__":
    verify(require_release=True)
    features=pd.read_parquet(DATA/"feature_matrix.parquet").set_index("id")
    for pool in ("holdout","external"):
        describe(pool,features)
    forest()
