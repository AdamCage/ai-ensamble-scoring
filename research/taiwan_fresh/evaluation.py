"""Reproduce the paired same-application comparison from the released fresh forecasts."""
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.metrics import auc, brier_score_loss, log_loss, precision_recall_curve

from research.evaluate import compare_auc, metrics, weighted_auc_plan, N_BOOTSTRAP, SEED
from research.taiwan.classification_atlas import plan
from research.taiwan_fresh.custody import FORMS, STORE, Y, verify


CONTROLS = ["expert","boosting","logistic","boosting_full","logistic_full"]
CORE = ["ensemble", *FORMS, *CONTROLS]


def aligned():
    verify()
    pred = pd.read_csv(STORE/"predictions.csv", index_col="id").sort_index()
    ctrl = pd.read_csv(STORE/"controls.csv", index_col="id").sort_index()
    actual = pd.read_csv(Y, index_col="id").sort_index()
    if not (pred.index.equals(ctrl.index) and actual.index.equals(pred.index) and pred.index.is_unique):
        raise ValueError("ID mismatch")
    frame = actual.join(pred[["group"]]).join(ctrl[CONTROLS])
    for model in ("boosting","logistic","boosting_full","logistic_full"):
        frame[model] = expit(frame[model])
    raw = pred[list(FORMS)].astype(float)
    if ((~raw.probability.dropna().between(0,1)).any() or not raw.binary.dropna().isin([0,1]).all()
            or not raw.ordinal5.dropna().isin(range(1,6)).all()
            or not raw.ordinal10.dropna().isin(range(1,11)).all()):
        raise ValueError("Outside registered answer domains")
    parts = raw.assign(ordinal5=(raw.ordinal5-1)/4, ordinal10=(raw.ordinal10-1)/9)
    complete = parts.notna().all(axis=1)
    frame["valid_forms"] = parts.notna().sum(axis=1)
    for form in FORMS:
        frame[form] = parts[form].fillna(frame.expert)
    composites = pd.DataFrame(index=frame.index)
    composites["ensemble"] = parts.mean(axis=1, skipna=False)
    composites["median4"] = parts.median(axis=1, skipna=False)
    composites["vote4"] = (parts >= 0.5).mean(axis=1).where(complete)
    composites["quorum3"] = parts.mean(axis=1).where(frame.valid_forms >= 3)
    for form in FORMS:
        composites["without_"+form] = parts.drop(columns=form).mean(axis=1,skipna=False)
    for name in composites:
        frame[name] = composites[name].round(12).fillna(frame.expert)
    return frame, raw, parts, composites


def ci_auc(frame, name):
    yy = frame.y.to_numpy()
    groups, keys = pd.factorize(frame.group, sort=True)
    rank = weighted_auc_plan(yy, frame[name].to_numpy())
    rng = np.random.default_rng(SEED)
    draws = []
    for _ in range(N_BOOTSTRAP):
        weights = rng.multinomial(len(keys), np.full(len(keys), 1/len(keys)))[groups]
        if weights[yy==0].sum() and weights[yy==1].sum():
            draws.append(rank(weights))
    return np.quantile(draws, (0.025,0.975))


def build():
    frame, raw, parts, composites = aligned()
    measures, selections, curves, matrices, paired, coverage = [], [], [], [], [], []
    scores = [*CORE, *(name for name in composites if name != "ensemble")]
    for name in scores:
        valid = parts[name].notna() if name in FORMS else composites[name].notna() if name in composites else pd.Series(True,index=frame.index)
        coverage.append({"model":name,"valid":int(valid.sum()),"n":len(frame),"coverage":valid.mean()})
    for scope, sub in [("all", frame),("four_valid", frame.loc[frame.valid_forms==4])]:
        if sub.y.nunique()!=2:
            continue
        y = sub.y.to_numpy()
        for name in scores:
            vals = sub[name].to_numpy()
            estimates, curve, quotas = metrics(y, vals, sub.index.to_numpy(dtype=str))
            pr, rec, _ = precision_recall_curve(y, vals)
            counts = sub[name].value_counts().to_numpy()
            lo,hi = ci_auc(sub,name) if name in CORE else (np.nan,np.nan)
            meta = {"scope":scope, "model":name}
            measures.append({**meta,**estimates,"pr_auc":auc(rec,pr),"auc_ci_low":lo,"auc_ci_high":hi,
                             "levels_used": len(counts),"tied_pairs": np.sum(counts*(counts-1))/(len(sub)*(len(sub)-1))})
            curves.append(curve.assign(**meta))
            cm, _ = plan(sub,name,decision_point=.5)(np.ones(len(sub),dtype=int))
            for policy, v in cm.items():
                selections.append({**meta,"policy":policy,"n":len(sub),**v})
                tn,fp,fn,tp = (v[k] for k in ("TN","FP","FN","TP"))
                for actual, predicted, count, by_y, by_pred in ((0,0,tn,tn+fp,tn+fn),(0,1,fp,tn+fp,fp+tp),
                        (1,0,fn,fn+tp,tn+fn),(1,1,tp,fn+tp,fp+tp)):
                    matrices.append({**meta,"policy":policy,"actual":actual,"predicted":predicted,"count":count,
                                     "share_actual":count/by_y if by_y else np.nan,"share_predicted":count/by_pred if by_pred else np.nan})
        for row in compare_auc(sub,"ensemble",[c for c in scores if c!="ensemble"],scope):
            bound=.02 if (scope=="all" and row["control"]=="expert") else 0
            row.update(effect_boundary=bound, primary=bool(bound), status="registered_primary" if bound else "exploratory",
                       decision="above_boundary" if row["ci_low"]>bound else "below_boundary" if row["ci_high"]<bound else "inconclusive")
            paired.append(row)
        for form in FORMS:
            paired.extend(compare_auc(sub,form,["expert","boosting_full","logistic_full"],scope))
    for name, rows in (("metrics",measures),("thresholds",selections),("matrices",matrices),("paired",paired),("coverage",coverage)):
        pd.DataFrame(rows).to_csv(STORE/(name+".csv"),index=False)
    pd.concat(curves,ignore_index=True).to_csv(STORE/"curves.csv",index=False)
    frame.join(raw.add_prefix("direct_")).to_csv(STORE/"paired_scores.csv")
    p = raw.probability.dropna()
    y = frame.loc[p.index,"y"]
    q = pd.cut(p, np.linspace(0,1,11),include_lowest=True)
    cal = pd.DataFrame({"p":p,"y":y}).groupby(q,observed=False).agg(n=("y","size"),events=("y","sum"),observed=("y","mean"),predicted=("p","mean"))
    cal.to_csv(STORE/"calibration_bins.csv")
    pd.DataFrame([{"n":len(y),"events":int(y.sum()),"mean_probability":p.mean(),"observed_rate":y.mean(),
                   "brier":brier_score_loss(y,p),"log_loss":log_loss(y,p,labels=[0,1])}]).to_csv(STORE/"probability_quality.csv",index=False)
    parts.corr(method="spearman").to_csv(STORE/"format_spearman.csv")


if __name__=="__main__":
    build()
