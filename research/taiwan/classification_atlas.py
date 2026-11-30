"""Threshold metrics, probability distributions, PR curves and confusion matrices for supervised models."""
import argparse
import json
import math
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.special import expit
from sklearn.metrics import auc, average_precision_score, precision_recall_curve, roc_auc_score

from research.evaluate import N_BOOTSTRAP, SEED, indexed_csv
from .prepare import OUT

ATLAS=OUT/"atlas"
COHORTS={"dev_oof":"Разработка · OOF","holdout":"Основная выборка","external":"Внешняя выборка"}
FAMILY={"boost":"LightGBM","logit":"Логистическая регрессия"}
POLICIES={"p50":"p ≥ 0,50","top05":"Топ 5%","top10":"Топ 10%","top20":"Топ 20%"}
METRICS={"accuracy":"Accuracy","precision":"Precision","recall":"Recall","f1":"F1",
         "balanced_accuracy":"Balanced accuracy","FPR":"Ошибка I рода · FPR","FNR":"Ошибка II рода · FNR"}
RANKING={"roc_auc":"ROC-AUC","pr_auc_trapezoid":"PR-AUC · трапеции","average_precision":"Average precision"}


def rate(num,den):
    return num/den if den else np.nan


def confusion_metrics(tp,fp,tn,fn):
    recall,spec=rate(tp,tp+fn),rate(tn,tn+fp)
    return dict(accuracy=rate(tp+tn,tp+fp+tn+fn),precision=rate(tp,tp+fp),recall=recall,
                f1=rate(2*tp,2*tp+fp+fn),balanced_accuracy=(recall+spec)/2,
                FPR=rate(fp,fp+tn),FNR=rate(fn,fn+tp),specificity=spec,NPV=rate(tn,tn+fn),
                TP=tp,FP=fp,TN=tn,FN=fn)


def plan(frame,model,decision_point=0.0):
    s=frame[model].to_numpy()
    order=np.lexsort((frame.index.to_numpy(),-s))
    target=frame.y.to_numpy()[order]
    score=s[order]
    starts=np.r_[0,np.flatnonzero(np.diff(score)!=0)+1]
    p50=(score>=decision_point).sum()  # 0 on logit scale, 0.5 on an ordinal [0,1] scale

    def measure(weights):
        w=weights[order]
        pos=w*target
        cumulative=np.cumsum(w); positives=np.cumsum(pos)
        total=int(cumulative[-1]); events=int(positives[-1]); negatives=total-events
        if not (events and negatives):
            return None
        tp=int(positives[p50-1]) if p50 else 0
        k=int(cumulative[p50-1]) if p50 else 0
        counts={"p50":(tp,k)}
        for policy,quota in (("top05",.05),("top10",.10),("top20",.20)):
            k=math.ceil(total*quota)
            i=int(cumulative.searchsorted(k))
            before=int(cumulative[i-1]) if i else 0
            known=int(positives[i-1]) if i else 0
            counts[policy]=(known+(k-before)*int(target[i]),k)
        metrics={q:confusion_metrics(t,k-t,negatives-(k-t),events-t) for q,(t,k) in counts.items()}
        pp=np.add.reduceat(pos,starts); ww=np.add.reduceat(w,starts)
        mask=ww>0; pp=pp[mask]; nn=ww[mask]-pp
        cp,cn=np.cumsum(pp),np.cumsum(nn)
        precision=cp/(cp+cn); recall=cp/events
        ranking=dict(roc_auc=np.sum((np.r_[0,cp[:-1]]+.5*pp)*nn)/(events*negatives),
                     pr_auc_trapezoid=np.trapezoid(np.r_[1,precision],np.r_[0,recall]),
                     average_precision=np.sum(pp*precision)/events)
        return metrics,ranking
    return measure


def detailed(cohort,frame,selected):
    n=len(frame); y=frame.y.to_numpy()
    named=[c for c in frame if c.startswith("boosting_") or c.startswith("logit_")]
    tables=[]; rankings=[]; matrices=[]; probs=[]; curves=[]; hist=[]
    subsets={cohort:np.ones(n,dtype=bool)}
    if cohort=="dev_oof":
        subsets.update({f"dev_fold_{f}":frame.fold.eq(f).to_numpy() for f in sorted(frame.fold.unique())})
    for split,mask in subsets.items():
        sub=frame.loc[mask];yy=sub.y.to_numpy()
        for model in named:
            family="logit" if model.startswith("logit_") else "boost"
            cm,rk=plan(sub,model)(np.ones(len(sub),dtype=int))
            metadata={"cohort":cohort,"split":split,"model":model,"family":family,
                      "n":len(sub),"events":int(yy.sum()),"groups":sub.group.nunique()}
            rankings.append({**metadata,**rk})
            for policy,vals in cm.items():
                tables.append({**metadata,"policy":policy,**vals})
                tn,fp,fn,tp=(vals[k] for k in ("TN","FP","FN","TP"))
                for actual,pred,count,row,col in ((0,0,tn,tn+fp,tn+fn),(0,1,fp,tn+fp,fp+tp),
                                                  (1,0,fn,fn+tp,tn+fn),(1,1,tp,fn+tp,fp+tp)):
                    matrices.append({**metadata,"policy":policy,"actual":actual,"predicted":pred,"count":count,
                                     "share_actual":rate(count,row),"share_predicted":rate(count,col),"share_all":count/len(sub)})
            if split!=cohort or model!=selected[family]:
                continue
            p=expit(sub[model].to_numpy())
            precision,recall,limits=precision_recall_curve(yy,p)
            if not np.allclose([rk["roc_auc"],rk["average_precision"],rk["pr_auc_trapezoid"]],
                               [roc_auc_score(yy,p),average_precision_score(yy,p),auc(recall,precision)],atol=1e-12):
                raise ValueError(f"{split} {model} disagrees with sklearn ranking metrics")
            curves.append(pd.DataFrame({"cohort":cohort,"family":family,"model":model,"precision":precision,
                          "recall":recall,"threshold":np.r_[limits,np.nan],"prevalence":yy.mean()}))
            probs.append(pd.DataFrame({"id":sub.index,"cohort":cohort,"family":family,"model":model,
                                       "y":yy,"raw_margin":sub[model].to_numpy(),"probability":p}))
            for label in (0,1):
                vv=p[yy==label]; counts,edges=np.histogram(vv,np.linspace(0,1,41))
                for l,r,k in zip(edges[:-1],edges[1:],counts):
                    hist.append({"cohort":cohort,"family":family,"model":model,"y":label,"n_class":len(vv),
                                 "left":l,"right":r,"count":k,"class_share":k/len(vv)})
    return tuple(pd.DataFrame(x) for x in (tables,rankings,matrices)),pd.concat(probs),pd.concat(curves),pd.DataFrame(hist)


def uncertainty(cohort,frame,selected):
    group,keys=pd.factorize(frame.group,sort=True)
    rng=np.random.default_rng(SEED)
    funcs={key:plan(frame,model) for key,model in selected.items()}
    fields=[(p,m) for p in POLICIES for m in METRICS]+[("ranking",m) for m in RANKING]
    def flatten(est):
        m,r=est
        return np.array([r[k] if p=="ranking" else m[p][k] for p,k in fields])
    samples={k:[] for k in [*selected,"boost_minus_logit"]}
    def add(target,w):
        pair={k:func(w) for k,func in funcs.items()}
        if any(v is None for v in pair.values()):return
        pair={k:flatten(v) for k,v in pair.items()};pair["boost_minus_logit"]=pair["boost"]-pair["logit"]
        for k,v in pair.items():target[k].append(v)
    original={k:[] for k in samples}
    add(original,np.ones(len(frame),dtype=int))
    for _ in range(N_BOOTSTRAP):
        w=np.bincount(rng.integers(len(keys),size=len(keys)),minlength=len(keys))[group];add(samples,w)
    rows=[]
    for key,sample in samples.items():
        arr=np.array(sample)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore",RuntimeWarning)
            lo,hi=np.nanquantile(arr,[.025,.975],axis=0)
        for j,(p,m) in enumerate(fields):
            rows.append(dict(cohort=cohort,model=selected.get(key,key),family=key,metric=m,policy=p,
                             value=original[key][0][j],ci_low=lo[j],ci_high=hi[j],
                             valid_replicates=np.isfinite(arr[:,j]).sum(),n=len(frame),events=frame.y.sum()))
    return pd.DataFrame(rows)


def publish(cohorts, family, selected, defs):
    folder=ATLAS/("supervised_"+family);folder.mkdir(parents=True,exist_ok=True)
    model=selected[family]; name=FAMILY[family]
    slug=lambda r:r.copy().loc[r.family==family]
    data={key:slug(frame) for key,frame in defs.items()}
    for key,frame in data.items():
        frame.to_csv(folder/(key+".csv"),index=False)
    plotrows=[]
    def save(fig,key,title,src,desc,footer):
        fig.suptitle(title,fontsize=15,fontweight="semibold",x=.06,ha="left",y=.99)
        fig.text(.06,.018,footer,fontsize=9,color="#56646a")
        fig.tight_layout(rect=(0,.06,1,.93));fig.savefig(folder/(key+".png"),dpi=155,bbox_inches="tight")
        plt.close(fig)
        plotrows.append(dict(section=name,title=title,file=key+".png",data=src+".csv",description=desc))
    for cohort in cohorts:
        cm=data["matrices"].query("split==@cohort and model==@model")
        metric=data["metrics"].query("split==@cohort and model==@model")
        pr=data["curves"].query("cohort==@cohort")
        ranks=data["ranking"].query("split==@cohort and model==@model").iloc[0]
        foot=f"{name} · {COHORTS[cohort]} · n={int(ranks.n):,}, событий {int(ranks.events):,}"
        for key,policies,title in (("cut",["p50"],"Матрица ошибок при пороге 0,50"),
                                   ("quota",["top05","top10","top20"],"Матрицы ошибок при квотах 5%, 10% и 20%")):
            cols=["count","share_actual","share_predicted"]
            fig,axes=plt.subplots(len(policies),3,figsize=(11.5,2.95*len(policies)+1.4),squeeze=False)
            for i,policy in enumerate(policies):
                rows=cm[cm.policy==policy]
                for j,col in enumerate(cols):
                    ax=axes[i,j];v=rows.pivot(index="actual",columns="predicted",values=col)
                    if col=="count":sns.heatmap(v,annot=True,fmt=".0f",cmap="Blues",cbar=False,ax=ax,annot_kws={"fontsize":15})
                    else:sns.heatmap(v,annot=True,fmt=".1%",cmap="GnBu",vmin=0,vmax=1,cbar=False,ax=ax,annot_kws={"fontsize":15})
                    ax.set(title=POLICIES[policy]+" · "+["Количество","По фактическому классу","По прогнозу"][j],
                           xlabel="Прогноз класса",ylabel="Фактический класс")
            save(fig,cohort+"_matrix_"+key,title,"matrices","Положительный класс 1 — дефолт. Строки соответствуют факту, столбцы — прогнозу. В CSV также есть нормировка на весь пул.",foot)
        fig,ax=plt.subplots(figsize=(11,4.7))
        heat=metric.set_index("policy").loc[list(POLICIES),list(METRICS)].rename(index=POLICIES,columns=METRICS)
        sns.heatmap(heat,annot=True,fmt=".3f",vmin=0,vmax=1,cmap="YlGnBu",ax=ax,cbar=False);ax.set(xlabel="",ylabel="")
        ax.tick_params(axis="x",rotation=18)
        save(fig,cohort+"_metrics","Метрики классификации по правилам отбора","metrics","Accuracy, precision, recall, F1, balanced accuracy, FPR и FNR. Деление на ноль отмечено пропуском.",foot)
        fig,axes=plt.subplots(1,2,figsize=(11,4.7))
        mm=metric.set_index("policy").loc[list(POLICIES)]
        for ax,fields,yl in zip(axes,[["FP","FN"],["FPR","FNR"]],["Число ошибок","Условная доля ошибок"]):
            for i,k in enumerate(fields):
                ax.bar(np.arange(4)+(i-.5)*.37,mm[k],.36,label=k,color=["#ab633e","#3d7086"][i])
            ax.set_xticks(range(4),list(POLICIES.values()));ax.set_ylabel(yl);ax.legend()
        save(fig,cohort+"_errors","Ошибки первого и второго рода в абсолютных и относительных единицах","metrics",
             "FP — ложная тревога среди недефолтов. FN — пропущенный дефолт. Для FPR знаменатель — все фактические y=0, для FNR — все y=1.",foot)
        fig,ax=plt.subplots(figsize=(8,5.3));ax.plot(pr.recall,pr.precision,color="#126d6b",label="PR-кривая",lw=2)
        ax.axhline(pr.prevalence.iloc[0],ls="--",color="grey",label="Доля событий")
        for j,policy in enumerate(POLICIES):
            row=mm.loc[policy];ax.scatter(row.recall,row.precision,s=38,label=POLICIES[policy])
        ax.set(xlabel="Recall · полнота",ylabel="Precision · точность",xlim=(0,1.01),ylim=(0,1.03))
        ax.text(.99,.97,f"PR-AUC {ranks.pr_auc_trapezoid:.3f}  ·  AP {ranks.average_precision:.3f}",ha="right",va="top",transform=ax.transAxes)
        ax.legend(fontsize=8);save(fig,cohort+"_pr","Precision–recall и рабочие точки","curves",
             "PR-AUC — площадь методом трапеций. Average precision — сумма precision с весами по приращениям recall. Точки квот учитывают разрешение ничьих.",foot)
        h=data["probability_histogram"].query("cohort==@cohort")
        fig,axes=plt.subplots(1,2,figsize=(11.3,4.6))
        for ax,m,yl in zip(axes,["class_share","count"],["Доля внутри фактического класса","Число клиентов"]):
            for label in (0,1):
                v=h[h.y==label];ax.stairs(v[m],np.r_[v.left.to_numpy(),v.right.iloc[-1]],linewidth=1.8,color=["#46789b","#b55537"][label],label=f"y={label} · n={v.n_class.iloc[0]}")
            ax.axvline(.5,ls="--",color="grey");ax.set(xlabel="Вероятностный выход модели",ylabel=yl,xlim=(0,1));ax.legend(fontsize=8)
        save(fig,cohort+"_probabilities","Распределение вероятностей по фактическому таргету","probability_histogram",
             "Одинаковые 40 интервалов на [0,1] во всех выборках. Слева распределение каждого класса приведено к сумме 1. Справа показан размер каждого столбца.",foot)
        fig,ax=plt.subplots(figsize=(10.5,5.1))
        ci=data["intervals"].query("cohort==@cohort and policy=='p50'").set_index("metric").loc[list(METRICS)]
        for i,r in enumerate(ci.itertuples()):
            ax.plot([r.ci_low,r.ci_high],[i,i],color="#397c78",lw=2);ax.scatter(r.value,i,color="#1b595a",s=34)
        ax.set_yticks(range(len(ci)),list(METRICS.values()));ax.invert_yaxis();ax.set_xlabel("Значение и 95%-й интервал при пороге 0,50")
        save(fig,cohort+"_intervals","Неопределённость пороговых метрик","intervals","Парные групповые перевыборки для обеих моделей. Таблица содержит также интервалы при квотах.",foot)
        variants=data["metrics"].query("split==@cohort and policy=='p50'").set_index("model")[list(METRICS)].sort_values("balanced_accuracy",ascending=False)
        fig,ax=plt.subplots(figsize=(12,max(5,.37*len(variants)+2)))
        sns.heatmap(variants.rename(columns=METRICS),annot=True,fmt=".2f",cmap="YlGnBu",vmin=0,vmax=1,cbar=False,ax=ax)
        ax.set(xlabel="",ylabel="");ax.tick_params(axis="x",rotation=18)
        save(fig,cohort+"_variants","Все варианты семейства при пороге 0,50","metrics","Порядок строк описательный. Основную модель ранее выбрали по разработке.",foot)
    # A single common-scale panel makes the split-by-target requirement explicit.
    h=data["probability_histogram"]
    fig,axes=plt.subplots(1,2,figsize=(11.2,4.7),sharex=True)
    for y,ax in enumerate(axes):
        for cohort in cohorts:
            v=h[(h.cohort==cohort)&(h.y==y)];ax.stairs(v.class_share,np.r_[v.left.to_numpy(),v.right.iloc[-1]],label=COHORTS[cohort],lw=1.8)
        ax.set(title=f"Фактический y={y}",xlabel="Вероятностный выход модели",ylabel="Доля внутри класса");ax.legend(fontsize=8)
    save(fig,"probability_by_sample","Распределение вероятностей в разрезе выборки и таргета","probability_histogram","Одинаковые интервалы и ось вероятностей для всех выборок. Доли вычислены внутри каждой пары «выборка × класс».",name)
    fig,ax=plt.subplots(figsize=(8.5,5.4))
    for cohort in cohorts:
        v=data["curves"].query("cohort==@cohort")
        line,=ax.plot(v.recall,v.precision,label=COHORTS[cohort]);ax.axhline(v.prevalence.iloc[0],ls=":",color=line.get_color())
    ax.set(xlabel="Recall",ylabel="Precision",xlim=(0,1.01),ylim=(0,1.01));ax.legend(fontsize=8)
    save(fig,"pr_by_sample","PR-кривые по выборкам","curves","Пунктир каждой выборки показывает её частоту дефолта. Для изменения кривой существенна и эта частота.",name)
    pd.DataFrame(plotrows).to_csv(folder/"catalog.csv",index=False)


def run(final):
    metadata=json.loads((OUT/"ml/metadata.json").read_text())
    selected={"boost":"boosting_tuned","logit":metadata["logit_best_overall"]["model"]}
    dev=indexed_csv(OUT/"ml/scores_oof.csv")
    # Include the six-ratio sensitivity on the same IDs in the full model-family matrix.
    expanded=indexed_csv(OUT/"ml/scores_median_ratios_oof.csv")
    model="boosting_median_ratios_fixed"
    dev=dev.join(expanded[[model]],validate="one_to_one")
    frames={"dev_oof":dev}
    if final:
        from .evaluation import checked_pairs
        for cohort in ("holdout","external"):
            frames[cohort]=checked_pairs(cohort)
    combined={key:[] for key in ["metrics","ranking","matrices","probabilities","curves","probability_histogram","intervals"]}
    for cohort,frame in frames.items():
        (m,r,c),p,curves,h=detailed(cohort,frame,selected)
        ds=(m,r,c,p,curves,h,uncertainty(cohort,frame,selected))
        for k,d in zip(combined,ds):combined[k].append(d)
    combined={k:pd.concat(rows,ignore_index=True) for k,rows in combined.items()}
    sns.set_theme(style="whitegrid",rc={"font.family":"DejaVu Sans"})
    for family in selected:
        publish(frames.keys(),family,selected,combined)
    combined["intervals"].query("family=='boost_minus_logit'").to_csv(ATLAS/"paired_threshold_metrics.csv",index=False)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--released",action="store_true",help="Include both signed test splits")
    run(parser.parse_args().released)
