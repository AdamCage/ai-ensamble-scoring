"""Reproduce the two outcome-based panels of the scientific atlas from paired predictions."""
import math

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.special import expit
from sklearn.metrics import brier_score_loss, log_loss

from research.evaluate import SEED,N_BOOTSTRAP,weighted_auc_plan
from .evaluation import checked_pairs
from .interpret import JSON, BOOST, EXPERT
from .prepare import OUT
from .seal import verify

DEST=OUT/"atlas/performance"
TEXT="llm/text/fallback"
LOGIT="logit_ohe_yeo_johnson"
NAMES={JSON:"LLM · JSON",TEXT:"LLM · текст",BOOST:"LightGBM",LOGIT:"Логит",EXPERT:"Правило"}
COLORS={JSON:"#007975",TEXT:"#53a399",BOOST:"#455d99",LOGIT:"#885981",EXPERT:"#bc672d"}


def wilson(success,n):
    p=success/n
    z=1.959964
    mid=(p+z*z/(2*n))/(1+z*z/n)
    span=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/(1+z*z/n)
    return mid-span,mid+span


def absolute_intervals(frame):
    y=frame.y.to_numpy()
    groups,keys=pd.factorize(frame.group,sort=True)
    rng=np.random.default_rng(SEED)
    weights=np.stack([np.bincount(rng.integers(len(keys),size=len(keys)),minlength=len(keys))[groups]
                      for _ in range(N_BOOTSTRAP)])
    result=[]
    for model in NAMES:
        sc=frame[model].to_numpy()
        ix=np.lexsort((frame.index.to_numpy(),-sc))
        target=y[ix]
        cuts=np.r_[0,np.flatnonzero(np.diff(sc[ix])!=0)+1]
        auc=weighted_auc_plan(y,sc)
        def stat(w):
            ws=w[ix]
            pos=np.add.reduceat(ws*target,cuts)
            neg=np.add.reduceat(ws*(1-target),cuts)
            cp,cn=np.cumsum(pos),np.cumsum(neg)
            if cp[-1]==0 or cn[-1]==0:
                return np.full(6,np.nan)
            precision=np.divide(cp,cp+cn,out=np.zeros(len(cp),dtype=float),where=(cp+cn)>0)
            quota=math.ceil(.1*ws.sum())
            prev=np.r_[0,np.cumsum(ws)[:-1]]
            events=(np.minimum(ws,np.maximum(quota-prev,0))*target).sum()
            return (auc(w), (precision*pos).sum()/cp[-1],np.max(cp/cp[-1]-cn/cn[-1]),
                    events/cp[-1],events/quota,(events/quota)/(cp[-1]/ws.sum()))
        estimation=stat(np.ones(len(y),dtype=int))
        ci=np.nanquantile([stat(w) for w in weights], [.025,.975],axis=0)
        for i,k in enumerate(("ROC-AUC","AP","KS","Recall@10%","Precision@10%","Lift@10%")):
            result.append(dict(model=model,name=NAMES[model],metric=k,value=estimation[i],lo=ci[0,i],hi=ci[1,i]))
    return pd.DataFrame(result)


def build():
    verify(require_release=True)
    DEST.mkdir(parents=True,exist_ok=True)
    sns.set_theme(style="whitegrid",font_scale=.98,rc={"font.family":"DejaVu Sans"})
    items=[]
    for cohort,caption in (("holdout","Основная выборка · локальные Gemma"),("external","Внешняя выборка · RouterAI")):
        folder=OUT/"evaluation"/cohort
        frame=checked_pairs(cohort); y=frame.y.to_numpy()
        n,e=len(frame),int(y.sum())
        def save(fig,name,title,data,description):
            file=f"{cohort}_{name}"
            data.to_csv(DEST/(file+".csv"),index=False)
            fig.suptitle(title,fontsize=15,fontweight="semibold",x=.06,ha="left",y=.99)
            fig.text(.06,.018,f"{caption} · n={n:,} · дефолтов {e} · группы {frame.group.nunique()}",fontsize=9,color="#56646a")
            fig.tight_layout(rect=(0,.06,1,.93));fig.savefig(DEST/(file+".png"),dpi=155,bbox_inches="tight")
            plt.close(fig)
            items.append(dict(section=caption,title=title,file=file+".png",data=file+".csv",description=description))
        intervals=absolute_intervals(frame)
        for block,nmetrics in (("discrimination",["ROC-AUC","AP","KS"]),("quota_ci",["Recall@10%","Precision@10%","Lift@10%"])):
            fig,axes=plt.subplots(1,3,figsize=(11.8,4.2))
            for ax,m in zip(axes,nmetrics):
                sub=intervals[intervals.metric==m]
                for i,(_,r) in enumerate(sub.iterrows()):
                    ax.plot([r.lo,r.hi],[i,i],color=COLORS[r.model],lw=2);ax.scatter(r.value,i,color=COLORS[r.model],zorder=3)
                ax.set_yticks(range(len(sub)),sub.name.to_list());ax.invert_yaxis();ax.set_xlabel(m)
            save(fig,block,"Различимость и неопределённость" if block=="discrimination" else "Охват событий при квоте 10%",
                 intervals[intervals.metric.isin(nmetrics)],"95%-е интервалы для каждой модели, 2 000 перевыборок целых групп. На квоте проводится повторное ранжирование с разрешением равенств по ID.")

        curve=pd.read_csv(folder/"roc_pr.csv")
        for kind,name,xlabel,ylabel in (("roc","ROC-кривые","Доля ложных срабатываний","Доля обнаруженных дефолтов"),
                                         ("pr","Кривые precision–recall","Полнота","Точность")):
            fig,axes=plt.subplots(1,2,figsize=(11,4.8))
            sub=curve.loc[(curve.scope=="whole")&(curve.curve==kind)&curve.model.isin(NAMES)]
            for ax in axes:
                for model in NAMES:
                    c=sub[sub.model==model];ax.plot(c.x,c.y,color=COLORS[model],label=NAMES[model],lw=1.5)
                if kind=="roc":ax.plot([0,1],[0,1],"--",color="grey",lw=.8)
                else:ax.axhline(e/n,ls="--",color="grey",lw=.8)
                ax.set(xlabel=xlabel,ylabel=ylabel,ylim=(-.02,1.02))
            axes[0].set_title("Весь диапазон");axes[1].set(xlim=(0,.25),title="Первые 25% горизонтальной шкалы")
            axes[0].legend(fontsize=8);save(fig,kind,name,sub,"Показаны все ID, включая экспертную подстановку при неполном кворуме. Пунктир — случайное ранжирование.")

        qs=[];dec=[];ranks=[]
        for model in NAMES:
            score=frame[model]
            order=score.sort_index().sort_values(ascending=False,kind="stable").index
            labels=frame.loc[order,"y"].to_numpy()
            for q in [.01,.025,.05,.075,.1,.15,.2,.25,.3,.4,.5,.75,1]:
                m=math.ceil(q*n);tp=labels[:m].sum();fp=m-tp;fn=e-tp;tn=n-e-fp
                pr=tp/m;rec=tp/e;spec=tn/(n-e)
                denominator=np.sqrt(float((tp+fp)*(tp+fn)*(tn+fp)*(tn+fn)))
                qs.append(dict(model=model,name=NAMES[model],quota=q,selected=m,TP=tp,FP=fp,TN=tn,FN=fn,
                     precision=pr,recall=rec,specificity=spec,balanced_accuracy=(rec+spec)/2,
                     F1=2*tp/(2*tp+fp+fn),MCC=(tp*tn-fp*fn)/denominator if denominator else 0,
                     lift=pr/(e/n),false_positive_rate=1-spec))
            for j,grp in enumerate(np.array_split(order,10),1):
                count=len(grp);events=frame.loc[grp,"y"].sum();lo,hi=wilson(events,count)
                dec.append(dict(model=model,name=NAMES[model],decile=j,n=count,events=events,bad_rate=events/count,lo=lo,hi=hi))
            rank=score.rank(method="average",pct=True)
            for label in (0,1):
                series=rank[frame.y==label]
                for pct in np.linspace(0,1,51):
                    ranks.append(dict(model=model,name=NAMES[model],y=label,quantile=pct,rank=series.quantile(pct)))
        qs=pd.DataFrame(qs);dec=pd.DataFrame(dec);ranks=pd.DataFrame(ranks)
        for key,metrics,title in (("gains",["recall","lift"],"Кумулятивный охват дефолтов и lift по квотам"),
                                  ("precision",["precision","specificity"],"Точность отбора и специфичность по квотам"),
                                  ("classification",["F1","MCC","balanced_accuracy"],"F1, MCC и сбалансированная точность по квотам"),
                                  ("mistakes",["FP","FN"],"Два вида ошибок при расширении квоты")):
            fig,axes=plt.subplots(1,len(metrics),figsize=(5*len(metrics),4.4))
            for ax,m in zip(axes,metrics):
                for model in NAMES:
                    v=qs[qs.model==model];ax.plot(v.quota*100,v[m],".-",color=COLORS[model],label=NAMES[model],ms=4)
                ax.set(xlabel="Доля отобранных карт, %",ylabel=m)
            axes[0].legend(fontsize=8)
            save(fig,key,title,qs[["name","model","quota","selected",*metrics]],"Порог — квота в ранжированном списке. Все числа рассчитаны на естественной доле исходов.")
        fig,axes=plt.subplots(2,3,figsize=(12,7),sharex=True,sharey=True)
        for ax,model in zip(axes.ravel(),NAMES):
            v=dec[dec.model==model];ax.fill_between(v.decile,v.lo,v.hi,color=COLORS[model],alpha=.14)
            ax.plot(v.decile,v.bad_rate,"o-",color=COLORS[model],ms=4);ax.axhline(e/n,ls="--",color="grey",lw=.8)
            ax.set(title=NAMES[model],xlabel="Дециль риска · 1 самый высокий",ylabel="Доля дефолтов")
        axes.ravel()[-1].axis("off")
        save(fig,"deciles","Наблюдаемая доля дефолтов в десяти децилях",dec,
             "Децили одинакового размера. Лента — описательный интервал Уилсона для доли, групповые интервалы по моделям приведены отдельно.")
        fig,axes=plt.subplots(1,2,figsize=(11,4.5))
        for label,ax in enumerate(axes):
            for model in NAMES:
                v=ranks[(ranks.y==label)&(ranks.model==model)]
                ax.plot(v["quantile"]*100,v["rank"]*100,color=COLORS[model],label=NAMES[model])
            ax.plot([0,100],[0,100],"--",color="grey",lw=.8)
            ax.set(title=f"Фактическое y={label}",xlabel="Процентиль внутри фактического класса",ylabel="Процентиль риска в выборке")
        axes[0].legend(fontsize=8)
        save(fig,"class_ranks","Места фактических дефолтов и недефолтов в ранжировании",ranks,"Сопоставимые процентильные шкалы устраняют различия технических шкал исходных баллов.")

        case=pd.read_csv(folder/"case_summary.csv")
        fig,axes=plt.subplots(1,2,figsize=(10,4.4))
        cats={"both":"Обе","llm_only":"Только LLM","boosting_only":"Только ML","neither":"Ни одна"}
        c=case.set_index("top10").reindex(cats).fillna(0)
        for ax,col,lab in zip(axes,["events","bad_rate"],["Количество дефолтов","Доля дефолтов"]):
            ax.bar(cats.values(),c[col],color=["#456e71","#51a39e","#6578a0","#b0b8b8"])
            ax.tick_params(axis="x",rotation=18);ax.set_ylabel(lab)
        save(fig,"top_overlap","Кого поймали верхние 10% LLM и LightGBM",case,"Четыре непересекающиеся группы по принадлежности к верхнему децилю каждой модели.")
        slices=pd.read_csv(folder/"economic_slices.csv")
        translations={"all":"Все","current_positive":"Текущая просрочка","current_nonpositive":"Без текущей",
                  "earlier_delay_only":"Только прошлая","no_recorded_delay":"Без положительных кодов",
                  "limit_below_100k":"Лимит <100 тыс.","limit_100k_or_more":"Лимит ≥100 тыс."}
        fig,ax=plt.subplots(figsize=(11,5.1))
        for j,model in enumerate([JSON,BOOST,EXPERT]):
            v=slices[slices.model==model].set_index("slice").loc[list(translations)]
            ax.scatter(v.auc,np.arange(len(v))+(j-1)*.18,color=COLORS[model],label=NAMES[model],s=38)
        ax.set_yticks(range(len(v)),[f"{lab} · n={v.loc[k,'n']}" for k,lab in translations.items()])
        ax.legend(fontsize=8);ax.set_xlabel("ROC-AUC внутри подгруппы");ax.axvline(.5,ls=":",color="grey")
        save(fig,"slices","Как меняется ранжирование при другой истории просрочки",slices,"Срезы пересекаются. Число событий и доля исхода сохранены для каждой точки.")

        # Native model logits have a probability transform; no probability interpretation is imposed on ordinal LLM scores.
        reliability=[];errors=[]
        fig,axes=plt.subplots(1,2,figsize=(10.8,4.7),sharex=True,sharey=True)
        for ax,model in zip(axes,[BOOST,LOGIT]):
            prob=expit(frame[model]);bins=pd.qcut(prob,10,duplicates="drop")
            part=pd.DataFrame({"p":prob,"y":frame.y}).groupby(bins,observed=True).agg(mean_prob=("p","mean"),events=("y","sum"),n=("y","size"))
            part["rate"]=part.events/part.n;part["lo"],part["hi"]=wilson(part.events,part.n)
            reliability.append(part.assign(model=model).reset_index(drop=True))
            ax.plot([0,1],[0,1],"--",color="grey");ax.plot(part.mean_prob,part.rate,"o-",color=COLORS[model])
            ax.vlines(part.mean_prob,part.lo,part.hi,color=COLORS[model])
            brier=brier_score_loss(y,prob);loss=log_loss(y,prob)
            errors.append(dict(model=model,brier=brier,log_loss=loss,ECE10=(part.n*(part.rate-part.mean_prob).abs()).sum()/n))
            ax.set(title=f"{NAMES[model]} · Brier {brier:.3f}",xlabel="Средний sigmoid(raw margin)",ylabel="Наблюдаемая доля дефолтов",xlim=(0,1),ylim=(0,1))
        pd.DataFrame(errors).to_csv(DEST/f"{cohort}_probability_errors.csv",index=False)
        save(fig,"reliability","Соответствие выходов supervised-моделей наблюдаемым частотам",pd.concat(reliability),
             "Диагностика по 10 группам собственной модельной вероятности на новых ID. Дополнительная калибровка на тесте отсутствует.")
        for key,source,title in (("feature_contrasts","paired_ml.csv","Парные интервалы для бустинга и абляций признаков"),
               ("ensemble_contrasts","paired_bootstrap.csv","Что изменили форматы, кворум и голосование ансамбля")):
            v=pd.read_csv(folder/source).dropna(subset=["delta_auc"]).copy()
            # Separate scopes and duplicate comparisons are labeled explicitly.
            if key=="ensemble_contrasts":
                v=v[v.scope.isin(["whole","format_common_valid","json_common_valid"])]
            else:
                v=v[~v.scope.str.contains("segment|limit")]
            fig,ax=plt.subplots(figsize=(12,max(5,.40*len(v)+2)))
            for j,(_,r) in enumerate(v.iterrows()):
                ax.plot([r.ci_low,r.ci_high],[j,j],color="#4d797e",lw=2);ax.scatter(r.delta_auc,j,color="#274f56",s=26)
            ax.set_yticks(range(len(v)),[f"{r.candidate} − {r.control}  · {r.scope}, n={r.n}" for r in v.itertuples()],fontsize=8)
            ax.set_xlabel("Разница ROC-AUC · 95% парный групповой интервал");ax.axvline(0,color="grey",ls="--");ax.invert_yaxis()
            save(fig,key,title,v,"Одна строка — пара на общих ID. Названия таблицы указывают режим, N и число событий. Вторичные проверки разведочные.")
    pd.DataFrame(items).to_csv(DEST/"catalog.csv",index=False)


if __name__=="__main__":
    build()
