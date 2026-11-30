"""Compare input distributions across the three registered cohorts without outcomes."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import ks_2samp

from .features import FEATURE_GROUPS, RAW_COLUMNS, STATUS_COLUMNS
from .prepare import DATA, OUT

DEST=OUT/"atlas/cohorts"
ORDER=["dev","holdout","external"]
LABEL={"dev":"Разработка · 24 045","holdout":"Основная · 1 000","external":"RouterAI · 500"}
COLORS={"dev":"#526485","holdout":"#12706f","external":"#ba6037"}
MONTH=["Сен","Авг","Июл","Июн","Май","Апр"]
GNAME={"delinquency":"Просрочки","utilization":"Лимит","repayment":"Погашение","trailing_reference":"Личная база","raw":"Исходные поля"}


def build():
    DEST.mkdir(parents=True,exist_ok=True)
    df=pd.read_parquet(DATA/"feature_matrix.parquet")
    ratios=pd.read_parquet(DATA/"median_ratios.parquet")
    df=df.merge(ratios.drop(columns=["group","split","fold"]),on="id",validate="one_to_one")
    sns.set_theme(style="whitegrid",font_scale=.98,rc={"font.family":"DejaVu Sans"})
    items=[]

    def save(fig,name,title,values,description):
        table=name+".csv"
        values.to_csv(DEST/table,index=False)
        fig.suptitle(title,fontsize=15,fontweight="semibold",x=.06,ha="left",y=.985)
        fig.text(.06,.018,"UCI 350 · входы до открытия исходов · сентябрь 2005",fontsize=9,color="#56646a")
        fig.tight_layout(rect=(0,.06,1,.94))
        fig.savefig(DEST/(name+".png"),dpi=155,bbox_inches="tight")
        plt.close(fig)
        items.append({"section":"Выборки и сдвиг входов","title":title,"file":name+".png","data":table,"description":description})

    group=df.groupby(["split","group"]).size().rename("size").reset_index()
    sizes=group.groupby(["split","size"],as_index=False).agg(groups=("group","size"))
    sizes["clients"]=sizes["size"]*sizes.groups
    fig,axes=plt.subplots(1,2,figsize=(11,4.7))
    for k in ORDER:
        s=sizes[sizes.split==k]
        for ax,col in zip(axes,["groups","clients"]):
            ax.scatter(s["size"],s[col],label=LABEL[k],color=COLORS[k],s=40,alpha=.85)
            ax.set(yscale="log",xlabel="Число записей одной группы в выборке")
    axes[0].set_ylabel("Число групп, логарифмическая шкала")
    axes[1].set_ylabel("Число клиентов, логарифмическая шкала")
    axes[1].legend(fontsize=8)
    save(fig,"group_sizes","Сколько записей приходится на совпадающий финансовый профиль",sizes,
         "Число групп и число клиентов по размеру группы внутри каждой выборки. Совпадение профиля не устанавливает личность.")

    segments=df.assign(limit_bucket=pd.cut(df.LIMIT_BAL,[0,50000,100000,150000,300000,np.inf],right=False,
                        labels=["<50","50–<100","100–<150","150–<300","≥300"]))
    size=segments.groupby(["split","limit_bucket"],observed=True).size().rename("n").reset_index()
    size["share"]=size.n/size.groupby("split").n.transform("sum")
    fig,ax=plt.subplots(figsize=(9,4.6))
    for i,k in enumerate(ORDER):
        s=size[size.split==k]; ax.bar(np.arange(len(s))+(i-1)*.24,s.share*100,.23,color=COLORS[k],label=LABEL[k])
    ax.set_xticks(np.arange(len(s)),s.limit_bucket.astype(str));ax.set(xlabel="Лимит, тыс. NTD",ylabel="Доля клиентов, %");ax.legend(fontsize=8)
    save(fig,"limit_mix","Распределение карт по величине кредитного лимита",size,"Границы открыты справа. Доли посчитаны внутри каждой выборки.")

    history=[]
    for k,p in df.groupby("split"):
        for i,col in enumerate(STATUS_COLUMNS):
            for predicate,mask in {"Код −2":p[col]==-2,"Код −1":p[col]==-1,"Код 0":p[col]==0,
                    "Код >0":p[col]>0,"Код ≥2":p[col]>=2}.items():
                history.append({"split":k,"month":MONTH[i],"month_index":5-i,"code":predicate,
                                "n":len(p),"count":int(mask.sum()),"share":mask.mean()})
    history=pd.DataFrame(history)
    fig,axes=plt.subplots(2,3,figsize=(12,6.8),sharex=True)
    for ax,(predicate,p) in zip(axes.ravel(),history.groupby("code",sort=False)):
        for k in ORDER:
            s=p[p.split==k].sort_values("month_index");ax.plot(s.month,s.share*100,"o-",label=LABEL[k],color=COLORS[k],ms=3)
        ax.set_title(predicate);ax.set_ylabel("Доля карт, %")
    axes.ravel()[-1].axis("off");handles,labels=axes[0,0].get_legend_handles_labels()
    axes.ravel()[-1].legend(handles,labels,loc="center left",frameon=False)
    save(fig,"status_path","Насколько сходны помесячные истории статусов",history,"Шесть наблюдений одной когорты. У −2 и 0 нет документированной интерпретации.")

    records=[]
    membership={f:GNAME[g] for g,fs in FEATURE_GROUPS.items() for f in fs}
    for col in df.drop(columns=["split","id","group","fold"]).columns:
        ref=df.loc[df.split.eq("dev"),col].dropna()
        for k in ["holdout","external"]:
            cur=df.loc[df.split.eq(k),col].dropna()
            std=np.sqrt((ref.var()+cur.var())/2)
            q=ref.quantile(np.arange(.1,1,.1)).unique()
            bins=[-np.inf,*q,np.inf]
            bins=np.unique(bins)
            ref_counts=np.histogram(ref,bins)[0].astype(float)
            cur_counts=np.histogram(cur,bins)[0].astype(float)
            ref_counts=np.r_[ref_counts,int((df.split=="dev").sum()-len(ref))]+.5
            cur_counts=np.r_[cur_counts,int((df.split==k).sum()-len(cur))]+.5
            a,b=ref_counts/ref_counts.sum(),cur_counts/cur_counts.sum()
            group=membership.get(col,"Исходные поля" if col in RAW_COLUMNS else "Деление на медиану")
            records.append(dict(feature=col,family=group,split=k,dev_n=len(ref),n=len(cur),
                    ks=ks_2samp(ref,cur,method="asymp").statistic,smd=(cur.mean()-ref.mean())/std if std else 0,
                    psi=float(np.sum((a-b)*np.log(a/b))),missing_pct=(1-len(cur)/(df.split==k).sum())*100,
                    dev_missing_pct=(1-len(ref)/(df.split=="dev").sum())*100))
    shift=pd.DataFrame(records)
    for val,title,axis in [("ks","Наибольший сдвиг формы распределения","KS D на наблюдаемых значениях"),
        ("smd","Различия средних с поправкой на масштаб","Модуль стандартизованной разницы средних"),
        ("psi","Различия частот в интервалах разработки","Population Stability Index")]:
        r=shift.copy(); r["display"]=r[val].abs()
        order=r.groupby("feature").display.max().nlargest(16).sort_values().index
        fig,ax=plt.subplots(figsize=(10.7,7.2))
        for j,k in enumerate(["holdout","external"]):
            p=r[r.split==k].set_index("feature").loc[order];ax.scatter(p.display,np.arange(len(order))+(j-.5)*.24,color=COLORS[k],label=LABEL[k],s=38)
        ax.set_yticks(range(len(order)),order);ax.set_xlabel(axis);ax.legend(fontsize=8)
        save(fig,"shift_"+val,title,r,"16 наибольших величин по двум сравнениям с разработкой. Таблица содержит все 86 признаков. Разница может быть выборочной.")

    miss=shift.loc[shift.dev_missing_pct.gt(0)|shift.missing_pct.gt(0)]
    top=miss.groupby("feature").dev_missing_pct.max().nlargest(22).sort_values().index
    fig,ax=plt.subplots(figsize=(10,8))
    for j,k in enumerate(ORDER):
        s=miss[miss.split==("holdout" if k=="dev" else k)].set_index("feature").loc[top]
        ax.scatter(s["dev_missing_pct" if k=="dev" else "missing_pct"],np.arange(len(top))+(j-1)*.2,s=32,color=COLORS[k],label=LABEL[k])
    ax.set_yticks(range(len(top)),top);ax.set_xlabel("Пропущенные значения, %");ax.legend(fontsize=8)
    save(fig,"missing","Где нельзя вычислить финансовые коэффициенты",miss,"Только определённые формулой значения входят в распределения. Ноль знаменателя не подменяется нулевым риском.")

    for col,title,unit in [("LIMIT_BAL","Распределение кредитных лимитов","Лимит, NTD"),
             ("BILL_AMT1","Распределение суммы сентябрьской выписки","Сумма, NTD"),
             ("PAY_AMT1","Распределение суммы сентябрьского платежа","Сумма, NTD"),
             ("coverage_pooled_5m","Распределение покрытия прошлых выписок","Платежи / предыдущие положительные выписки"),
             ("bill_ratio_to_prior3_median_sep","Сентябрьская выписка относительно личной медианы","Текущая выписка / предыдущая медиана"),
             ("payment_ratio_to_prior3_median_sep","Сентябрьский платёж относительно личной медианы","Текущий платёж / предыдущая медиана")]:
        pp=[0,.01,.05,.10,.25,.5,.75,.9,.95,.99,1]
        q=df.groupby("split")[col].quantile(pp).rename("value").rename_axis(["split","quantile"]).reset_index()
        fig,axes=plt.subplots(1,2,figsize=(11,4.7))
        for k in ORDER:
            v=q[q.split==k]
            axes[0].plot(v["quantile"]*100,v.value,"o-",color=COLORS[k],label=LABEL[k],ms=3)
            mid=v[v["quantile"].between(.1,.9)]
            axes[1].plot(mid["quantile"]*100,mid.value,"o-",color=COLORS[k],ms=4)
        for ax in axes: ax.set_xlabel("Процентиль");ax.set_ylabel(unit)
        axes[0].set_yscale("symlog",linthresh=1);axes[0].set_title("Включая крайние значения · symlog",fontsize=10)
        axes[1].set_title("Центральные 80% · линейная шкала",fontsize=10);axes[0].legend(fontsize=8)
        save(fig,"quantiles_"+col,title,q,"В таблице сохранены квантили наблюдаемых значений в исходных единицах. Для отношений требуется положительный знаменатель.")
    pd.DataFrame(items).to_csv(DEST/"catalog.csv",index=False)


if __name__=="__main__":
    build()
