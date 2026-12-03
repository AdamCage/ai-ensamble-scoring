"""Plot the paired comparisons reported for both time cohorts of the SBA study."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from research.cold_start.oot import OUT


def main():
    audit = pd.read_csv(OUT/"audit/paired_models.csv").set_index(["view","control"])
    next_period = pd.read_csv(OUT.parent/"replication/paired.csv").set_index("contrast")
    panels = [
        ("Выдачи 2017–2019", "3 000 займов · 66 списаний · 1 контекст",
         [(f"{view} · {control}",*audit.loc[(key,model),["delta","lo","hi"]])
          for key,view in [("full","Все 7 полей"),("initial_four","4 поля одобрения")]
          for model,control in [("lr","LR"),("lgbm","LightGBM")]]),
        ("Выдачи 2020–2022", "7 000 займов · 93 списания · 5 контекстов",
         [(f"{view} · {control}",*next_period.loc[f"source_{key}_tabicl_minus_{model}",["delta_auc","lo","hi"]])
          for key,view in [("full","Все 7 полей"),("restricted","4 поля одобрения")]
          for model,control in [("lr","LR"),("lightgbm","LightGBM")]])]
    fig,axes = plt.subplots(1,2,figsize=(13,4.5),layout="constrained",sharex=True)
    for ax,(title,subtitle,rows) in zip(axes,panels):
        ax.set_title(title+"\n"+subtitle,loc="left",fontsize=11,pad=12)
        ax.axvline(0,color="#525252",lw=1)
        ax.grid(axis="x",alpha=.2)
        for i,(_,point,lo,hi) in enumerate(rows):
            ax.errorbar(point,i,xerr=[[point-lo],[hi-point]],fmt="o",capsize=4,
                        color="#14655b" if i>=2 else "#91613b")
        ax.set_yticks(range(len(rows)),[r[0] for r in rows])
        ax.invert_yaxis()
        ax.spines[["top","right","left"]].set_visible(False)
        ax.set_xlim(-.055,.31)
        ax.set_xlabel("Разность ROC-AUC, TabICLv2 минус указанный метод")
    fig.suptitle("Перенос из производства в розничную торговлю",fontsize=16)
    fig.savefig(OUT.parent/"replication/transfer.png",dpi=155)
    plt.close(fig)


if __name__ == "__main__":
    main()
