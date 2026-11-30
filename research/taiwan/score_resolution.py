"""Re-bin previously saved valid JSON ranks without another model call."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import auc, average_precision_score, precision_recall_curve, roc_auc_score

from research.evaluate import compare_auc
from .llm_classification_atlas import COHORTS, MODELS, load_released
from .prepare import OUT

DEST = OUT / "atlas/score_resolution"
FORMS = {"original": "Балл 0–100", "binary": "Два уровня", "ordinal5": "Пять уровней", "ordinal10": "Десять уровней"}


def levels(points, k):
    return np.minimum(points * k // 100, k - 1) + 1


def build():
    frames = load_released(MODELS)
    stats, contrasts, bins = [], [], []
    for model, (display, variant, cohorts, _) in MODELS.items():
        for cohort in cohorts:
            data = frames[cohort]
            valid = data["deepseek_atlas_valid"] if model == "deepseek" else data[f"llm/{variant}/json/valid"]
            f = data[["y", "group"]].assign(original=(valid * 100).round()).dropna()
            f["binary"] = (f.original >= 50).astype(int)
            for k in (5, 10):
                f[f"ordinal{k}"] = levels(f.original.astype(int), k)
            meta = {"model": display, "cohort": cohort, "full_n": len(data), "valid_n": len(f),
                    "coverage": len(f) / len(data)}
            for name in FORMS:
                counts = f[name].value_counts().to_numpy()
                precision, recall, _ = precision_recall_curve(f.y, f[name])
                stats.append({**meta, "form": name, "levels_used": len(counts),
                              "pair_ties": (counts * (counts - 1)).sum() / (len(f) * (len(f) - 1)),
                              "roc_auc": roc_auc_score(f.y, f[name]), "ap": average_precision_score(f.y, f[name]),
                              "pr_auc": auc(recall, precision)})
                for level, group in f.groupby(name):
                    bins.append({**meta, "form": name, "level": level, "n": len(group),
                                 "events": int(group.y.sum()), "event_rate": group.y.mean()})
            for row in compare_auc(f, "original", ["binary", "ordinal5", "ordinal10"], "valid_only"):
                contrasts.append({**meta, **row})
    DEST.mkdir(parents=True, exist_ok=True)
    result = pd.DataFrame(stats)
    result.to_csv(DEST/"ranking.csv", index=False)
    pd.DataFrame(contrasts).to_csv(DEST/"paired_differences.csv", index=False)
    pd.DataFrame(bins).to_csv(DEST/"levels.csv", index=False)
    catalog = []
    for metric, title in (("roc_auc", "ROC-AUC"), ("ap", "Average precision"), ("pair_ties", "Доля пар с одинаковой оценкой")):
        panel = result.assign(row=result.model + " · " + result.cohort.map(COHORTS)).pivot(index="row", columns="form", values=metric)
        panel = panel[list(FORMS)].rename(columns=FORMS)
        fig, ax = plt.subplots(figsize=(10.5, 4.7), layout="constrained")
        sns.heatmap(panel, annot=True, fmt=".3f", cmap="crest", ax=ax, linewidths=1)
        ax.set(title=title + " при укрупнении опубликованного балла", xlabel="", ylabel="")
        ax.tick_params(axis="both", rotation=0)
        fig.savefig(DEST/(metric+".png"), dpi=150)
        plt.close(fig)
        catalog.append({"section": "Дискретизация баллов", "title": title + " по шкалам",
                        "file": metric+".png", "data": "ranking.csv",
                        "description": "На одних и тех же валидных JSON-ответах модели, без новых запросов. Границы равных диапазонов заданы до открытия исходов."})
    pd.DataFrame(catalog).to_csv(DEST/"catalog.csv", index=False)


if __name__ == "__main__":
    build()
