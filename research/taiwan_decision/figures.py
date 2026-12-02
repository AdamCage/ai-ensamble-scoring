"""Render the two registered standalone figures from released aggregate tables."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.ticker import PercentFormatter

SOURCE = Path("results/taiwan/decision")
DESTINATION = Path("public/decision-atlas/study")
NAMES = {
    "deepseek": "DeepSeek",
    "drex": "Drex",
    "liquid": "Liquid",
    "bison": "Bison",
    "ensemble": "Ансамбль Decision Models",
    "expert": "Экспертное правило",
    "boosting": "LightGBM · 80 признаков",
    "logistic": "Логистическая регрессия · 80 признаков",
    "boosting_full": "LightGBM · 84 признака",
    "logistic_full": "Логистическая регрессия · 84 признака",
}
COLORS = {"raw": "#1d5c89", "monotone": "#9f461a"}


def number(value):
    return f"{value:,}".replace(",", " ")


def reliability(source, destination):
    bins = pd.read_csv(source / "bins_calibration.csv")
    available = bins.model.eq("tdecision") & bins.scope.eq("own") & bins.slice.eq("own_valid")
    methods = bins.method.eq("raw") | (bins.method.eq("monotone") & bins.n_requested.eq(1000))
    data = bins.loc[available & methods].sort_values(["method", "bin"]).copy()
    if set(data.method) != set(COLORS) or data.duplicated(["method", "bin"]).any():
        raise ValueError("Missing or duplicated released reliability rows")
    totals = data.groupby("method")[["n", "events"]].sum()
    if totals.n.nunique() != 1 or totals.events.nunique() != 1 or totals.n.iloc[0] <= 0:
        raise ValueError("Reliability methods must use the same positive support")
    names = {"raw": "Исходная вероятность", "monotone": "Монотонная калибровка"}
    data["method_label_ru"] = data.method.map(names)
    data["bin_left"] = data.bin / 10
    data["bin_right"] = (data.bin + 1) / 10
    data.to_csv(destination / "reliability.csv", index=False, encoding="utf-8-sig")

    fig, (ax, support) = plt.subplots(2, 1, figsize=(8.2, 7.2), sharex=True,
                                     gridspec_kw={"height_ratios": (3.1, 1)}, layout="constrained")
    fig.suptitle("Калибровка вероятности дефолта T‑Decision", x=0.02, ha="left", weight="bold")
    baseline, = ax.plot([0, 1], [0, 1], "--", color="#64748b", lw=1)
    handles = [baseline]
    labels = ["Совпадение прогноза с частотой"]
    for method, shift in (("raw", -0.018), ("monotone", 0.018)):
        rows = data.loc[data.method.eq(method)].sort_values("bin")
        kept = rows.loc[rows.n.gt(0)]
        low = (kept.event_rate - kept.lower).clip(lower=0)
        high = (kept.upper - kept.event_rate).clip(lower=0)
        handle = ax.errorbar(kept.mean_pd, kept.event_rate, yerr=[low, high], color=COLORS[method],
                             marker="o" if method == "raw" else "s", ms=6 if method == "raw" else 4,
                             linestyle="--" if method == "raw" else "-", lw=1.3, capsize=3)
        handles.append(handle)
        labels.append(names[method])
        support.bar((rows.bin + 0.5) / 10 + shift, rows.n, width=0.032,
                    color=COLORS[method], alpha=0.88)
    ax.set_title(f"Тест — {number(totals.n.iloc[0])} карт, дефолтов — {number(totals.events.iloc[0])}. "
                 "Калибровочная история — до 1 000 карт.", loc="left", fontsize=10)
    ax.set(xlim=(0, 1), ylim=(0, 1), ylabel="Наблюдаемая доля дефолтов")
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
    ax.legend(handles, labels, loc="upper left", frameon=True, fontsize=9)
    support.set_title("Карты по диапазонам прогнозов · на верхнем графике 95% интервалы Уилсона",
                      loc="left", fontsize=10)
    support.set(xlim=(0, 1), xticks=np.linspace(0, 1, 11), ylabel="Карт",
                xlabel="Прогнозируемая вероятность дефолта")
    support.xaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    sns.despine(fig=fig)
    fig.savefig(destination / "reliability.png", dpi=220, facecolor="white")
    plt.close(fig)


def paired_auc(source, destination):
    pairs = pd.read_csv(source / "paired_ranking.csv")
    available = pairs.slice.eq("all") & pairs.metric.eq("roc_auc") & pairs.model.eq("tdecision")
    data = pairs.loc[available, ["reference", "n", "estimate", "lower", "upper", "registered"]].copy()
    data = data.dropna(subset=["estimate", "lower", "upper"])
    if data.reference.duplicated().any() or "deepseek" not in set(data.reference):
        raise ValueError("Missing or duplicated released AUC contrasts")
    data = data.rename(columns={"reference": "comparator"})
    data[["estimate", "lower", "upper"]] = -data[["estimate", "upper", "lower"]].to_numpy()
    data["direction"] = "comparator_minus_tdecision"
    data["model_label_ru"] = data.comparator.map(NAMES).fillna(data.comparator)
    data = data.sort_values("estimate", kind="stable").reset_index(drop=True)
    data.to_csv(destination / "paired_auc.csv", index=False, encoding="utf-8-sig")

    fig, ax = plt.subplots(figsize=(9.8, 6), layout="constrained")
    fig.suptitle("Разница ROC-AUC относительно T‑Decision", x=0.02, ha="left", weight="bold")
    ax.set_title(f"Все {number(data.n.iloc[0])} тестовых карт · экспертный балл при отказе · "
                 "парные 95% интервалы", loc="left", fontsize=10)
    colors = np.where(data.comparator.eq("deepseek"), "#a6401c", "#255876")
    ordinals = np.arange(len(data))
    ax.axvline(0, color="#64748b", linestyle="--", linewidth=1)
    ax.hlines(ordinals, data.lower, data.upper, color=colors, linewidth=1.75)
    ax.scatter(data.estimate, ordinals, color=colors, s=38, zorder=3)
    labels = data.model_label_ru.where(data.comparator.ne("deepseek"), "DeepSeek · основной контраст")
    ax.set(yticks=ordinals, yticklabels=labels, ylim=(-0.55, len(data) - 0.45),
           xlabel="ROC-AUC сравниваемой модели минус ROC-AUC T‑Decision")
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="y", visible=False)
    sns.despine(fig=fig, left=True)
    fig.savefig(destination / "paired_auc.png", dpi=220, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--destination", type=Path, default=DESTINATION)
    args = parser.parse_args()
    sns.set_theme(style="whitegrid", context="paper", font="DejaVu Sans",
                  rc={"grid.color": "#e2e8f0", "axes.labelcolor": "#1e293b",
                      "text.color": "#1e293b", "xtick.color": "#1e293b", "ytick.color": "#1e293b"})
    args.destination.mkdir(parents=True, exist_ok=True)
    reliability(args.source, args.destination)
    paired_auc(args.source, args.destination)


if __name__ == "__main__":
    main()
