"""Compare the full repeated mean with all choices of one draw per format."""
import json
from itertools import product

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import average_precision_score, roc_auc_score

from research.evaluate import indexed_csv
from research.taiwan_multi.evaluation import DATA, DIRECT, FORMS, OUT, REPEATS, aligned, tie_capture

METRICS = {
    "auc": "ROC-AUC", "ap": "Average precision", "capture10": "Захват в топ-10%",
    "expected_capture10": "Ожидаемый захват при равенствах",
}


def evaluate_choice(scope, score):
    part = scope.assign(choice=score)
    ties = tie_capture(part, "choice")
    return {
        "auc": roc_auc_score(part.y, score),
        "ap": average_precision_score(part.y, score),
        "capture10": ties["lexical_capture"],
        "expected_capture10": ties["expected_capture"],
    }


def analyze(frame, normalized):
    complete = normalized[DIRECT].notna().all(axis=1)
    if not complete.equals(frame.all16_valid):
        raise ValueError("Valid-response scope differs from the frozen evaluation")
    sub = frame.loc[complete, ["y"]]
    if sub.y.nunique() != 2:
        raise ValueError("Both classes are required within the complete-response scope")
    parts = normalized.loc[sub.index, DIRECT]
    full = evaluate_choice(sub, frame.loc[sub.index, "mean4"])
    choices = []
    for combination in product(REPEATS, repeat=len(FORMS)):
        columns = [f"{form}_r{rep}" for form, rep in zip(FORMS, combination, strict=True)]
        score = parts[columns].mean(axis=1).round(12)
        choices.append({
            **{f"{form}_repeat": rep for form, rep in zip(FORMS, combination, strict=True)},
            "n": len(sub), "events": int(sub.y.sum()), **evaluate_choice(sub, score),
        })
    data = pd.DataFrame(choices)
    first = data.iloc[0]
    mean1 = evaluate_choice(sub, frame.loc[sub.index, "mean1"])
    if any(not np.isclose(first[k], mean1[k], atol=1e-12, rtol=0) for k in METRICS):
        raise ValueError("Choosing repeat 1 for all formats does not reproduce mean1")
    summary = {"scope": "all16_valid", "n": len(sub), "events": int(sub.y.sum()), "n_choices": len(data),
               "choice_rule": "Each tuple selects one fixed repeat number per format for all cards.",
               "interval_interpretation": "Descriptive quantiles across choices on these same cards.",
               "mean1": mean1, "full_mean4": full, "choices": {}}
    for metric, threshold in full.items():
        numbers = data[metric]
        equal = np.isclose(numbers, threshold, atol=1e-12, rtol=0)
        higher = (numbers > threshold) & ~equal
        summary["choices"][metric] = {
            "mean": numbers.mean(), "median": numbers.median(), "min": numbers.min(), "max": numbers.max(),
            "p05": numbers.quantile(.05), "p95": numbers.quantile(.95),
            "share_better_than_mean4": higher.mean(), "share_equal_to_mean4": equal.mean(),
        }
        data[f"{metric}_minus_mean4"] = numbers - threshold
    return data, summary


def plot(data, summary, outfile):
    sns.set_theme(style="whitegrid", font="DejaVu Sans")
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
    for axis, (metric, label) in zip(axes.flat, METRICS.items(), strict=True):
        sns.histplot(data=data, x=metric, bins=20, color="#376b85", ax=axis)
        axis.axvline(summary["full_mean4"][metric], color="#ad4f38", lw=1.8, label="Все 16 ответов")
        axis.axvline(summary["mean1"][metric], color="#50505a", lw=1.4, ls="--", label="Первые ответы")
        axis.set(xlabel=label, ylabel="Число комбинаций")
        axis.legend(loc="best", fontsize=8)
    fig.suptitle(f"Один ответ каждого формата · 256 выборов · {summary['n']} карт, "
                 f"{summary['events']} дефолтов", fontsize=15)
    fig.savefig(outfile, dpi=145)
    plt.close(fig)


def main():
    from research.taiwan_multi.custody import verify

    verify()
    files = [DATA / "x.csv", OUT / "predictions.csv", OUT / "controls.csv", DATA / "y.csv"]
    frame, _raw, normalized, _valid = aligned(*(indexed_csv(path) for path in files))
    data, summary = analyze(frame, normalized)
    data_file = "one_draw_choices.csv"
    figure_file = "one_draw_choices.png"
    data.to_csv(OUT / data_file, index=False)
    (OUT / "one_draw_choices_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    plot(data, summary, OUT / figure_file)
    pd.DataFrame([{
        "section": "Чувствительность к выбору повторов", "title": "256 способов выбрать по одному ответу",
        "file": figure_file, "data": data_file,
        "description": "На одних ID с 16 валидными ответами. Квантили описывают выбор повторов в данной когорте.",
    }]).to_csv(OUT / "one_draw_choices_catalog.csv", index=False)


if __name__ == "__main__":
    main()
