"""Publish per-model ordinal classification results from released Taiwan cohorts."""

import argparse
import math
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.ticker import PercentFormatter
from sklearn.metrics import auc, average_precision_score, precision_recall_curve, roc_auc_score, roc_curve

from research.evaluate import EXPERT, N_BOOTSTRAP, SEED, indexed_csv

from .classification_atlas import confusion_metrics, plan, rate
from .prepare import OUT

ATLAS = OUT / "atlas"
MODELS = {
    "gemma3": ("Gemma 3 4B", "gemma3:4b", ("holdout",), ("json", "text")),
    "gemma4": ("Gemma 4 E4B", "gemma4:e4b", ("holdout",), ("json", "text")),
    "gpt41mini": ("GPT-4.1 Mini", "openai/gpt-4.1-mini", ("external",), ("json", "text")),
    "gemini": ("Gemini 3.1 Flash Lite", "google/gemini-3.1-flash-lite", ("external",), ("json", "text")),
    "deepseek": ("DeepSeek V4.1 Flash", "deepseek-flash-latest", ("holdout", "external"), ("json",)),
}
SCOPES = {"fallback_all": "Весь пул с экспертной заменой", "valid_only": "Только баллы модели"}
COHORTS = {"holdout": "Основная выборка", "external": "Внешняя выборка"}
POLICIES = {"p50": "Балл ≥ 50", "top05": "Топ 5%", "top10": "Топ 10%", "top20": "Топ 20%"}
QUOTAS = {"top05": 0.05, "top10": 0.10, "top20": 0.20}
CLASS_TERMS = {
    "accuracy": "Accuracy", "precision": "Precision", "recall": "Recall", "f1": "F1",
    "balanced_accuracy": "Balanced accuracy", "FPR": "FPR", "FNR": "FNR",
    "specificity": "Специфичность", "NPV": "NPV",
}
RANK_TERMS = {"roc_auc": "ROC-AUC", "pr_auc_trapezoid": "PR-AUC · трапеции", "average_precision": "AP"}
SPLIT_COLOR = ["#25736d", "#8d4a9b"]
CLASS_COLOR = ["#337ca3", "#bb5e36"]


def wilson(successes, n):
    if not n:
        return math.nan, math.nan
    z = 1.959963984540054
    p = successes / n
    denominator = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denominator
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denominator
    return max(0.0, center - half), min(1.0, center + half)


def load_released(names):
    from .deepseek_evaluation import DEEPSEEK, SINGLE, score_arms
    from .evaluation import COHORTS as cohort_specs, checked_pairs
    from .seal import verify

    verify(require_release=True)
    needed = set().union(*(MODELS[name][2] for name in names))
    frames = {cohort: checked_pairs(cohort) for cohort in sorted(needed)}
    if "deepseek" in names:
        for cohort in MODELS["deepseek"][2]:
            frame = frames[cohort]
            inbound = indexed_csv(DEEPSEEK / f"{cohort}_scores.csv")
            measured = score_arms(frame, inbound, cohort_specs[cohort][2])
            frozen = indexed_csv(DEEPSEEK / f"{cohort}_supplemental_scores.csv")
            pd.testing.assert_frame_equal(
                measured.sort_index(), frozen.sort_index(), check_dtype=False, atol=1e-12, rtol=0,
            )
            frame["deepseek_atlas_valid"] = measured["deepseek_single_valid"]
            frame["deepseek_atlas_fallback"] = measured[SINGLE]
    return frames


def point_confusion(frame, policy):
    order = np.lexsort((frame.index.to_numpy(), -frame.score.to_numpy()))
    target = frame.y.to_numpy()[order]
    if policy == "p50":
        k = int(frame.score.ge(0.5).sum())
    else:
        k = math.ceil(QUOTAS[policy] * len(frame))
    tp, events = int(target[:k].sum()), int(target.sum())
    return confusion_metrics(tp, k - tp, len(target) - events - (k - tp), events - tp)


def curve_table(frame, meta):
    if frame.y.nunique() != 2:
        return [], {key: math.nan for key in RANK_TERMS}
    y = frame.y.to_numpy()
    score = frame.score.to_numpy()
    precision, recall, pr_cut = precision_recall_curve(y, score)
    fpr, tpr, roc_cut = roc_curve(y, score, drop_intermediate=False)
    rows = [{
        **meta, "curve": "pr", "recall": r, "precision": p, "fpr": math.nan, "tpr": math.nan,
        "threshold_points": threshold * 100, "prevalence": y.mean(),
    } for r, p, threshold in zip(recall, precision, np.r_[pr_cut, math.nan], strict=True)]
    rows.extend({
        **meta, "curve": "roc", "recall": math.nan, "precision": math.nan, "fpr": f,
        "tpr": t, "threshold_points": threshold * 100 if np.isfinite(threshold) else math.nan,
        "prevalence": y.mean(),
    } for f, t, threshold in zip(fpr, tpr, roc_cut, strict=True))
    return rows, {
        "roc_auc": roc_auc_score(y, score), "pr_auc_trapezoid": auc(recall, precision),
        "average_precision": average_precision_score(y, score),
    }


def uncertainty(frame, meta, measured, point_counts, point_ranks):
    fields = [(policy, metric) for policy in POLICIES for metric in CLASS_TERMS]
    fields.extend(("ranking", metric) for metric in RANK_TERMS)
    samples = []
    if measured is not None:
        groups, keys = pd.factorize(frame.group, sort=True)
        if (groups < 0).any():
            raise ValueError("Missing groups in classification bootstrap")
        random = np.random.default_rng(SEED)
        for _ in range(N_BOOTSTRAP):
            per_group = np.bincount(random.integers(len(keys), size=len(keys)), minlength=len(keys))
            draw = measured(per_group[groups])
            if draw is not None:
                metrics, ranks = draw
                samples.append([ranks[metric] if policy == "ranking" else metrics[policy][metric]
                                for policy, metric in fields])
    samples = np.asarray(samples).reshape(-1, len(fields))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        if samples.size:
            low, high = np.nanquantile(samples, (0.025, 0.975), axis=0)
        else:
            low = high = np.full(len(fields), np.nan)
    return [{
        **meta, "policy": policy, "metric": metric,
        "value": point_ranks[metric] if policy == "ranking" else point_counts[policy][metric],
        "ci_low": low[i], "ci_high": high[i], "valid_replicates": int(np.isfinite(samples[:, i]).sum()),
        "confidence_method": "percentile_cluster_bootstrap",
    } for i, (policy, metric) in enumerate(fields)]


def distributions(frame, meta):
    score_points = frame.score.to_numpy() * 100
    y = frame.y.to_numpy()
    bins = np.linspace(0, 100, 21)
    hist = []
    for label in (0, 1):
        counts, _ = np.histogram(score_points[y == label], bins)
        denominator = int(counts.sum())
        hist.extend({
            **meta, "y": label, "left": left, "right": right, "count": int(count),
            "n_class": denominator, "class_share": rate(count, denominator),
        } for count, left, right in zip(counts, bins[:-1], bins[1:], strict=True))
    bad_rate = []
    rate_edges = np.linspace(0, 100, 11)
    total, _ = np.histogram(score_points, rate_edges)
    defaults, _ = np.histogram(score_points[y == 1], rate_edges)
    for left, right, count, events in zip(rate_edges[:-1], rate_edges[1:], total, defaults, strict=True):
        low, high = wilson(int(events), int(count))
        bad_rate.append({
            **meta, "left": left, "right": right, "bin_n": int(count), "bin_events": int(events),
            "bad_rate": rate(events, count), "ci_low": low, "ci_high": high,
        })
    return hist, bad_rate


def analyze(cohort, model, form, base):
    _, base_variant, _, _ = MODELS[model]
    variant = f"{base_variant}/{form}" if model != "deepseek" else f"{base_variant}/json"
    if model == "deepseek":
        valid, filled = base["deepseek_atlas_valid"], base["deepseek_atlas_fallback"]
    else:
        valid, filled = base[f"llm/{variant}/valid"], base[f"llm/{variant}/fallback"]
    if not (
        base.index.is_unique and base.group.notna().all()
        and base.y.isin([0, 1]).all() and valid.dropna().between(0, 1).all()
        and np.allclose(filled, valid.fillna(base[EXPERT]), rtol=0, atol=1e-12)
    ):
        raise ValueError("Invalid aligned outcomes, model score or expert fallback")
    all_n, valid_n = len(base), int(valid.notna().sum())
    coverage = rate(valid_n, all_n)
    lo, hi = wilson(valid_n, all_n)
    common = {
        "cohort": cohort, "model": model, "variant": variant, "form": form,
        "full_n": all_n, "valid_n": valid_n, "coverage": coverage,
    }
    data = {key: [] for key in (
        "model_metrics", "matrices", "rank_curves", "score_distribution", "score_histogram",
        "score_bad_rate", "intervals", "coverage",
    )}
    for scope in SCOPES:
        score = filled if scope == "fallback_all" else valid
        frame = base[["y", "group"]].assign(score=score).dropna(subset=["score"])
        meta = {**common, "scope": scope, "n": len(frame), "events": int(frame.y.sum()),
                "groups": frame.group.nunique()}
        data["coverage"].append({**meta, "ci_low": lo, "ci_high": hi, "confidence_method": "wilson"})
        data["intervals"].append({
            **meta, "policy": "coverage", "metric": "coverage", "value": coverage,
            "ci_low": lo, "ci_high": hi, "valid_replicates": math.nan, "confidence_method": "wilson",
        })
        individual = plan(frame, "score", decision_point=0.5) if frame.y.nunique() == 2 else None
        curves, ranks = curve_table(frame, meta)
        data["rank_curves"].extend(curves)
        if individual is None:
            terms = {policy: point_confusion(frame, policy) for policy in POLICIES}
        else:
            terms, rank_check = individual(np.ones(len(frame), dtype=int))
            if any(not math.isclose(ranks[key], rank_check[key], abs_tol=1e-12) for key in ranks):
                raise ValueError("Generic ranking statistics differ from sklearn on ordinal scores")
        data["model_metrics"].append({**meta, "policy": "ranking", "terms": "rank", **ranks})
        for policy, counts in terms.items():
            tn, fp, fn, tp = [counts[key] for key in ("TN", "FP", "FN", "TP")]
            meta_policy = {
                **meta, "policy": policy, "threshold_points": 50 if policy == "p50" else math.nan,
                "quota": QUOTAS.get(policy, math.nan), "flagged_n": tp + fp, "terms": "classification",
            }
            data["model_metrics"].append({**meta_policy, **counts})
            for actual, predicted, count, true_n, predicted_n in (
                (0, 0, tn, tn + fp, tn + fn), (0, 1, fp, tn + fp, fp + tp),
                (1, 0, fn, fn + tp, tn + fn), (1, 1, tp, fn + tp, fp + tp),
            ):
                data["matrices"].append({
                    **meta_policy, "actual": actual, "predicted": predicted, "count": count,
                    "share_actual": rate(count, true_n), "share_predicted": rate(count, predicted_n),
                    "share_all": rate(count, len(frame)),
                })
        data["intervals"].extend(uncertainty(frame, meta, individual, terms, ranks))
        for identifier, row in frame.iterrows():
            data["score_distribution"].append({
                **meta, "id": identifier, "y": int(row.y), "score_points": row.score * 100,
                "llm_valid": bool(pd.notna(valid.at[identifier])),
            })
        hist, bad_rate = distributions(frame, meta)
        data["score_histogram"].extend(hist)
        data["score_bad_rate"].extend(bad_rate)
    return data


class Publisher:
    def __init__(self, folder, model, data):
        self.folder = folder
        self.folder.mkdir(parents=True, exist_ok=True)
        self.model = model
        self.data = {name: pd.DataFrame(rows) for name, rows in data.items()}
        for name, table in self.data.items():
            table.to_csv(folder / f"{name}.csv", index=False, encoding="utf-8-sig")
        self.catalog = []
        self.reader = []

    def save(self, stem, title, source, description, foot, fig):
        fig.suptitle(title, x=0.07, y=0.986, ha="left", fontsize=17, fontweight="bold")
        fig.text(0.07, 0.944, foot, va="top", fontsize=9, color="#536474")
        fig.tight_layout(rect=(0.035, 0.045, 0.985, 0.90))
        png = f"{stem}.png"
        fig.savefig(self.folder / png, dpi=165, facecolor="white", bbox_inches="tight")
        plt.close(fig)
        self.catalog.append({"section": self.model, "title": title, "file": png,
                             "data": f"{source}.csv", "description": description})
        return png

    def finish(self):
        pd.DataFrame(self.catalog).to_csv(self.folder / "catalog.csv", index=False, encoding="utf-8-sig")
        pd.DataFrame(self.reader).to_csv(self.folder / "reader_images.csv", index=False, encoding="utf-8-sig")


def no_data(ax, text="Метрика недоступна на этой подвыборке"):
    ax.text(0.5, 0.5, text, ha="center", transform=ax.transAxes, color="#687680", fontsize=10)


def pct(ax, axis="y"):
    (ax.xaxis if axis == "x" else ax.yaxis).set_major_formatter(PercentFormatter(1))


def matrix_charts(publisher, stem, foot, matrices):
    for policy, caption in POLICIES.items():
        figure, axes = plt.subplots(2, 3, figsize=(12.7, 7.8))
        for i, (scope, scope_name) in enumerate(SCOPES.items()):
            data = matrices.loc[matrices.scope.eq(scope) & matrices.policy.eq(policy)]
            for j, (field, title) in enumerate((
                ("count", "Количество"), ("share_actual", "Доли по факту"), ("share_predicted", "Доли по прогнозу"),
            )):
                ax = axes[i, j]
                matrix = data.pivot(index="actual", columns="predicted", values=field)
                if field == "count":
                    sns.heatmap(matrix, ax=ax, annot=True, fmt=".0f", cmap="Blues", cbar=False,
                                linewidths=0.5, annot_kws={"fontsize": 14})
                else:
                    sns.heatmap(matrix, ax=ax, annot=True, fmt=".1%", cmap="GnBu", cbar=False,
                                linewidths=0.5, vmin=0, vmax=1, annot_kws={"fontsize": 14})
                ax.set(title=f"{scope_name}\n{title}", xlabel="Оценённый класс", ylabel="Фактический класс")
        publisher.save(f"{stem}_matrix_{policy}", f"Матрицы ошибок · {caption}", "matrices",
                       "Строки обозначают фактический класс, столбцы — вычисленный. Пропущенная доля означает нулевой знаменатель.",
                       foot, figure)


def class_metric_charts(publisher, stem, foot, metrics):
    figure, axes = plt.subplots(2, 1, figsize=(11.8, 8.0))
    for ax, (scope, title) in zip(axes, SCOPES.items(), strict=True):
        block = metrics.loc[metrics.scope.eq(scope) & metrics.policy.isin(POLICIES)].set_index("policy")
        terms = ["accuracy", "precision", "recall", "f1", "balanced_accuracy", "FPR", "FNR"]
        heat = block.loc[list(POLICIES), terms].rename(index=POLICIES, columns=CLASS_TERMS)
        sns.heatmap(heat, ax=ax, annot=True, fmt=".3f", vmin=0, vmax=1, cmap="YlGnBu", cbar=False, linewidths=0.4)
        ax.set(title=title, xlabel="", ylabel="")
        ax.tick_params(axis="x", labelrotation=15)
    publisher.save(f"{stem}_classification_metrics", "Пороговые метрики по четырём правилам отбора", "model_metrics",
                   "Порог составляет 50 порядковых баллов. Топ-квоты используют сортировку по убыванию риска и псевдо-ID.",
                   foot, figure)

    figure, axes = plt.subplots(2, 2, figsize=(12.3, 7.6))
    indexes = np.arange(len(POLICIES))
    for i, (scope, title) in enumerate(SCOPES.items()):
        block = metrics.loc[metrics.scope.eq(scope) & metrics.policy.isin(POLICIES)].set_index("policy")
        for j, (fields, ylabel) in enumerate((
            (("FP", "FN"), "Число ошибок"), (("FPR", "FNR"), "Доля ошибок внутри класса"),
        )):
            ax = axes[i, j]
            for k, field in enumerate(fields):
                ax.bar(indexes + (k - 0.5) * 0.4, block.loc[list(POLICIES), field], width=0.37,
                       color=CLASS_COLOR[k], label=field)
            if j:
                ax.set_ylim(0, 1.04)
                pct(ax)
            ax.set_xticks(indexes, labels=POLICIES.values())
            ax.set(title=title, ylabel=ylabel)
            ax.legend()
    publisher.save(f"{stem}_classification_errors", "Ложные тревоги и пропущенные дефолты", "model_metrics",
                   "FPR измеряется среди недефолтов, FNR среди дефолтов. Пороги и квоты показаны рядом.",
                   foot, figure)


def curves_charts(publisher, stem, foot, metrics, curves):
    paths = {}
    for curve, xfield, yfield, title, xlab, ylab in (
        ("pr", "recall", "precision", "Precision–recall и рабочие точки", "Recall · полнота", "Precision · точность"),
        ("roc", "fpr", "tpr", "ROC-кривые и рабочие точки", "Доля ложных тревог", "Доля найденных дефолтов"),
    ):
        figure, axes = plt.subplots(1, 2, figsize=(12.3, 6), sharex=True, sharey=True)
        for i, (ax, (scope, label)) in enumerate(zip(axes, SCOPES.items(), strict=True)):
            data = curves.loc[curves.scope.eq(scope) & curves.curve.eq(curve)] if len(curves) else curves
            subset = metrics.loc[metrics.scope.eq(scope)]
            rank = subset.loc[subset.policy.eq("ranking")].iloc[0]
            if len(data):
                ax.plot(data[xfield], data[yfield], linewidth=2, color=SPLIT_COLOR[i])
                if curve == "pr":
                    ax.axhline(data.prevalence.iloc[0], color="#818a91", linestyle="--", label="Доля дефолтов")
                    badge = f"AP {rank.average_precision:.3f} · PR-AUC {rank.pr_auc_trapezoid:.3f}"
                else:
                    ax.axline((0, 0), (1, 1), color="#818a91", linestyle="--", label="Случайный порядок")
                    badge = f"ROC-AUC {rank.roc_auc:.3f}"
                ax.text(0.98, 0.98, badge, transform=ax.transAxes, va="top", ha="right", fontsize=9)
                for position, (policy, caption) in enumerate(POLICIES.items()):
                    vals = subset.loc[subset.policy.eq(policy)].iloc[0]
                    horizontal = vals.recall if curve == "pr" else vals.FPR
                    vertical = vals.precision if curve == "pr" else vals.recall
                    if np.isfinite(horizontal) and np.isfinite(vertical):
                        ax.scatter(horizontal, vertical, label=caption, s=35, zorder=4, color=sns.color_palette()[position])
                ax.legend(fontsize=8, loc="best")
            else:
                no_data(ax, "Для кривой нужны оба фактических класса")
            ax.set(title=f"{label}\nn={rank.n} · дефолтов {rank.events}",
                   xlabel=xlab, ylabel=ylab, xlim=(0, 1.02), ylim=(0, 1.03))
        paths[curve] = publisher.save(f"{stem}_{curve}", title, "rank_curves",
                                      "Кривые рассчитаны на порядковом балле. Рабочие точки добавлены из матриц ошибок.",
                                      foot, figure)
    return paths


def declared_score_charts(publisher, stem, foot, hist, bad_rate):
    figure, axes = plt.subplots(1, 2, figsize=(12.3, 6), sharex=True, sharey=True)
    for ax, (scope, label) in zip(axes, SCOPES.items(), strict=True):
        rows = hist.loc[hist.scope.eq(scope)]
        for actual, color in zip((0, 1), CLASS_COLOR, strict=True):
            part = rows.loc[rows.y.eq(actual)]
            n = int(part.n_class.iloc[0])
            if n:
                ax.stairs(part.class_share, np.r_[part.left, part.right.iloc[-1]], linewidth=2,
                          color=color, label=f"Факт {actual} · n={n}")
        ax.axvline(50, color="#818a91", linestyle="--", linewidth=1.2)
        if rows.n_class.gt(0).any():
            ax.legend(fontsize=8)
        else:
            no_data(ax)
        pct(ax)
        ax.set(title=label, xlabel="Порядковая оценка риска, баллы", ylabel="Доля внутри фактического класса",
               xlim=(0, 100))
    hist_path = publisher.save(f"{stem}_distribution", "Распределение порядковых баллов по факту", "score_histogram",
                               "Общие интервалы по 5 баллов. Шкала показывает порядок риска, без вероятностной калибровки.",
                               foot, figure)

    figure, axes = plt.subplots(1, 2, figsize=(12.3, 6), sharex=True, sharey=True)
    for i, (ax, (scope, label)) in enumerate(zip(axes, SCOPES.items(), strict=True)):
        rows = bad_rate.loc[bad_rate.scope.eq(scope) & bad_rate.bin_n.gt(0)].copy()
        if len(rows):
            center = (rows.left + rows.right) / 2
            error = np.maximum(0, np.vstack([rows.bad_rate - rows.ci_low, rows.ci_high - rows.bad_rate]))
            ax.errorbar(center, rows.bad_rate, yerr=error, fmt="o", capsize=3, color=SPLIT_COLOR[i])
            for x, y, n in zip(center, rows.bad_rate, rows.bin_n, strict=True):
                ax.annotate(f"{n}", (x, y), xytext=(3, -9), textcoords="offset points", fontsize=8)
        else:
            no_data(ax)
        pct(ax)
        ax.set(title=label, xlabel="Центр интервала порядковой шкалы", ylabel="Наблюдаемая доля дефолтов",
               xlim=(0, 100), ylim=(-0.03, 1.05))
    publisher.save(f"{stem}_bad_rate", "Фактическая частота дефолтов по диапазонам балла", "score_bad_rate",
                   "Подписи у точек показывают размер интервала. Отрезки показывают 95%-е интервалы Уилсона.",
                   foot, figure)
    return hist_path


def interval_charts(publisher, stem, foot, intervals):
    for suffix, title, pairs in (
        ("threshold", "Неопределённость метрик при пороге 50 баллов",
         [("p50", metric, CLASS_TERMS[metric]) for metric in ("accuracy", "precision", "recall", "f1",
                                                            "balanced_accuracy", "FPR", "FNR")]),
        ("ranking", "Неопределённость ранговых метрик и охвата",
         [("ranking", metric, label) for metric, label in RANK_TERMS.items()] + [("coverage", "coverage", "Охват")]),
    ):
        figure, ax = plt.subplots(figsize=(11.0, 6.0))
        for idx, (policy, metric, _) in enumerate(pairs):
            for k, scope in enumerate(SCOPES):
                row = intervals.loc[intervals.scope.eq(scope) & intervals.policy.eq(policy)
                                    & intervals.metric.eq(metric)].iloc[0]
                y = idx + (k - 0.5) * 0.28
                if np.isfinite(row.ci_low) and np.isfinite(row.ci_high):
                    ax.hlines(y, row.ci_low, row.ci_high, color=SPLIT_COLOR[k], linewidth=2)
                ax.scatter(row.value, y, color=SPLIT_COLOR[k], label=SCOPES[scope] if idx == 0 else None)
        ax.set_yticks(range(len(pairs)), labels=[label for _, _, label in pairs])
        ax.invert_yaxis()
        ax.set(xlim=(0, 1.03), xlabel="Точечная оценка и 95%-й интервал")
        ax.legend(fontsize=8, loc="best")
        publisher.save(f"{stem}_ci_{suffix}", title, "intervals",
                       "Групповой бутстрэп для метрик, интервалы Уилсона для охвата. В таблице также есть интервалы для квот.",
                       foot, figure)


def comparative_charts(publisher, model_name):
    coverage = publisher.data["coverage"]
    coverage = coverage.loc[coverage.scope.eq("fallback_all")].copy()
    coverage["label"] = coverage.cohort.map(COHORTS) + " · " + coverage.form.map({"json": "JSON", "text": "Текст"})
    figure, ax = plt.subplots(figsize=(11.0, 5.3))
    scale = np.arange(len(coverage))
    error = np.maximum(0, np.vstack([coverage.coverage - coverage.ci_low, coverage.ci_high - coverage.coverage]))
    ax.errorbar(coverage.coverage, scale, xerr=error, fmt="o", capsize=4, color=SPLIT_COLOR[0])
    for y, row in enumerate(coverage.itertuples()):
        ax.annotate(f"{row.valid_n}/{row.full_n}", (row.coverage, y),
                    xytext=(-7, 7), ha="right", textcoords="offset points", fontsize=9)
    ax.set_yticks(scale, labels=coverage.label)
    pct(ax, "x")
    ax.set(xlim=(0, 1.07), xlabel="Доля заявок с числовым ответом", ylabel="")
    publisher.save("coverage_all", "Охват по доступным выборкам и форматам", "coverage",
                   "Отрезки показывают 95%-е интервалы Уилсона. Экспертные замены не входят в охват.",
                   model_name, figure)

    metrics = publisher.data["model_metrics"]
    summaries = metrics.loc[metrics.policy.eq("ranking")].copy()
    summaries["label"] = summaries.cohort.map(COHORTS) + " · " + summaries.form.map({"json": "JSON", "text": "Текст"})
    figure, axes = plt.subplots(1, 2, figsize=(12.2, 6), squeeze=False)
    for ax, (scope, title) in zip(axes[0], SCOPES.items(), strict=True):
        subset = summaries.loc[summaries.scope.eq(scope)]
        panel = subset.set_index("label")[list(RANK_TERMS)].rename(columns=RANK_TERMS)
        if panel.notna().any().any():
            sns.heatmap(panel, annot=True, fmt=".3f", vmin=0, vmax=1, cmap="YlGnBu", cbar=False, ax=ax)
        else:
            no_data(ax)
        ax.tick_params(axis="x", labelrotation=15)
        ax.set(title=title, xlabel="", ylabel="")
    publisher.save("ranking_all", "Ранговые метрики по выборкам и форматам", "model_metrics",
                   "Вклад формата и состав сравниваемой выборки показаны отдельно. CSV хранит число заявок и дефолтов.",
                   model_name, figure)

    if coverage.cohort.nunique() < 2:
        return
    data = publisher.data["score_histogram"]
    figure, axes = plt.subplots(1, 2, figsize=(12.3, 5.8), sharex=True, sharey=True)
    for actual, ax in enumerate(axes):
        shown = data.loc[data.scope.eq("valid_only") & data.y.eq(actual)]
        for i, (cohort, bins) in enumerate(shown.groupby("cohort", sort=True)):
            if bins.n_class.iloc[0]:
                ax.stairs(bins.class_share, np.r_[bins.left, bins.right.iloc[-1]],
                          label=COHORTS[cohort], linewidth=2, color=SPLIT_COLOR[i])
        ax.set(title=f"Фактический класс {actual}", xlabel="Порядковая оценка риска, баллы",
               ylabel="Доля внутри фактического класса", xlim=(0, 100))
        pct(ax)
        ax.legend(fontsize=8)
    publisher.save("distribution_by_cohort", "Распределение баллов в основной и внешней выборках", "score_histogram",
                   "Использованы только числовые ответы DeepSeek. Оси и интервалы одинаковы для двух выборок.",
                   model_name, figure)


def publish(model, frames, root=ATLAS):
    model_name, _, cohorts, forms = MODELS[model]
    blocks = [(cohort, form, analyze(cohort, model, form, frames[cohort])) for cohort in cohorts for form in forms]
    data = {key: [row for _, _, block in blocks for row in block[key]] for key in blocks[0][2]}
    publisher = Publisher(root / f"model_{model}", model_name, data)
    for cohort, form, _ in blocks:
        def part(name):
            table = publisher.data[name]
            return table.loc[table.cohort.eq(cohort) & table.form.eq(form)] if len(table) else table

        metrics = part("model_metrics")
        full = metrics.loc[metrics.scope.eq("fallback_all")].iloc[0]
        valid = metrics.loc[metrics.scope.eq("valid_only")].iloc[0]
        format_name = {"json": "JSON", "text": "Текст"}[form]
        stem = f"{cohort}_{form}"
        foot = (f"{model_name} · {COHORTS[cohort]} · {format_name}"
                f" · весь пул n={full.n}, дефолтов {full.events}"
                f" · валидные n={valid.n}, дефолтов {valid.events} · охват {full.coverage:.1%}")
        matrix_charts(publisher, stem, foot, part("matrices"))
        class_metric_charts(publisher, stem, foot, metrics)
        curves = curves_charts(publisher, stem, foot, metrics, part("rank_curves"))
        distribution = declared_score_charts(publisher, stem, foot, part("score_histogram"), part("score_bad_rate"))
        interval_charts(publisher, stem, foot, part("intervals"))
        for scope in SCOPES:
            publisher.reader.append({"cohort": cohort, "form": form, "scope": scope,
                                     "pr": curves["pr"], "distribution": distribution})
    comparative_charts(publisher, model_name)
    publisher.finish()
    return len(publisher.catalog)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--released", action="store_true", help="Verify and use signed holdout and external outcomes")
    parser.add_argument("--model", choices=MODELS, action="append")
    args = parser.parse_args()
    if not args.released:
        parser.error("Use --released only after the outcome release")
    models = list(dict.fromkeys(args.model)) if args.model else list(MODELS)
    frames = load_released(models)
    sns.set_theme(style="whitegrid", context="notebook", font="DejaVu Sans")
    for model in models:
        print(f"{model}: {publish(model, frames)} charts", flush=True)


if __name__ == "__main__":
    main()
