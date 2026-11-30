"""Build the Taiwan development atlas from saved OOF scores and training logs."""
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import seaborn as sns
from scipy.stats import norm
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_curve

from research.taiwan.features import RAW_COLUMNS, build_features

ML = Path("results/taiwan/ml")
OUT = Path("results/taiwan/atlas/ml")
DEV = Path("data/taiwan/dev.csv")
TUNED = "boosting_tuned"
FIXED = "boosting_full_fixed"
RAW = "boosting_raw_fixed"
EXPERT = "expert_rule"
CALCULATED = ("ROC-AUC", "Gini", "AP", "KS")
QUOTAS = (0.05, 0.10, 0.20)
DISPLAY = {
    TUNED: "LightGBM, подбор", FIXED: "LightGBM, все признаки", RAW: "LightGBM, исходные",
    EXPERT: "Экспертное правило", "boosting_compact_fixed": "LightGBM, компактный",
    "boosting_median_ratios_fixed": "LightGBM, +6 отношений",
    "boosting_raw_at_tuned": "Исходные, с подобранными параметрами",
    "boosting_without_delinquency": "Без сводок просрочек",
    "boosting_without_utilization": "Без сводок использования лимита",
    "boosting_without_repayment": "Без сводок погашения",
    "boosting_without_trailing_reference": "Без сравнений с прошлой медианой",
    "logit_ohe_yeo_johnson": "Логит, OHE и Yeo–Johnson",
}
PARAMETERS = {
    "colsample_bytree": "Доля признаков", "learning_rate": "Темп обучения", "max_bin": "Интервалы гистограммы",
    "max_depth": "Глубина", "min_child_samples": "Минимум наблюдений в листе", "num_leaves": "Число листьев",
    "reg_alpha": "L1", "reg_lambda": "L2", "subsample": "Доля наблюдений",
}
LOG_PARAMETERS = {"learning_rate", "reg_alpha", "reg_lambda", "min_child_samples"}


class Atlas:
    def __init__(self):
        self.catalog = []
        (OUT / "plots").mkdir(parents=True, exist_ok=True)
        (OUT / "data").mkdir(parents=True, exist_ok=True)

    def data(self, name, table):
        path = f"data/{name}.csv"
        table.to_csv(OUT / path, index=False)
        return path

    def plot(self, section, key, title, source, description, draw, size=(9.2, 5.2)):
        fig, ax = plt.subplots(figsize=size)
        draw(ax)
        ax.set_title(title, loc="left", fontsize=13, fontweight="bold", pad=12)
        fig.tight_layout()
        filename = f"plots/{key}.png"
        fig.savefig(OUT / filename, dpi=145, bbox_inches="tight")
        plt.close(fig)
        self.catalog.append(dict(section=section, title=title, file=filename, data=source,
                                 description=description))

    def html(self, section, key, title, source, description, figure):
        filename = f"plots/{key}.html"
        figure.update_layout(title=title, template="plotly_white")
        figure.write_html(OUT / filename, include_plotlyjs=True)
        self.catalog.append(dict(section=section, title=title, file=filename, data=source,
                                 description=description))

    def finish(self):
        pd.DataFrame(self.catalog).to_csv(OUT / "catalog.csv", index=False)


def feature_search(atlas):
    section = "Подбор LightGBM"
    trials = pd.concat([pd.read_csv(ML / f"optuna_{seed}.csv").assign(study=str(seed))
                        for seed in (20261130, 20261131)], ignore_index=True)
    trials["duration_seconds"] = pd.to_timedelta(trials.duration).dt.total_seconds()
    trials["five_fold_roc_auc"] = trials.value.where(trials.state.eq("COMPLETE"))
    trials["best_roc_auc"] = trials.groupby("study")["five_fold_roc_auc"].cummax().groupby(
        trials.study).ffill()
    saved = atlas.data("optuna_trials", trials)
    complete = trials.loc[trials.state.eq("COMPLETE")].copy()
    folds = pd.read_csv(ML / "optuna_folds.csv")
    folds["study"] = folds.seed.astype(str)
    folds = folds.merge(trials[["study", "number", "state"]], left_on=["study", "trial"],
                        right_on=["study", "number"], validate="many_to_one")
    folds_saved = atlas.data("optuna_outer_folds", folds)

    def trajectory(ax):
        sns.scatterplot(data=complete, x="number", y="value", hue="study", ax=ax, alpha=.7)
        sns.lineplot(data=trials, x="number", y="best_roc_auc", hue="study", ax=ax, legend=False)
        ax.set(xlabel="Номер попытки", ylabel="Средний ROC-AUC по 5 фолдам")

    atlas.plot(section, "optuna_progress", "Два независимых поиска · ROC-AUC по прогону", saved,
               "Точки — завершённые попытки, линия — лучший достигнутый результат. По 35 попыток на исследование.",
               trajectory)
    atlas.html(section, "optuna_explore", "Завершённые попытки Optuna · качество и время",
               saved, "Качество по 5 фолдам, секунды на попытку; карточка содержит все девять параметров.",
               px.scatter(complete, x="duration_seconds", y="value", color="study", hover_name="number",
                          hover_data=[f"params_{name}" for name in PARAMETERS],
                          labels={"duration_seconds": "Секунды на попытку", "value": "Средний ROC-AUC",
                                  "study": "Seed исследования"}))

    def pruning(ax):
        counts = trials.groupby(["study", "state"]).size().unstack(fill_value=0)
        counts.rename(columns={"COMPLETE": "Завершены", "PRUNED": "Отсечены"}).plot.bar(
            stacked=True, rot=0, ax=ax, color=["#337d91", "#d18b53"])
        ax.set(xlabel="Seed исследования", ylabel="Число попыток")

    atlas.plot(section, "optuna_pruning", "Завершённые и отсечённые попытки", saved,
               "Отсечение по промежуточному среднему на двух или четырёх внешних фолдах.", pruning)
    stages = folds.groupby(["study", "trial", "state"], as_index=False).agg(
        evaluated_folds=("fold", "size"), auc_intermediate=("auc", "mean"), fold_seconds=("seconds", "sum"))
    stages_saved = atlas.data("pruning_stages", stages)

    def stage_chart(ax):
        sns.countplot(data=stages, x="evaluated_folds", hue="state", ax=ax)
        ax.set(xlabel="Оценено внешних фолдов", ylabel="Число попыток")

    atlas.plot(section, "pruning_stages", "На каком шаге остановились попытки", stages_saved,
               "Число оценённых фолдов отсчитывается до pruning. Сравнение качества поисков использует пять фолдов.",
               stage_chart)

    def time_tradeoff(ax):
        sns.scatterplot(data=complete, x="duration_seconds", y="value", size="params_num_leaves",
                        hue="study", ax=ax, alpha=.7)
        ax.set(xlabel="Секунды на попытку", ylabel="Средний ROC-AUC")

    atlas.plot(section, "fit_tradeoff", "Стоимость подбора и качество", saved,
               "Каждая точка — завершённая попытка. Размер точки соответствует предложенному числу листьев.",
               time_tradeoff)
    for parameter, label in PARAMETERS.items():
        key = f"params_{parameter}"

        def draw(ax):
            sns.scatterplot(data=complete, x=key, y="value", hue="study", ax=ax, alpha=.8)
            if parameter in LOG_PARAMETERS:
                ax.set_xscale("log")
            ax.set(xlabel=label, ylabel="Средний ROC-AUC")

        atlas.plot(section, f"parameter_{parameter}", f"{label} и ROC-AUC · {len(complete)} попыток", saved,
                   "Завершённые попытки с контролем цвета по исследованию. Параметры менялись совместно.",
                   draw)
    for left, right in (("learning_rate", "num_leaves"), ("reg_alpha", "reg_lambda"),
                        ("max_depth", "min_child_samples")):

        def interaction(ax):
            plot = ax.scatter(complete[f"params_{left}"], complete[f"params_{right}"],
                              c=complete.value, cmap="viridis", s=58, alpha=.85)
            ax.figure.colorbar(plot, ax=ax, label="Средний ROC-AUC")
            if left in LOG_PARAMETERS:
                ax.set_xscale("log")
            if right in LOG_PARAMETERS:
                ax.set_yscale("log")
            ax.set(xlabel=PARAMETERS[left], ylabel=PARAMETERS[right])

        atlas.plot(section, f"interaction_{left}_{right}", f"{PARAMETERS[left]} × {PARAMETERS[right]}", saved,
                   "Совместные наблюдаемые комбинации. Цвет кодирует средний ROC-AUC по 5 фолдам.",
                   interaction)

    def stopping(ax):
        sns.boxplot(data=folds, x="fold", y="iterations", hue="study", ax=ax, showfliers=False)
        ax.set(xlabel="Внешний фолд", ylabel="Деревьев после early stopping")

    atlas.plot(section, "early_stopping_folds", "Число деревьев после ранней остановки", folds_saved,
               "Длина найдена на отдельном внутреннем фолде. Коробки показывают разброс по исследованным настройкам.",
               stopping)

    def fold_auc(ax):
        sns.violinplot(data=folds.loc[folds.state.eq("COMPLETE")], x="fold", y="auc",
                       hue="study", ax=ax, cut=0, inner="quart")
        ax.set(xlabel="Внешний фолд", ylabel="ROC-AUC")

    atlas.plot(section, "optuna_fold_auc", "Разброс ROC-AUC по внешним фолдам", folds_saved,
               "Только завершённые попытки. Корреляция моделей в пределах фолдов не оценивается по этому графику.",
               fold_auc)

    def stopping_rate(ax):
        details = folds.merge(trials[["study", "number", "params_learning_rate"]],
                              on=["study", "number"], validate="many_to_one")
        sns.scatterplot(data=details, x="params_learning_rate", y="iterations",
                        style="state", hue="study", alpha=.55, ax=ax)
        ax.set(xscale="log", xlabel="Темп обучения", ylabel="Деревьев после остановки")

    trace = folds.merge(trials[["study", "number", "params_learning_rate"]],
                        on=["study", "number"], validate="many_to_one")
    trace_saved = atlas.data("early_stopping_learning_rate", trace)
    atlas.plot(section, "early_stopping_rate", "Темп обучения и число деревьев", trace_saved,
               "Точка — фолд попытки, включая отсечённые. Лимит составляет 450 деревьев.", stopping_rate)


def training_diagnostics(atlas):
    folds = pd.read_csv(ML / "fold_fits.csv")
    logit = pd.read_csv(ML / "logit_matrix.csv").sort_values("mean_fold_auc", ascending=False)
    logit["Ранг"] = np.arange(1, len(logit) + 1)
    logit_data = atlas.data("logit_matrix", logit)
    section = "Контроли и история"
    transforms = {"identity": "Без шкалы", "robust": "Robust", "yeo_johnson": "Yeo–Johnson",
                  "quantile": "Квантили", "standard": "Стандартизация", "minmax": "Min–Max"}

    def logit_matrix(ax):
        matrix = logit.assign(scaler=logit.scaler.map(transforms)).pivot(
            index="encoding", columns="scaler", values="mean_fold_auc")
        matrix = matrix.reindex(index=["numeric", "oe", "ohe"], columns=list(transforms.values()))
        sns.heatmap(matrix, annot=True, fmt=".4f", cmap="crest", ax=ax, cbar_kws={"label": "ROC-AUC"})
        ax.set(xlabel="Преобразование", ylabel="Кодирование PAY")

    atlas.plot(section, "logit_16", "Шестнадцать конфигураций логита", logit_data,
               "Средний ROC-AUC по 5 внешним фолдам. Преобразования и импутация обучены внутри фолда.",
               logit_matrix)

    def logit_rank(ax):
        view = logit.assign(display=lambda t: t.encoding + " · " + t.scaler.map(transforms))
        sns.barplot(data=view, x="mean_fold_auc", y="display", hue="encoding", legend=False, ax=ax)
        ax.set(xlim=(.755, .782), xlabel="Средний ROC-AUC по 5 фолдам", ylabel="PAY · преобразование")

    atlas.plot(section, "logit_rank", "Ранг конфигураций логита", logit_data,
               "Шкала ROC-AUC начинается с 0,755 для детализации. Вариант без шкалы достиг лимита итераций.",
               logit_rank, (9.5, 6.7))
    logit_folds = folds.loc[folds.model.str.startswith("logit_")].merge(
        logit[["model", "Ранг"]], on="model", validate="many_to_one")
    logit_folds["Отклонение"] = logit_folds.auc - logit_folds.groupby("fold").auc.transform("mean")
    lf_data = atlas.data("logit_fold_scores", logit_folds)

    def relative_logit(ax):
        matrix = logit_folds.pivot(index="model", columns="fold", values="Отклонение").reindex(logit.model)
        sns.heatmap(matrix, cmap="vlag", center=0, annot=True, fmt=".003f", ax=ax)
        ax.set(xlabel="Внешний фолд", ylabel="Конфигурация логита")

    atlas.plot(section, "logit_folds", "Устойчивость вариантов логита по фолдам", lf_data,
               "Ячейка — разница ROC-AUC конфигурации и среднего ROC-AUC логитов на том же фолде.",
               relative_logit, (10, 7.5))

    history = folds.loc[folds.model.str.startswith("boosting_history_") | folds.model.eq(FIXED)].copy()
    history["Доля, %"] = history.fraction * 100
    hist_data = atlas.data("history_by_fold", history)

    def draw_history(ax):
        for _, rows in history.groupby("fold"):
            rows = rows.sort_values("fraction")
            ax.plot(rows["Доля, %"], rows.auc, color="#8898ac", alpha=.65)
        line = history.groupby("Доля, %").auc.mean()
        ax.plot(line.index, line, "o-", color="#15446c", lw=2.5, label="Среднее")
        ax.set(xscale="log", xlabel="Доля обучающих групп, %", ylabel="ROC-AUC")
        ax.set_xticks(line.index, labels=[f"{v:g}" for v in line.index])
        ax.legend()

    atlas.plot(section, "history_auc", "Рост качества с объёмом размеченных аккаунтов", hist_data,
               "Серые линии — фолды. Оценочные ID фиксированы. История — аккаунты одного исходного снимка.",
               draw_history)

    def event_size(ax):
        sns.scatterplot(data=history, x="events_train", y="auc", hue="fold", palette="deep", ax=ax)
        ax.set(xscale="log", xlabel="Число дефолтов в обучении", ylabel="ROC-AUC")

    atlas.plot(section, "history_events", "Число наблюдавшихся дефолтов и качество", hist_data,
               "Каждая точка — объём обучения в одном фолде. Горизонтальная шкала логарифмическая.", event_size)

    def sizes(ax):
        sns.lineplot(data=history, x="Доля, %", y="n_train", ax=ax, label="Все аккаунты", estimator="mean")
        sns.lineplot(data=history, x="Доля, %", y="events_train", ax=ax, label="Дефолты", estimator="mean")
        ax.set(xscale="log", yscale="log", xlabel="Доля обучающих групп, %", ylabel="Строк в обучении")

    atlas.plot(section, "history_sizes", "Сколько строк и дефолтов доступно модели", hist_data,
               "Средние численности по внешним фолдам и разброс среднего на графике.", sizes)

    def history_time(ax):
        sns.scatterplot(data=history, x="n_train", y="seconds", hue="fold", palette="deep", ax=ax)
        ax.set(xscale="log", xlabel="Размер обучающего поднабора", ylabel="Секунды на фолд")

    atlas.plot(section, "history_runtime", "Объём обучения и длительность фита", hist_data,
               "Затраты отражают локальный запуск и включают расчёт OOF-прогнозов.", history_time)
    paired = pd.concat([pd.read_csv(ML / "paired_oof.csv"), pd.read_csv(ML / "paired_median_ratios_oof.csv")],
                       ignore_index=True)
    paired_data = atlas.data("paired_oof", paired)
    comparisons = paired.loc[~paired.control.str.contains("history|expert")]

    def forest(ax):
        view = comparisons.assign(
            contrast=comparisons.candidate.map(DISPLAY).fillna(comparisons.candidate) + " − "
            + comparisons.control.map(DISPLAY).fillna(comparisons.control)).iloc[::-1]
        ax.errorbar(view.delta_auc, np.arange(len(view)), fmt="o", color="#285d86",
                    xerr=[view.delta_auc - view.ci_low, view.ci_high - view.delta_auc], capsize=3)
        ax.axvline(0, color="grey", ls="--")
        ax.set_yticks(np.arange(len(view)), view.contrast)
        ax.set(xlabel="Парная разница ROC-AUC, 95% ДИ", ylabel=None)

    atlas.plot(section, "paired_ablations", "Признаки, настройка и логит · парные OOF-сравнения", paired_data,
               "2 000 парных бутстрэп-реплик по группам. Разведочные сравнения; тюнинг использовал те же фолды.",
               forest, (12, 6))


def outcome_rows(scores):
    """Compute every model and external-fold slice with deterministic quota ties."""
    models = scores.columns.difference(["id", "group", "y", "fold"], sort=False)
    totals, quotas = [], []
    slices = [("Все OOF", scores), *[(f"Фолд {fold}", part) for fold, part in scores.groupby("fold")]]
    grid = sorted(set((.01, .02, *QUOTAS, *np.linspace(.025, 1, 40))))
    for scope, part in slices:
        y = part.y.to_numpy()
        n, events = len(y), int(y.sum())
        for model in models:
            score = part[model].to_numpy()
            fpr, tpr, _ = roc_curve(y, score)
            auc = np.trapezoid(tpr, fpr)
            totals.append({"scope": scope, "model": model, "n": n, "events": events,
                           "bad_rate": events / n, "ROC-AUC": auc, "Gini": 2 * auc - 1,
                           "AP": average_precision_score(y, score), "KS": np.max(tpr - fpr)})
            sorted_indices = np.lexsort((part.id.to_numpy(dtype=str), -score))
            tp_all = np.cumsum(y[sorted_indices])
            for quota in grid:
                flagged = min(n, math.ceil(round(n * quota, 10)))
                tp = int(tp_all[flagged - 1])
                fp, fn, tn = flagged - tp, events - tp, n - flagged - events + tp
                denom = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
                quotas.append({"scope": scope, "model": model, "n": n, "events": events, "quota": quota,
                               "flagged": flagged, "tp": tp, "fp": fp, "fn": fn, "tn": tn,
                               "precision": tp / flagged, "recall": tp / events,
                               "lift": (tp / flagged) / (events / n), "f1": 2 * tp / (flagged + events),
                               "mcc": (tp * tn - fp * fn) / denom if denom else np.nan})
    return pd.DataFrame(totals), pd.DataFrame(quotas)


def deciles(scores, models):
    z = norm.ppf(.975)
    for model in models:
        ordered = scores.sort_values("id", kind="stable").sort_values(model, ascending=False, kind="stable")
        for index, ids in enumerate(np.array_split(np.arange(len(ordered)), 10), start=1):
            part = ordered.iloc[ids]
            n, events = len(part), int(part.y.sum())
            p = events / n
            center = (p + z * z / (2 * n)) / (1 + z * z / n)
            radius = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
            yield {"model": model, "decile": 11 - index, "n": n, "events": events, "bad_rate": p,
                   "wilson_low": center - radius, "wilson_high": center + radius,
                   "score_min": part[model].min(), "score_max": part[model].max()}


def dev_metrics(atlas):
    section = "Качество OOF"
    scores = pd.read_csv(ML / "scores_oof.csv", dtype={"id": str, "group": str})
    ratio = pd.read_csv(ML / "scores_median_ratios_oof.csv", dtype={"id": str})
    name = "boosting_median_ratios_fixed"
    scores = scores.merge(ratio[["id", name]], on="id", validate="one_to_one")
    logit = pd.read_csv(ML / "logit_matrix.csv").sort_values("mean_fold_auc", ascending=False).iloc[0].model
    DISPLAY[logit] = "Логит, лучший"
    models = [EXPERT, RAW, FIXED, logit, TUNED, name]
    totals, quotas = outcome_rows(scores)
    totals["label"] = totals.model.map(DISPLAY)
    quotas["label"] = quotas.model.map(DISPLAY)
    totals_data = atlas.data("metrics_pooled_and_folds", totals)
    quotas_data = atlas.data("quota_curve_pooled_and_folds", quotas)
    atlas.data("locked_quota_metrics", quotas.loc[quotas.quota.isin(QUOTAS)])
    selected = totals.loc[totals.model.isin(models)]
    base = scores.y.mean()
    title = f"N = {len(scores):,}, дефолтов = {int(scores.y.sum()):,}".replace(",", " ")
    paths = []
    for model in models:
        fpr, tpr, _ = roc_curve(scores.y, scores[model])
        precision, recall, _ = precision_recall_curve(scores.y, scores[model])
        for kind, a, b in (("ROC", fpr, tpr), ("PR", recall, precision)):
            paths.append(pd.DataFrame({"model": model, "label": DISPLAY[model], "curve": kind, "x": a, "y": b}))
    paths = pd.concat(paths, ignore_index=True)
    path_data = atlas.data("roc_pr_oof", paths)
    for kind, xlab, ylab in (("ROC", "Доля ложных срабатываний", "Доля пойманных дефолтов"),
                            ("PR", "Полнота", "Точность")):
        curve = paths.loc[paths.curve.eq(kind)]

        def draw(ax):
            sns.lineplot(data=curve, x="x", y="y", hue="label", ax=ax, sort=False, estimator=None)
            if kind == "ROC":
                ax.plot([0, 1], [0, 1], ls="--", color="grey", lw=1)
            else:
                ax.axhline(base, ls="--", color="grey", lw=1)
                ax.set_ylim(0, 1)
            ax.set(xlabel=xlab, ylabel=ylab)

        atlas.plot(section, f"{kind.lower()}_oof", f"{kind} · {title}", path_data,
                   "Объединённые OOF-прогнозы. Для PR горизонтальная линия — базовая частота дефолтов.", draw)

    def roc_zoom(ax):
        view = paths.loc[paths.curve.eq("ROC")]
        sns.lineplot(data=view, x="x", y="y", hue="label", ax=ax, sort=False, estimator=None)
        ax.set(xlim=(0, .20), ylim=(0, .65), xlabel="Доля ложных срабатываний", ylabel="Доля пойманных дефолтов")

    atlas.plot(section, "roc_low_fpr", f"ROC в зоне низкого FPR · {title}", path_data,
               "Увеличение заранее заданной области кривой ROC с долей ложных срабатываний до 20%.", roc_zoom)
    for metric in CALCULATED:

        def fold_metric(ax):
            fold = selected.loc[selected.scope.ne("Все OOF")]
            sns.pointplot(data=fold, x="scope", y=metric, hue="label", ax=ax, errorbar=None, markers="o")
            ax.set(xlabel="Внешний фолд", ylabel=metric)
            ax.legend(loc="best", fontsize=8)

        atlas.plot(section, f"fold_{metric.lower().replace('-', '_')}", f"{metric} по внешним фолдам",
                   totals_data, "Метрика рассчитана отдельно на тестовых ID каждого фолда.", fold_metric)
    pooled = quotas.loc[quotas.scope.eq("Все OOF") & quotas.model.isin(models)].copy()
    pooled["Доля, %"] = pooled.quota * 100
    for metric, label in (("precision", "Точность"), ("recall", "Полнота · CAP"), ("lift", "Lift"),
                          ("f1", "F1"), ("mcc", "Коэффициент Мэтьюса")):

        def quota_line(ax):
            sns.lineplot(data=pooled.loc[pooled.quota.le(.5)], x="Доля, %", y=metric, hue="label", ax=ax)
            for k in QUOTAS:
                ax.axvline(k * 100, lw=.7, color="#a6adb7", zorder=0)
            ax.set(xlabel="Доля выбранных аккаунтов, %", ylabel=label)
            ax.legend(fontsize=8, loc="best")

        atlas.plot(section, f"quota_{metric}", f"{label} по квотам · {title}", quotas_data,
                   "Отбираются аккаунты с наиболее высоким баллом, равенства разрешаются по ID. Линии на 5%, 10%, 20%.",
                   quota_line)
    snapshot = pooled.loc[pooled.quota.isin(QUOTAS)].copy()
    pivot = snapshot.pivot(index="quota", columns="model", values=["precision", "recall"])
    difference = pd.concat([(pivot[m][TUNED] - pivot[m][EXPERT]).rename(m)
                            for m in ("precision", "recall")], axis=1).reset_index().melt(
                                id_vars="quota", var_name="metric", value_name="delta")
    difference["Квота"] = difference.quota.map(lambda value: f"{value:.0%}")
    difference["Разница, п.п."] = difference.delta * 100
    diff_data = atlas.data("quota_gain_vs_expert", difference)

    def delta_quota(ax):
        sns.barplot(data=difference, x="Квота", y="Разница, п.п.", hue="metric", ax=ax)
        ax.axhline(0, color="grey", lw=1)
        ax.set(xlabel="Квота с высоким баллом", ylabel="Прирост, процентных пунктов")

    atlas.plot(section, "quota_delta", f"Прирост точности и полноты к правилу · {title}",
               diff_data, "Разница оптимизированного LightGBM и экспертного правила при одних и тех же квотах.",
               delta_quota)
    atlas.html(section, "quotas_explore", f"Доля выбранных аккаунтов и CAP · {title}", quotas_data,
               "На точках доступны размер отбора, точность, полнота, F1, MCC и lift.",
               px.line(pooled, x="Доля, %", y="recall", color="label",
                       hover_data=["flagged", "tp", "precision", "f1", "mcc", "lift"],
                       labels={"recall": "Доля пойманных дефолтов", "label": "Модель"}))
    decile = pd.DataFrame(deciles(scores, models))
    dec_data = atlas.data("decile_bad_rate_wilson", decile)

    def decile_chart(ax):
        for model in (EXPERT, logit, TUNED):
            rows = decile.loc[decile.model.eq(model)]
            ax.errorbar(rows.decile, rows.bad_rate * 100, fmt="o-", capsize=2, label=DISPLAY[model],
                        yerr=[(rows.bad_rate - rows.wilson_low) * 100, (rows.wilson_high - rows.bad_rate) * 100])
        ax.set_xticks(range(1, 11))
        ax.set(xlabel="Дециль балла от низкого к высокому", ylabel="Наблюдавшиеся дефолты, %")
        ax.legend()

    atlas.plot(section, "decile_bad_rate", f"Фактические дефолты по децилям · {title}", dec_data,
               "Равенства разрешаются по ID. Интервалы Wilson описательны и не учитывают группы. Балл используется как ранг.",
               decile_chart)
    return scores, title


def cases_and_segments(atlas, scores, title):
    section = "Ошибки и сегменты"
    features = pd.read_csv(DEV, usecols=["id", *RAW_COLUMNS], dtype={"id": str})
    derived = build_features(features)
    context = pd.DataFrame({"id": features.id,
                            "Лимит": np.where(features.LIMIT_BAL.ge(100000), "≥100 тыс.", "<100 тыс."),
                            "Последний статус": np.where(features.PAY_0.gt(0), "Положительная задержка",
                                                         "Без положительной задержки"),
                            "Покрытие 5 мес.": np.where(derived.coverage_pooled_5m.notna(), "Доступно",
                                                          "Недоступно")})
    data = scores.merge(context, on="id", validate="one_to_one")
    records, slices = [], []
    rows = []
    for model in (TUNED, FIXED, EXPERT):
        rank = data[model].rank(pct=True)
        for label in (0, 1):
            subset = rank.loc[data.y.eq(label)]
            counts, boundaries = np.histogram(subset, bins=np.linspace(0, 1, 41))
            rows.extend({"model": model, "y": label, "left": left, "right": right, "n": int(n),
                         "share": n / len(subset)}
                        for left, right, n in zip(boundaries[:-1], boundaries[1:], counts, strict=True))
        ordered = data.sort_values("id").sort_values(model, ascending=False, kind="stable")
        flagged = set(ordered.head(math.ceil(.10 * len(data))).id)
        for dimension in ("Лимит", "Последний статус", "Покрытие 5 мес."):
            for name, part in data.groupby(dimension):
                flags = part.id.isin(flagged)
                n, events = len(part), int(part.y.sum())
                true_pos = int((flags & part.y.eq(1)).sum())
                false_pos = int((flags & part.y.eq(0)).sum())
                fpr, tpr, _ = roc_curve(part.y, part[model])
                slices.append({"model": model, "dimension": dimension, "segment": name, "n": n,
                               "share": n / len(data), "events": events, "bad_rate": events / n,
                               "global_quota": .10, "selected_n": int(flags.sum()),
                               "flag_rate": flags.mean(), "tpr": true_pos / events,
                               "fpr": false_pos / (n - events), "auc": np.trapezoid(tpr, fpr)})
        for actual, mark, kind in ((0, True, "Ложное срабатывание"), (1, False, "Пропущенный дефолт"),
                                    (1, True, "Пойманный дефолт"), (0, False, "Верный отрицательный")):
            mask = data.y.eq(actual) & data.id.isin(flagged).eq(mark)
            records.append({"model": model, "case": kind, "n": int(mask.sum()), "y": actual, "quota": .10})
    ranks = pd.DataFrame(rows)
    rk_data = atlas.data("class_rank_histogram", ranks)
    slices = pd.DataFrame(slices)
    sg_data = atlas.data("segment_metrics", slices)
    errors = pd.DataFrame(records)
    er_data = atlas.data("confusion_at_10pct", errors)

    def score_classes(ax):
        view = ranks.loc[ranks.model.eq(TUNED)]
        for label, series in view.groupby("y"):
            ax.step(series.right, series.share * 100, where="post", label=f"Фактический y={label}")
        ax.set(xlabel="Процентиль OOF-балла, от 0 до 1", ylabel="Доля класса в интервале, %")
        ax.legend()

    atlas.plot(section, "class_ranks", f"Распределение рангов по фактическому классу · {title}", rk_data,
               "Процентиль считается на всех OOF ID, затем строятся распределения в пределах фактических классов.",
               score_classes)

    def confusion(ax):
        view = errors.assign(Модель=errors.model.map(DISPLAY))
        sns.barplot(data=view, x="n", y="case", hue="Модель", ax=ax)
        ax.set(xlabel="Аккаунтов", ylabel=None)

    atlas.plot(section, "quota_confusion", f"Ошибки при квоте 10% · {title}", er_data,
               "Фактические классы и попадание в общую верхнюю десятую часть OOF-ранжирования.", confusion)
    for metric, label in (("auc", "ROC-AUC"), ("flag_rate", "Доля отбора, %"), ("tpr", "Пойманные дефолты, %"),
                          ("fpr", "Ложные срабатывания, %")):

        def segments(ax):
            view = slices.assign(Модель=slices.model.map(DISPLAY),
                                 Категория=slices.dimension + " · " + slices.segment)
            if metric != "auc":
                view[metric] *= 100
            sns.barplot(data=view, x=metric, y="Категория", hue="Модель", ax=ax)
            ax.set(xlabel=label, ylabel=None)

        atlas.plot(section, f"segment_{metric}", f"{label} по сегментам · {title}", sg_data,
                   "Входы — лимит, последний статус и доступность покрытия. Порог отбора общий на 10% OOF ID.",
                   segments, (12, 5.7))

    def counts(ax):
        view = slices.loc[slices.model.eq(TUNED)].assign(
            Категория=lambda t: t.dimension + " · " + t.segment)
        y = np.arange(len(view))
        ax.barh(y, view.n - view.events, label="y=0", color="#458aa2")
        ax.barh(y, view.events, left=view.n - view.events, label="y=1", color="#c28249")
        ax.set_yticks(y, view.Категория)
        ax.set(xlabel="Число OOF аккаунтов", ylabel=None)
        ax.legend()

    atlas.plot(section, "segment_support", "Покрытие сегментов и фактические дефолты", sg_data,
               "Три разбиения одного набора OOF. Сегменты разных разбиений пересекаются.", counts, (12, 5.7))


def main():
    sns.set_theme(style="whitegrid", context="notebook", font="DejaVu Sans")
    atlas = Atlas()
    feature_search(atlas)
    training_diagnostics(atlas)
    scores, title = dev_metrics(atlas)
    cases_and_segments(atlas, scores, title)
    atlas.finish()


if __name__ == "__main__":
    main()
