"""Offline figures for the four direct DeepSeek formats and their repetitions."""
import argparse
import html
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import seaborn as sns
from scipy.stats import kendalltau, spearmanr

from research.taiwan.eda_atlas import Atlas

STORE = Path("results/taiwan/multi")
OUT = Path("results/taiwan/atlas/multi")
FORM_NAMES = {
    "probability": "Вероятность", "binary": "Бинарный ответ", "ordinal5": "Шкала 1–5",
    "ordinal10": "Шкала 1–10",
}
CONTROLS = {
    "expert": "Экспертное правило", "boosting": "LightGBM · 80 полей",
    "logistic": "Логрег · 80 полей", "boosting_full": "LightGBM · 84 поля",
    "logistic_full": "Логрег · 84 поля",
}
FINAL = "mean4"
STRICT = "strict_16"
REPEAT = (1, 2, 3, 4)
COLORS = sns.color_palette("colorblind", 10)


def pairwise_stability(attempts):
    rows = []
    for form, table in attempts.groupby("format"):
        wide = table.pivot(index="id", columns="repeat", values="score")
        for i, first in enumerate(REPEAT):
            for second in REPEAT[i + 1:]:
                pair = wide[[first, second]].dropna()
                left, right = pair[first], pair[second]
                scale_valid = len(pair) > 1 and left.nunique() > 1 and right.nunique() > 1
                rows.append({
                    "format": form, "repeat_a": first, "repeat_b": second, "n_common": len(pair),
                    "coverage": len(pair) / len(wide), "spearman": spearmanr(left, right).statistic if scale_valid else np.nan,
                    "kendall_tau_b": kendalltau(left, right).statistic if scale_valid else np.nan,
                    "exact_agreement": left.eq(right).mean(), "mean_abs_diff": (left - right).abs().mean(),
                })
    return pd.DataFrame(rows)


def account_spread(attempts):
    return attempts.groupby(["id", "format"], as_index=False).agg(
        n_valid=("score", "count"), score_mean=("score", "mean"), score_sd=("score", "std"),
        score_min=("score", "min"), score_max=("score", "max"),
    ).assign(spread=lambda x: (x.score_max - x.score_min).where(x.n_valid >= 2))


def save(atlas, key, section, heading, table, description, draw, size=(9.5, 5)):
    fig, axis = plt.subplots(figsize=size, layout="constrained")
    draw(axis)
    axis.set_title(heading, loc="left")
    atlas.save(fig, key, section, heading, table, description)


def stability_charts(atlas, attempts):
    stability = pairwise_stability(attempts)
    spread = account_spread(attempts)
    spread["format_name"] = spread.format.map(FORM_NAMES)
    section = "Стабильность повторов"
    n = attempts.id.nunique()
    for form, subset in stability.groupby("format"):
        label = FORM_NAMES[form]
        for metric, name in (("spearman", "Спирмен"), ("exact_agreement", "Точное совпадение")):
            matrix = pd.DataFrame(np.nan, index=REPEAT, columns=REPEAT)
            for row in subset.itertuples():
                matrix.loc[row.repeat_a, row.repeat_b] = getattr(row, metric)

            def heat(axis):
                sns.heatmap(matrix, ax=axis, annot=True, fmt=".2f", cmap="crest", vmin=-1 if metric == "spearman" else 0,
                            vmax=1, cbar_kws={"label": name})
                axis.set(xlabel="Второй повтор", ylabel="Первый повтор")

            save(atlas, f"stability_{form}_{metric}", section, f"{label} · {name} по парам", subset,
                 f"До {n} ID. Для каждой пары включены только карты с двумя валидными ответами.", heat,
                 (7.5, 5.3))

    def spread_plot(axis):
        sns.ecdfplot(data=spread, x="spread", hue="format_name", ax=axis)
        axis.set(xlabel="Максимальный минус минимальный балл внутри формата", ylabel="Доля карт")

    save(atlas, "repeat_spread", section, f"Разброс между повторами · {n} карт", spread,
         "Разброс вычисляется при двух и более валидных ответах для формата.", spread_plot)
    coverage = spread.groupby(["format", "format_name", "n_valid"], as_index=False).size()
    coverage["share"] = coverage["size"] / n

    def coverage_plot(axis):
        sns.barplot(data=coverage, x="n_valid", y="share", hue="format_name", ax=axis)
        axis.set(xlabel="Валидных повторов из четырёх", ylabel="Доля карт")

    save(atlas, "repeat_coverage", section, f"Полнота ответов · {n} карт", coverage,
         "Для каждого формата показано число карт с нулём, одним, двумя, тремя и четырьмя валидными ответами.",
         coverage_plot)


def operational(atlas, events):
    table = events.copy()
    table["format_name"] = table.format.map(FORM_NAMES)
    summary = table.groupby(["format", "format_name", "repeat"], as_index=False).agg(
        attempted=("id", "size"), valid=("score", "count"), known_cost=("cost_rub", "count"),
        verified_rub=("cost_rub", lambda v: v.sum(min_count=1)), latency_p50=("latency_ms", "median"),
        latency_p95=("latency_ms", lambda v: v.quantile(.95)),
    )
    section = "Стоимость и время"
    for column, heading, unit in (("verified_rub", "Подтверждённые расходы по повторам", "Рубли"),
                                  ("latency_p50", "Медианная длительность запроса", "Миллисекунды"),
                                  ("latency_p95", "95-й процентиль длительности запроса", "Миллисекунды")):

        def plot(axis):
            sns.barplot(data=summary, x="repeat", y=column, hue="format_name", ax=axis)
            axis.set(xlabel="Номер повтора", ylabel=unit)

        save(atlas, column, section, heading, summary,
             "В CSV приведены число вызовов, валидных ответов и строк с подтверждённой стоимостью. "
             "Неизвестные стоимости остаются пустыми.", plot)


def discrimination_charts(atlas, metrics, curves, prefixes, names):
    section = "Качество на исходах"
    cohort = metrics.loc[metrics.scope.eq("Все карты")].iloc[0]
    support = f"{cohort.n} карт, {cohort.events} дефолтов"
    for measure, metric in (("ROC-AUC", "auc"), ("AP", "ap")):
        merged = metrics.merge(prefixes, on="model", validate="many_to_one")
        merged["format_name"] = merged.format.map(FORM_NAMES).fillna("Двойное среднее")

        def history(axis):
            for (method, scope), rows in merged.groupby(["format_name", "scope"]):
                rows = rows.sort_values("k")
                style = "o-" if scope == "Все карты" else "o--"
                axis.plot(rows.k, rows[metric], style, label=f"{method} · {scope}", markersize=4)
            axis.set(xticks=REPEAT, xlabel="Первые k повторов каждого формата", ylabel=measure)
            axis.legend(fontsize=8, loc="best", ncols=2)

        save(atlas, f"prefix_{metric}", section, f"{measure} и число повторов · {support}", merged,
             "Для каждого k используется вложенный префикс. Сплошные линии соответствуют политике подстановок, "
             "пунктир — общей валидной подвыборке для сравниваемых префиксов.", history, (11, 6))

    select = {FINAL, *CONTROLS, *prefixes.loc[prefixes.k.eq(4), "model"]}
    selected = curves.loc[curves.scope.eq("Все карты") & curves.model.isin(select)].copy()
    selected["display"] = selected.model.map(names)
    prevalence = cohort.events / cohort.n
    for kind, x_title, y_title in (("ROC", "FPR", "Полнота"), ("PR", "Полнота", "Точность")):
        data = selected.loc[selected.curve.eq(kind)]

        def draw(axis):
            for color, (model, rows) in zip(COLORS, data.groupby("display", sort=False)):
                axis.plot(rows.x, rows.y, label=model, color=color, lw=1.6)
            if kind == "ROC":
                axis.plot([0, 1], [0, 1], ls="--", c="#888", lw=.9)
            else:
                axis.axhline(prevalence, ls="--", color="#888", lw=.9)
            axis.set(xlabel=x_title, ylabel=y_title, xlim=(0, 1), ylim=(0, 1))
            axis.legend(fontsize=8)

        save(atlas, kind.lower(), section, f"{kind} · {support}", data,
             "Одна общая когорта. Исторические контроли используют прежнюю локальную разметку.", draw, (10.4, 6))
    filename = "figures/curves_interactive.html"
    datafile = "tables/curves_interactive.csv"
    selected.to_csv(atlas.out / datafile, index=False)
    chart = px.line(selected, x="x", y="y", color="display", facet_col="curve",
                    labels={"x": "FPR / полнота", "y": "Полнота / точность", "display": "Метод"})
    chart.update_layout(template="plotly_white", height=510)
    chart.write_html(atlas.out / filename, include_plotlyjs=True)
    atlas.rows.append({"section": section, "title": f"ROC и PR · {support}", "file": filename,
                       "data": datafile, "description": "Автономный интерактивный график с исходной таблицей."})


def index(atlas, attempts, measures=None):
    sections = {}
    for row in atlas.rows:
        sections.setdefault(row["section"], []).append(row)
    esc = html.escape
    nav, cards = [], []
    for idx, (section, rows) in enumerate(sections.items()):
        nav.append(f'<a href="#section-{idx}">{esc(section)}</a>')
        cards.append(f'<section id="section-{idx}"><h2>{esc(section)}</h2><div class="grid">')
        for row in rows:
            title, image, data = (esc(row[key], quote=True) for key in ("title", "file", "data"))
            media = f'<iframe src="{image}" title="{title}" loading="lazy"></iframe>' if image.endswith(
                ".html") else f'<a href="{image}"><img src="{image}" alt="{title}" loading="lazy"></a>'
            cards.append(f'<article><h3>{title}</h3>{media}<p>{esc(row["description"])}</p>'
                         f'<a href="{data}">Исходная таблица CSV</a></article>')
        cards.append("</div></section>")
    summary = ""
    if measures is not None:
        summary = measures.loc[measures.scope.eq("Все карты"), ["model", "n", "events", "auc", "ap", "ks"]].to_html(
            index=False, float_format=lambda x: f"{x:.4f}")
    page = f"""<!doctype html><html lang="ru"><head><meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1"><title>DeepSeek: повторные оценки</title>
    <style>body{{margin:0;font:16px/1.5 system-ui;background:#ecf2f4;color:#142838}}
    header,main{{max-width:1450px;margin:auto;padding:1.6rem}}h1{{line-height:1.1;font-size:clamp(2rem,4vw,3.8rem)}}
    nav{{display:flex;flex-wrap:wrap;gap:1em}}a{{color:#136180}}.grid{{display:grid;gap:1rem;
    grid-template-columns:repeat(auto-fit,minmax(min(100%,520px),1fr))}}
    article{{background:white;border:1px solid #dce5eb;border-radius:7px;padding:1rem}}
    img{{max-width:100%;height:auto}}iframe{{width:100%;height:520px;border:0}}table{{border-collapse:collapse;
    background:white}}td,th{{padding:.42em .7em;border-bottom:1px solid #dce5eb}}</style></head>
    <body><header><h1>Повторные оценки DeepSeek</h1>
    <p>{attempts.id.nunique()} карт · четыре прямых формата · четыре повтора на формат.</p>
    <p>Порядок усреднения фиксирован. Исторические контроли используют прежнюю разметку.</p>
    <nav><a href="catalog.csv">Каталог</a>{''.join(nav)}</nav></header>
    <main>{summary}{''.join(cards)}</main></body></html>"""
    (atlas.out / "index.html").write_text(page, encoding="utf-8")


def normalized(form, value):
    if form in ("probability", "binary"):
        return float(value)
    high = 5 if form == "ordinal5" else 10
    return (value - 1) / (high - 1)


def attempt_table(events_path, ids):
    records = []
    with events_path.open(encoding="utf-8-sig") as file:
        for line in file:
            if not line.strip():
                continue
            event = json.loads(line)
            form = event["variant"]
            if form not in FORM_NAMES or event["repeat"] not in REPEAT:
                raise ValueError(f"Unknown attempt format/key {form}")
            if event["status"] == "scored":
                score = normalized(form, event["value"])
                if not 0 <= score <= 1:
                    raise ValueError("Normalized score outside [0,1]")
            else:
                score = np.nan
            timing = event.get("timing") or {}
            billing = event.get("billing") or {}
            elapsed = event.get("latency_ms", timing.get("latency_ms", timing.get("elapsed_ms")))
            verified = event.get("billing_verified", billing.get("billing_verified", billing.get("verified")))
            cost = event.get("cost_rub", billing.get("cost_rub"))
            records.append({
                "id": str(event["id"]), "format": form, "repeat": event["repeat"], "score": score,
                "status": event["status"], "cost_rub": float(cost) if verified and cost is not None else np.nan,
                "latency_ms": float(elapsed) if elapsed is not None else np.nan,
                "user_sha256": event.get("user_sha256"),
            })
    attempts = pd.DataFrame(records)
    expected = pd.MultiIndex.from_product([ids, list(FORM_NAMES), REPEAT], names=["id", "format", "repeat"])
    observed = attempts.set_index(["id", "format", "repeat"]).index
    if not observed.is_unique or len(expected.difference(observed)) or len(observed.difference(expected)):
        raise ValueError("Expected 16 terminal events for each registered ID")
    hashes = attempts.groupby(["id", "format"]).user_sha256.nunique()
    if hashes.gt(1).any():
        raise ValueError("Inconsistent within-format repeat input hashes")
    return attempts


def cost_and_effects(atlas, attempts, measures, prefixes, paired, names):
    section = "Добавочная польза повторов"
    prefix_costs = []
    for row in prefixes.itertuples():
        subset = attempts.loc[attempts.repeat.le(row.k)]
        if row.format in FORM_NAMES:
            subset = subset.loc[subset.format.eq(row.format)]
        prefix_costs.append({
            "model": row.model, "name": names[row.model], "format": row.format, "k": row.k,
            "known_requests": int(subset.cost_rub.notna().sum()), "attempts": len(subset),
            "verified_rub": subset.cost_rub.sum(min_count=1),
        })
    costs = pd.DataFrame(prefix_costs).merge(measures.loc[measures.scope.eq("Все карты")], on="model",
                                            validate="one_to_one")
    costs["group"] = costs.format.map(FORM_NAMES).fillna("Двойное среднее")

    def plot(axis):
        for method, series in costs.groupby("group"):
            series = series.sort_values("k")
            axis.plot(series.verified_rub, series.auc, "o-", label=method)
            for x, y, k in zip(series.verified_rub, series.auc, series.k, strict=True):
                if np.isfinite(x):
                    axis.annotate(str(k), (x, y), xytext=(3, 5), textcoords="offset points")
        axis.set(xlabel="Подтверждённые рубли по всей когорте", ylabel="ROC-AUC")
        axis.legend(fontsize=8, loc="best")

    if costs.verified_rub.notna().any():
        save(atlas, "cost_performance", section, "Подтверждённая стоимость и ROC-AUC", costs,
             "Номер точки — k. При неизвестной стоимости ось показывает только подтверждённую часть; "
             "CSV содержит число подтверждённых расходов и попыток.", plot)
    policy = paired.loc[paired.scope.eq("all")] if "scope" in paired else paired
    complete = policy.dropna(subset=["delta_auc", "ci_low", "ci_high"]).copy()
    if complete.empty:
        return
    complete["contrast"] = (complete.candidate.map(names).fillna(complete.candidate)
                            + " − " + complete.control.map(names).fillna(complete.control))
    compare = complete.loc[(complete.candidate.isin(prefixes.model) & complete.control.isin(prefixes.model))
                           | (complete.candidate.eq(FINAL) & complete.control.isin(CONTROLS))].head(24)
    if compare.empty:
        return

    def forest(axis):
        points = compare.iloc[::-1]
        ypos = np.arange(len(points))
        axis.hlines(ypos, points.ci_low, points.ci_high, color="#356686")
        axis.scatter(points.delta_auc, ypos, color="#234355", zorder=3)
        axis.axvline(0, color="#7a8690", ls="--", lw=.9)
        axis.set_yticks(ypos, points.contrast)
        axis.set(xlabel="Разница ROC-AUC, 95% ДИ")

    save(atlas, "paired_auc", section, "Парные изменения ROC-AUC · общие ID", compare,
         "Показаны предварительно зарегистрированные контрасты повторов, двойного среднего и контролей.", forest,
         (11.8, max(4.5, len(compare) * .32)))


def specifications():
    prefixes = pd.DataFrame([
        *[{"model": f"{form}_k{k}", "format": form, "k": k} for form in FORM_NAMES for k in REPEAT],
        *[{"model": f"mean{k}", "format": "ensemble", "k": k} for k in REPEAT],
    ])
    names = {**CONTROLS, STRICT: "Двойное среднее · только полные ответы", **{
        row.model: f"{FORM_NAMES.get(row.format, 'Двойное среднее')} · k={row.k}"
        for row in prefixes.itertuples()
    }}
    return prefixes, names


def reader_figures(atlas, scores, curves, measures, names):
    """Make model-specific PR and distributions with both locked cohorts."""
    suites = (("Все карты", scores), ("Все 16 валидны", scores.loc[scores.all16_valid]))
    for model, display in names.items():
        if model not in scores:
            continue
        pr = curves.loc[curves.model.eq(model) & curves.curve.eq("PR")].copy()
        if pr.empty:
            continue
        details = measures.loc[measures.model.eq(model), ["scope", "n", "events", "ap", "pr_auc"]]
        pr = pr.merge(details, on="scope", validate="many_to_one")

        def precision_recall(axis):
            for idx, (scope, data) in enumerate(pr.groupby("scope", sort=False)):
                anchor = data.iloc[0]
                description = f"{scope} · n={anchor.n} · AP={anchor.ap:.3f}"
                axis.plot(data.x, data.y, label=description, color=COLORS[idx], lw=1.6)
                axis.axhline(anchor.events / anchor.n, ls="--", color=COLORS[idx], lw=.8, alpha=.45)
            axis.set(xlabel="Полнота", ylabel="Точность", xlim=(0, 1), ylim=(0, 1))
            axis.legend(loc="best", fontsize=8)

        section = f"Графики по моделям · {display.split(' · k=')[0]}"
        save(atlas, f"reader_pr_{model}", section, f"PR · {display}", pr,
             "Линии показывают всю когорту и полную подвыборку всех 16 ответов. Штрих — частота исхода в соответствующей выборке.",
             precision_recall, (8.5, 4.8))
        rows = []
        edges = np.linspace(0, 1, 21)
        for scope, table in suites:
            for label in (0, 1):
                part = table.loc[table.y.eq(label), model]
                counts, _ = np.histogram(part, bins=edges)
                rows.extend({"scope": scope, "model": model, "y": label, "n_class": len(part),
                             "left": left, "right": right, "count": int(count),
                             "share": count / len(part) if len(part) else np.nan}
                            for left, right, count in zip(edges[:-1], edges[1:], counts, strict=True))
        table = pd.DataFrame(rows)
        fig, axes = plt.subplots(1, 2, sharey=True, figsize=(11, 4.5), layout="constrained")
        for axis, (scope, _part) in zip(axes, suites, strict=True):
            for label, series in table.loc[table.scope.eq(scope)].groupby("y"):
                axis.stairs(series.share, edges, label=f"y={label} · n={series.n_class.iloc[0]}",
                            color=COLORS[label], lw=1.65)
            axis.set(title=scope, xlabel="Нормированный балл", xlim=(0, 1))
            axis.legend(loc="best", fontsize=8)
        axes[0].set_ylabel("Доля фактического класса в интервале")
        heading = f"Распределение по фактическому исходу · {display}"
        fig.suptitle(heading, fontsize=14)
        atlas.save(fig, f"reader_distribution_{model}", section, heading, table,
                   "Общие интервалы 0,05 и одинаковый масштаб. Нормированный балл используется для ранжирования.")


def classification_charts(atlas, store, names):
    thresholds = pd.read_csv(store / "thresholds.csv")
    matrices = pd.read_csv(store / "matrices.csv")
    ties = pd.read_csv(store / "quota_ties.csv")
    segments = pd.read_csv(store / "pay_0_slices.csv")
    policies = {"p50": "Балл ≥ 0,50", "top05": "Топ 5%", "top10": "Топ 10%", "top20": "Топ 20%"}
    for form in (*FORM_NAMES, "ensemble"):
        label = FORM_NAMES.get(form, "Двойное среднее")
        section = f"Пороги · {label}"
        series = [f"{form}_k{k}" if form != "ensemble" else f"mean{k}" for k in REPEAT]
        view = thresholds.loc[thresholds.scope.eq("all") & thresholds.model.isin(series)].copy()
        view["k"] = view.model.map({name: k for k, name in enumerate(series, 1)})
        view["Правило"] = view.policy.map(policies)
        plot_data = view.melt(id_vars=["k", "n", "events", "policy", "Правило", "model"],
                              value_vars=["precision", "recall", "f1"], var_name="metric", value_name="value")
        fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.2), sharey=True, layout="constrained")
        for axis, (metric, heading) in zip(axes, (("precision", "Точность"), ("recall", "Полнота"), ("f1", "F1")), strict=True):
            part = plot_data.loc[plot_data.metric.eq(metric)]
            sns.lineplot(data=part, x="k", y="value", hue="Правило", marker="o", estimator=None,
                         ax=axis, legend=metric == "f1")
            axis.set(xticks=REPEAT, xlabel="Первые k повторов", ylabel="Доля", title=heading, ylim=(0, 1))
        heading = f"{label} · качество при фиксированных порогах"
        fig.suptitle(heading, fontsize=14)
        atlas.save(fig, f"threshold_{form}", section, heading, plot_data,
                   "Точки рассчитаны на всех ID. Порог 0,50 фиксирован на общей шкале, квоты используют сортировку по ID при равенстве.")
        final = matrices.loc[matrices.scope.eq("all") & matrices.model.eq(series[-1])].copy()
        fig, axes = plt.subplots(2, 2, figsize=(8.5, 6), layout="constrained")
        for axis, (policy, name) in zip(axes.flat, policies.items(), strict=True):
            values = final.loc[final.policy.eq(policy)].pivot(index="actual", columns="predicted", values="count")
            sns.heatmap(values, annot=True, fmt="g", cmap="Blues", ax=axis, cbar=False,
                        vmin=0, vmax=final["count"].max())
            axis.set(xlabel="Решение", ylabel="Фактический исход", title=name)
        heading = f"{label} · матрицы при четырёх повторах"
        fig.suptitle(heading, fontsize=14)
        atlas.save(fig, f"matrix_{form}", section, heading, final,
                   "Четыре порога на общих ID. Ячейки показывают число карт, шкала цвета одинакова в пределах рисунка.")

    section = "Квота и сегменты"
    subset = ties.loc[ties.scope.eq("all") & ties.model.isin({FINAL, "mean1", *CONTROLS,
                                                             *[f"{name}_k4" for name in FORM_NAMES]})].copy()
    subset["Метод"] = subset.model.map(names)
    graph = subset.melt(id_vars=["Метод", "model", "n", "events", "ties_at_cutoff"],
                        value_vars=["expected_capture", "lexical_capture"], var_name="policy", value_name="capture")
    graph["Правило"] = graph.policy.map({"expected_capture": "Равномерно внутри равных баллов",
                                          "lexical_capture": "Детерминированно по ID"})

    def tie_plot(axis):
        sns.barplot(data=graph, y="Метод", x="capture", hue="Правило", ax=axis)
        axis.set(xlabel="Доля пойманных дефолтов", ylabel=None)
        axis.legend(fontsize=8, loc="best")

    save(atlas, "top10_ties", section, "Доля пойманных дефолтов в верхней квоте 10%", subset,
         "Сопоставлены фиксированный порядок ID и ожидаемый результат при равномерном выборе внутри равенств.",
         tie_plot, (11, 6))
    segment = segments.loc[segments.model.isin({FINAL, "mean1", "expert", "boosting_full", "logistic_full"})].copy()
    segment["Метод"] = segment.model.map(names)
    segment["Срез"] = segment.apply(lambda row: f"{row['slice']} · n={row.n}", axis=1)
    for metric, label in (("auc", "ROC-AUC"), ("ap", "AP")):

        def segment_plot(axis):
            sns.barplot(data=segment, x="Срез", y=metric, hue="Метод", ax=axis)
            axis.set(ylabel=label, xlabel=None)
            axis.legend(fontsize=8, loc="best")

        save(atlas, f"pay0_{metric}", section, f"{label} по текущей просрочке", segment,
             "Описательные оценки на PAY_0≤0 и PAY_0>0. Для среза с одним классом метрика пуста.",
             segment_plot, (11, 5))


def probability_charts(atlas, store):
    section = "Прямые вероятности"
    bins = pd.read_csv(store / "calibration_bins.csv")
    quality = pd.read_csv(store / "probability_quality.csv")
    prefixes = [f"probability_k{k}" for k in REPEAT]
    plotted = bins.loc[bins.model.isin(prefixes) & bins.n.gt(0)].copy()

    def reliability(axis):
        axis.plot([0, 1], [0, 1], "--", color="#777", lw=1)
        for color, (model, rows) in zip(COLORS, plotted.groupby("model")):
            axis.plot(rows.mean_forecast, rows.observed_rate, "o-", color=color,
                      label=f"Первые {model[-1]} повтора", markersize=4)
        axis.set(xlabel="Средний прогноз в интервале", ylabel="Наблюдаемая доля дефолтов",
                 xlim=(0, 1), ylim=(0, 1))
        axis.legend(fontsize=8, loc="best")

    save(atlas, "calibration_valid_prob", section, "Надёжность прямых вероятностей", plotted,
         "В каждом интервале берутся только валидные вероятностные ответы. Численности по интервалам указаны в CSV.",
         reliability)
    stats = quality.loc[quality.model.isin(prefixes)].copy()
    stats["k"] = stats.model.str[-1].astype(int)
    fig, axes = plt.subplots(1, 2, layout="constrained", figsize=(10.5, 4))
    for axis, (field, label) in zip(axes, (("brier", "Brier score"), ("log_loss", "Log loss")), strict=True):
        axis.plot(stats.k, stats[field], "o-", color="#337d91")
        axis.set(title=label, xlabel="Первые k повторов", xticks=REPEAT)
    heading = "Ошибки прямых вероятностей и число повторов"
    fig.suptitle(heading, fontsize=14)
    atlas.save(fig, "proper_scores", section, heading, stats,
               "Средние вероятности рассчитаны из валидных ответов. У каждого k своя покрытая подвыборка.")


def build(store, observations, output, released=False):
    x = pd.read_csv(observations, usecols=["id"], dtype={"id": str})
    if len(x) != 1000 or x.id.isna().any() or not x.id.is_unique:
        raise ValueError("Expected the 1,000 registered IDs")
    attempts = attempt_table(store / "responses.jsonl", x.id)
    atlas = Atlas(output)
    sns.set_theme(style="whitegrid", font="DejaVu Sans")
    stability_charts(atlas, attempts)
    operational(atlas, attempts)
    measures = None
    if released:
        prefixes, names = specifications()
        paired_scores = pd.read_csv(store / "paired_scores.csv", dtype={"id": str})
        if not paired_scores.id.is_unique or set(paired_scores.id) != set(x.id) or set(paired_scores.y) != {0, 1}:
            raise ValueError("Released cohort IDs or outcomes differ")
        source = pd.read_csv(store / "metrics.csv")
        required = {f"mean{k}" for k in REPEAT} | {"expert", "boosting_full", "logistic_full"}
        if not required.issubset(set(source.loc[source.scope.eq("all"), "model"])):
            raise ValueError("Missing whole-cohort metrics")
        scopes = {"all": "Все карты", "all16_valid": "Все 16 валидны"}
        measures = source.loc[source.scope.isin(scopes)].assign(scope=lambda f: f.scope.map(scopes))
        curves = pd.read_csv(store / "curves.csv")
        curves = curves.loc[curves.scope.isin(scopes)].assign(scope=lambda f: f.scope.map(scopes))
        curves["curve"] = curves.curve.str.upper()
        # Display the final mean alongside selected fixed controls and the four k=4 components.
        discrimination_charts(atlas, measures, curves, prefixes, names)
        paired = pd.read_csv(store / "paired.csv")
        cost_and_effects(atlas, attempts, measures, prefixes, paired, names)
        classification_charts(atlas, store, names)
        probability_charts(atlas, store)
        reader_figures(atlas, paired_scores, curves, measures, names)
    atlas.catalog()
    index(atlas, attempts, measures)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--released", action="store_true", help="Render quality only after signed outcome release")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.released:
        from research.taiwan_multi.custody import verify
        verify()
    output = args.out or (OUT if args.released else OUT.with_name("multi_blind"))
    build(STORE, Path("data/taiwan/multi/x.csv"), output, args.released)


if __name__ == "__main__":
    main()
