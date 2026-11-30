"""Build the Taiwan LLM atlas from label-blind predictions and the attempt ledger."""

import argparse
import re
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.ticker import PercentFormatter

from research.llm import read_events, read_jsonl

from .features import FEATURE_GROUPS
from .llm import loads
from .llm_ollama import LEDGER


ROOT = LEDGER.parents[1] / "atlas" / "llm"
STATUSES = {
    "scored": "Числовой балл", "abstain": "Воздержание", "invalid_response": "Невалидный ответ",
    "timeout": "Таймаут", "transport_error": "Ошибка транспорта", "provider_refusal": "Отказ провайдера",
    "input_missing": "Недостаточно данных", "budget_exhausted": "Лимит исчерпан",
    "reserved": "Нет ответа после резерва", "unattempted": "Без попытки",
    "interrupted": "Результат утрачен при остановке", "unavailable_after_interruption": "Результат утрачен при остановке",
}
COLORS = sns.color_palette("colorblind", 8)


def display(name):
    root, _, form = name.rpartition("/")
    if not root:
        return name
    names = {
        "gemma3:4b": "Gemma 3", "gemma4:e4b": "Gemma 4",
        "openai/gpt-4.1-mini": "GPT-4.1 Mini", "google/gemini-3.1-flash-lite": "Gemini 3.1 Flash Lite",
        "ensemble": "Ансамбль",
    }
    return f"{names.get(root, root.rsplit('/', 1)[-1])} · {'Текст' if form == 'text' else form.upper()}"


class Atlas:
    def __init__(self, section):
        if not re.fullmatch(r"[a-z0-9_-]+", section):
            raise ValueError("Invalid cohort name for atlas output")
        self.section = section
        self.directory = ROOT / section
        self.directory.mkdir(parents=True, exist_ok=True)
        self.catalog = []

    def save(self, stem, title, description, figure, data):
        figure.suptitle(title, x=0.07, y=0.975, ha="left", fontsize=17, fontweight="bold")
        figure.text(0.07, 0.925, description, va="top", fontsize=9, color="#536474")
        figure.tight_layout(rect=(0.035, 0.04, 0.98, 0.88))
        figure.savefig(self.directory / f"{stem}.png", dpi=170, facecolor="white", bbox_inches="tight")
        plt.close(figure)
        data.to_csv(self.directory / f"{stem}.csv", index=False, encoding="utf-8-sig")
        self.catalog.append({
            "section": self.section, "title": title, "file": f"{self.section}/{stem}.png",
            "data": f"{self.section}/{stem}.csv", "description": description,
        })

    def finish(self):
        path = ROOT / "catalog.csv"
        new = pd.DataFrame(self.catalog)
        if path.exists():
            old = pd.read_csv(path, encoding="utf-8-sig")
            new = pd.concat([old.loc[old.section.ne(self.section)], new], ignore_index=True)
        new.to_csv(path, index=False, encoding="utf-8-sig")
        return len(self.catalog)


def chart(figsize=(10.8, 6.0)):
    return plt.subplots(figsize=figsize)


def mark_empty(ax, message="Нет пар наблюдений"):
    ax.text(0.5, 0.5, message, transform=ax.transAxes, ha="center", color="#6b7280")


def frame_inputs(rows, events):
    ids = pd.Index([row["observation_id"] for row in rows], name="observation_id")
    if not ids.is_unique:
        raise ValueError("Predictions contain repeated IDs")
    scores = pd.DataFrame.from_records([row["components"] for row in rows], index=ids).astype(float)
    status = pd.DataFrame.from_records([row["statuses"] for row in rows], index=ids).reindex(columns=scores.columns)
    forms = ("json", "text")
    ensemble = pd.DataFrame.from_records([
        {form: row[form]["mean_valid"] for form in forms} for row in rows
    ], index=ids).astype(float)
    expert = pd.Series([row["expert"] for row in rows], index=ids)
    selected = set(ids)
    attempts, terminal, reserved = [], [], []
    for event in events:
        if event["observation_id"] not in selected or event["variant"] not in scores:
            continue
        attempts.append(event)
        if event["counted"]:
            reserved.append(event)
        elif event["status"] not in {"input_missing", "budget_exhausted"}:
            terminal.append(event)
    return scores, status, ensemble, expert, pd.DataFrame(terminal), pd.DataFrame(reserved), attempts


def percent(ax, which="y"):
    (ax.yaxis if which == "y" else ax.xaxis).set_major_formatter(PercentFormatter(1))


def coverage_charts(atlas, status, scores, ensemble, attempts):
    n = len(scores)
    data = pd.DataFrame({
        "variant": scores.columns, "label": [display(name) for name in scores],
        "schema_valid": [status[name].isin(["scored", "abstain"]).mean() for name in scores],
        "score_valid": scores.notna().mean().to_numpy(), "cohort_n": n,
    })
    fig, ax = chart()
    data.set_index("label")[["schema_valid", "score_valid"]].rename(columns={
        "schema_valid": "Валидная структура", "score_valid": "Числовой балл",
    }).plot.barh(ax=ax, color=COLORS[:2], width=0.65)
    percent(ax, "x")
    ax.set(xlim=(0, 1.03), ylabel="", xlabel="Доля всех заявок")
    ax.legend(loc="lower right")
    atlas.save("01_coverage", "Техническое и содержательное покрытие",
               "Валидное воздержание входит в техническое покрытие и не даёт числового балла.", fig, data)

    grid = []
    for form in ensemble:
        a, b = [name for name in scores if name.endswith("/" + form)]
        left, right = scores[a].notna(), scores[b].notna()
        for caption, mask in (
            ("Обе модели", left & right), (f"Только {display(a).split(' · ')[0]}", left & ~right),
            (f"Только {display(b).split(' · ')[0]}", right & ~left), ("Ни одной", ~left & ~right),
        ):
            grid.append({"format": form.upper(), "intersection": caption, "n": int(mask.sum()), "share": mask.mean()})
    grid = pd.DataFrame(grid)
    fig, ax = chart()
    grid.pivot(index="format", columns="intersection", values="share").plot.bar(
        ax=ax, stacked=True, rot=0, color=COLORS[:4], width=0.55,
    )
    percent(ax)
    ax.set(xlabel="", ylabel="Доля заявок", ylim=(0, 1))
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2)
    atlas.save("02_quorum_intersections", "Как пересекаются доступные баллы моделей",
               "Кворум два образует сегмент «Обе модели». Отдельно показаны односторонние баллы.", fig, grid)

    data = (
        status.melt(var_name="variant", value_name="status")
        .groupby(["variant", "status"]).size().rename("n").reset_index()
    )
    data["label"] = data.variant.map(display)
    data["status_ru"] = data.status.map(lambda item: STATUSES.get(item, item))
    fig, ax = chart()
    failures = data.loc[data.status.ne("scored")]
    if len(failures):
        failures.pivot(index="label", columns="status_ru", values="n").fillna(0).plot.barh(
            ax=ax, stacked=True, color=COLORS[:len(failures.status.unique())],
        )
        ax.set(xlabel="Число заявок", ylabel="")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2)
    else:
        mark_empty(ax, "Каждый вариант выдал числовой балл для всех заявок")
        ax.set_axis_off()
    atlas.save("03_outcomes", "Статусы, не давшие числового балла",
               "Причины показаны по финальному статусу каждого компонента.", fig, data)

    rows = []
    for form in ensemble:
        members = scores[[name for name in scores if name.endswith("/" + form)]]
        rows.extend({"format": form.upper(), "policy": policy, "share": value, "n": n} for policy, value in (
            ("Два участника", ensemble[form].notna().mean()),
            ("Хотя бы один участник", members.notna().any(axis=1).mean()),
            ("С экспертной заменой", 1.0),
        ))
    data = pd.DataFrame(rows)
    fig, ax = chart()
    data.pivot(index="policy", columns="format", values="share").plot.barh(ax=ax, color=COLORS[:2])
    percent(ax, "x")
    ax.set(xlabel="Доля заявок с доступным выходом", ylabel="", xlim=(0, 1.03))
    atlas.save("04_policy_coverage", "Покрытие при разных правилах агрегации",
               "Экспертная замена заполняет пропуски ансамбля. Она не прибавляет измеренной информации LLM.", fig, data)

    raw_reasons = Counter(
        (event["variant"], event.get("reason") or (event.get("response") or {}).get("reason") or event["status"])
        for event in attempts if not event["counted"] and event["status"] != "scored"
    )
    reasons = pd.DataFrame(
        [{"variant": variant, "reason": reason, "n": count} for (variant, reason), count in raw_reasons.items()],
        columns=["variant", "reason", "n"],
    )
    fig, ax = chart()
    if len(reasons):
        reasons["label"] = reasons.variant.map(display)
        reason_names = {**STATUSES, "insufficient_feature_blocks": "Недостаточно финансовых блоков",
                        "insufficient_evidence": "Модель сочла факты недостаточными",
                        "terminal_result_unavailable_after_restart": "Результат утрачен при остановке"}
        reasons["reason_ru"] = reasons.reason.map(lambda key: reason_names.get(key, key))
        reasons.pivot(index="label", columns="reason_ru", values="n").fillna(0).plot.barh(
            ax=ax, stacked=True, color=COLORS[:len(reasons.reason.unique())],
        )
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2)
        ax.set(xlabel="Число терминальных событий", ylabel="")
    else:
        mark_empty(ax, "В журнале нет терминальных событий с причиной отказа")
        ax.set_axis_off()
    atlas.save("05_failure_reasons", "Коды причин пропуска и отказа",
               "Измеряются явные диагностические коды. Свободный текст модели в журнале не хранится.", fig, reasons)


def data_density(atlas, stem, title, description, pairs):
    plots = len(pairs)
    fig, axes = plt.subplots(1, plots, figsize=(5.65 * plots, 5.85), squeeze=False)
    blocks = []
    for ax, (caption, left, right, x, y) in zip(axes[0], pairs, strict=True):
        data = pd.concat([left.rename("left"), right.rename("right")], axis=1).dropna()
        blocks.append(data.assign(panel=caption).reset_index(drop=True))
        if len(data):
            dots = ax.hexbin(data.left * 100, data.right * 100, gridsize=16, extent=(0, 100, 0, 100),
                             mincnt=1, cmap="Blues", linewidths=0.5)
            fig.colorbar(dots, ax=ax, label="Наблюдения")
        else:
            mark_empty(ax)
        ax.axline((0, 0), (100, 100), color="#7b8794", alpha=0.7, linestyle="--", linewidth=1)
        ax.set(xlim=(0, 100), ylim=(0, 100), xlabel=x, ylabel=y, title=f"{caption} · пары {len(data)}")
        ax.set_aspect("equal", adjustable="box")
    atlas.save(stem, title, description, fig, pd.concat(blocks, ignore_index=True))


def score_charts(atlas, scores, ensemble, expert):
    score_matrix = pd.concat([scores, ensemble.rename(columns=lambda name: f"ensemble/{name}")], axis=1)
    long = score_matrix.melt(var_name="variant", value_name="score").dropna()
    long["label"] = long.variant.map(display)
    long["score_points"] = long.score * 100
    fig, ax = chart()
    if len(long):
        sns.ecdfplot(data=long, x="score_points", hue="label", ax=ax, palette="colorblind", linewidth=2)
    else:
        mark_empty(ax)
    percent(ax)
    ax.set(xlim=(0, 100), xlabel="Порядковая оценка риска, баллы",
           ylabel="Доля наблюдений с баллом не выше порога")
    atlas.save("06_score_ecdf", "Распределения рисковых баллов",
               "Баллы задают порядок риска. Резкие ступени показывают концентрацию одинаковых значений.", fig, long)

    counts = long.groupby(["variant", "score_points"]).size().rename("n").reset_index()
    counts["label"] = counts.variant.map(display)
    counts["share"] = counts.n / counts.groupby("variant").n.transform("sum")
    counts["mass_rank"] = counts.groupby("variant").n.rank(method="first", ascending=False).astype(int)
    counts = counts.sort_values(["variant", "mass_rank"])
    counts["cum_mass"] = counts.groupby("variant").share.cumsum()
    fig, ax = chart()
    if len(counts):
        sns.lineplot(data=counts, x="mass_rank", y="cum_mass", hue="label", ax=ax, palette="colorblind", linewidth=2)
    else:
        mark_empty(ax)
    percent(ax)
    ax.set(xlabel="Число наиболее частых значений балла", ylabel="Накопленная доля ответов")
    atlas.save("07_score_mass", "Концентрация баллов в популярных значениях",
               "Для каждого ряда уникальные значения отсортированы от наиболее частого к редкому.", fig, counts)

    models = list(dict.fromkeys(name.rsplit("/", 1)[0] for name in scores))
    data_density(atlas, "08_format_density", "Согласование JSON и текста внутри моделей",
                 "Каждый шестиугольник содержит парные валидные баллы одной модели на одних заявках.", [
        (display(f"{model}/json").split(" · ")[0], scores[f"{model}/json"], scores[f"{model}/text"], "JSON", "Текст")
        for model in models
    ])
    data_density(atlas, "09_model_density", "Согласование моделей внутри каждого формата",
                 "Счёт в шестиугольниках показывает плотность пар валидных ответов.", [
        (form.upper(), scores[f"{models[0]}/{form}"], scores[f"{models[1]}/{form}"],
         display(f"{models[0]}/{form}").split(" · ")[0], display(f"{models[1]}/{form}").split(" · ")[0])
        for form in ensemble
    ])
    data_density(atlas, "10_expert_density", "Ответы ансамбля и экспертный балл",
                 "В ячейки вошли только заявки с кворумом. Экспертные замены здесь не используются.", [
        (form.upper(), expert, ensemble[form], "Экспертный балл", "Баллы ансамбля") for form in ensemble
    ])

    gap = []
    for form in ensemble:
        a, b = [name for name in scores if name.endswith("/" + form)]
        gap.append(scores[a].sub(scores[b]).abs().mul(100).dropna().rename("gap").to_frame().assign(format=form.upper()))
    gap = pd.concat(gap).reset_index(drop=True)
    fig, ax = chart()
    if len(gap):
        sns.ecdfplot(data=gap, x="gap", hue="format", palette="colorblind", ax=ax, linewidth=2)
    else:
        mark_empty(ax)
    percent(ax)
    ax.set(xlabel="Абсолютная разница баллов двух моделей", ylabel="Доля доступных пар")
    atlas.save("11_model_spread", "Размах оценок между участниками ансамбля",
               "Меньший размах соответствует более близким ответам на одной заявке.", fig, gap)

    delta = pd.concat([
        scores[f"{model}/text"].sub(scores[f"{model}/json"]).mul(100).dropna().rename("delta").to_frame()
        .assign(model=display(f"{model}/json").split(" · ")[0]) for model in models
    ]).reset_index(drop=True)
    fig, ax = chart()
    if len(delta):
        sns.histplot(data=delta, x="delta", hue="model", binwidth=5, stat="probability", common_norm=False,
                     multiple="layer", element="step", ax=ax, palette="colorblind", alpha=0.38)
    else:
        mark_empty(ax)
    ax.axvline(0, color="#64748b", linestyle="--")
    percent(ax)
    ax.set(xlabel="Баллы текста минус баллы JSON", ylabel="Доля доступных пар")
    atlas.save("12_format_shift", "Направление изменения при переходе к тексту",
               "Сдвиг вычислен внутри каждой модели на одних и тех же входных фактах.", fig, delta)

    for method, caption in (("spearman", "Спирмена"), ("kendall", "Кендалла")):
        corr = score_matrix.corr(method=method)
        fig, ax = chart((10.8, 7.3))
        shown = corr.rename(index=display, columns=display)
        if shown.notna().any().any():
            sns.heatmap(shown, vmin=-1, vmax=1, center=0, cmap="vlag", annot=True, fmt=".2f", square=True,
                        linewidths=0.4, cbar_kws={"label": "Ранговая корреляция"}, ax=ax)
            ax.tick_params(axis="x", labelrotation=26)
        else:
            mark_empty(ax)
            ax.set_axis_off()
        paired = score_matrix.notna().astype(int).T.dot(score_matrix.notna().astype(int))
        data = pd.DataFrame([{"left": a, "right": b, "correlation": corr.loc[a, b], "paired_n": int(paired.loc[a, b])}
                             for a in corr for b in corr])
        atlas.save(f"13_{method}", f"Ранговое согласие {caption}",
                   "Каждая ячейка считается только по ID с двумя числовыми баллами.", fig, data)

    overlaps = []
    requested_pairs = [
        (f"{models[0]}/json", f"{models[0]}/text"), (f"{models[1]}/json", f"{models[1]}/text"),
        (f"{models[0]}/json", f"{models[1]}/json"), ("ensemble/json", "ensemble/text"),
    ]
    for a, b in requested_pairs:
        pair = score_matrix[[a, b]].dropna().sort_index()
        if pair.empty:
            continue
        for quota in (0.05, 0.10, 0.20, 0.30):
            k = max(1, round(quota * len(pair)))
            left = set(pair.sort_values(a, ascending=False, kind="stable").head(k).index)
            right = set(pair.sort_values(b, ascending=False, kind="stable").head(k).index)
            overlaps.append({"pair": f"{display(a)} ↔ {display(b)}", "quota": quota, "k": k,
                             "paired_n": len(pair), "overlap": len(left & right) / k})
    data = pd.DataFrame(overlaps, columns=["pair", "quota", "k", "paired_n", "overlap"])
    fig, ax = chart()
    if len(data):
        sns.lineplot(data=data, x="quota", y="overlap", hue="pair", marker="o", palette="colorblind", ax=ax)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.19), ncol=2)
    else:
        mark_empty(ax)
    percent(ax)
    percent(ax, "x")
    ax.set(xlabel="Доля верхних позиций", ylabel="Доля общих заявок в top-k", ylim=(-0.03, 1.04))
    atlas.save("14_topk_overlap", "Совпадение в верхней части рейтинга",
               "При равных баллах действует стабильный порядок псевдо-ID. Размер каждого списка указан в CSV.", fig, data)


def factor_charts(atlas, attempts, scores):
    family = {factor: group for group, factors in FEATURE_GROUPS.items() for factor in factors}
    names = {
        "delinquency": "Просрочка", "utilization": "Утилизация", "repayment": "Погашение",
        "trailing_reference": "Сдвиг к истории", "raw": "Исходное поле",
    }
    counts = Counter(
        (event["variant"], factor)
        for event in attempts if event["status"] == "scored"
        for factor in event["response"]["factors"]
    )
    rows = [{"variant": variant, "factor": factor, "n": count, "label": display(variant),
             "family": names[family.get(factor, "raw")]} for (variant, factor), count in counts.items()]
    data = pd.DataFrame(rows, columns=["variant", "factor", "n", "label", "family"])
    fig, ax = chart((11.3, 7.2))
    if len(data):
        rank = data.groupby("factor").n.sum().nlargest(16).index
        top = data.pivot(index="factor", columns="label", values="n").reindex(rank).fillna(0)
        sns.heatmap(top, annot=True, fmt=".0f", cmap="Blues", linewidths=0.4,
                    cbar_kws={"label": "Число упоминаний"}, ax=ax)
        ax.tick_params(axis="x", labelrotation=18)
        ax.set(xlabel="", ylabel="")
    else:
        mark_empty(ax, "В ответах нет валидированных кодов факторов")
        ax.set_axis_off()
    atlas.save("15_stated_factors", "Что модели чаще всего указывали в ответах",
               "Показаны 16 наиболее частых кодов. Код отражает заявленное использование признака.", fig, data)

    families = data.groupby(["variant", "label", "family"]).n.sum().reset_index()
    families["total_mentions"] = families.groupby("variant").n.transform("sum")
    families["share_mentions"] = families.n / families.total_mentions
    families["score_n"] = families.variant.map(scores.notna().sum())
    fig, ax = chart()
    if len(families):
        families.pivot(index="label", columns="family", values="share_mentions").fillna(0).plot.barh(
            ax=ax, stacked=True, color=COLORS[:len(families.family.unique())],
        )
        percent(ax, "x")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=3)
        ax.set(xlabel="Доля всех заявленных кодов варианта", ylabel="")
    else:
        mark_empty(ax, "В ответах нет валидированных кодов факторов")
        ax.set_axis_off()
    atlas.save("16_factor_families", "Финансовые темы в указанных кодах факторов",
               "Одно обращение может дать несколько кодов. Доли считаются среди упоминаний.", fig, families)


def operational(atlas, terminal, reserved, scores):
    if terminal.empty:
        return
    data = terminal.copy()
    data["label"] = data.variant.map(display)
    for column in ("latency_ms", "prompt_tokens", "output_tokens", "cost_rub", "prompt_ns", "output_ns", "load_ns"):
        data[column] = pd.to_numeric(
            data[column] if column in data else pd.Series(index=data.index, dtype=float), errors="coerce"
        )
    data["latency_s"] = data.latency_ms / 1000
    for stem, column, title, xlabel in (
        ("17_latency_ecdf", "latency_s", "Распределение задержки ответов", "Время обращения, с"),
        ("18_prompt_tokens", "prompt_tokens", "Объём входа в токенах", "Входные токены"),
        ("19_output_tokens", "output_tokens", "Длина сгенерированного ответа", "Выходные токены"),
    ):
        subset = data.loc[:, ["variant", "label", column]].dropna()
        fig, ax = chart()
        if len(subset):
            sns.ecdfplot(data=subset, x=column, hue="label", ax=ax, palette="colorblind", linewidth=2)
        else:
            mark_empty(ax, "В журнале нет измерений")
        percent(ax)
        ax.set(xlabel=xlabel, ylabel="Доля известных измерений не выше порога")
        atlas.save(stem, title, "Сравниваются все терминальные обращения с измеренным значением.", fig, subset)

    quantiles = data.groupby("label").latency_s.quantile([0.50, 0.90, 0.95, 0.99]).rename("seconds").reset_index()
    quantiles["percentile"] = quantiles.level_1.map({0.50: "p50", 0.90: "p90", 0.95: "p95", 0.99: "p99"})
    quantiles["known_n"] = quantiles.label.map(data.groupby("label").latency_s.count())
    fig, ax = chart()
    shown = quantiles.pivot(index="label", columns="percentile", values="seconds")
    if shown.notna().any().any():
        shown.plot.barh(ax=ax, color=COLORS[:4], width=0.72)
        ax.set(xlabel="Время обращения, с", ylabel="")
        ax.legend(loc="lower right")
    else:
        mark_empty(ax, "В журнале нет измерений")
        ax.set_axis_off()
    atlas.save("20_latency_tails", "Медиана и хвостовые задержки",
               "Высокий p99 показывает редкие медленные обращения. Завершившиеся ошибки также учитываются.", fig, quantiles)

    reserve_count = reserved.variant.value_counts() if len(reserved) else pd.Series(dtype=int)
    money = data.groupby("variant").cost_rub.agg(
        exact_cost="count", known_rub=lambda values: values.sum(min_count=1),
    )
    money["attempts"] = reserve_count
    money["valid"] = scores.notna().sum()
    money["unsettled"] = money.attempts - money.exact_cost
    money["rub_per_attempt"] = money.known_rub / money.attempts.replace(0, np.nan)
    money["rub_per_valid"] = money.known_rub / money.valid.replace(0, np.nan)
    money = money.reset_index().assign(label=lambda table: table.variant.map(display))
    fig, ax = chart()
    shown = money.set_index("label")[["rub_per_attempt", "rub_per_valid"]].rename(columns={
        "rub_per_attempt": "На попытку", "rub_per_valid": "На числовой ответ",
    })
    if shown.notna().any().any() and shown.to_numpy(np.float64, na_value=0).max() > 0:
        shown.plot.barh(ax=ax, color=COLORS[:2])
        ax.set(xlabel="Подтверждённые рубли на единицу", ylabel="")
    else:
        confirmed = money.known_rub.notna().any()
        mark_empty(ax, "Подтверждённая стоимость локальных обращений составляет 0 ₽" if confirmed
                   else "В журнале нет подтверждённых списаний")
        ax.set_axis_off()
    atlas.save("21_unit_cost", "Подтверждённая стоимость попытки и валидного балла",
               "Оба показателя используют сумму подтверждённых списаний. Незакрытые суммы учтены в CSV.", fig, money)

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 6.0))
    paired = data[["label", "variant", "prompt_tokens", "output_tokens", "latency_s"]]
    for ax, column, caption in zip(axes, ("prompt_tokens", "output_tokens"), ("Вход", "Выход"), strict=True):
        subset = paired.loc[:, [column, "latency_s"]].dropna()
        if len(subset):
            density = ax.hexbin(subset[column], subset.latency_s, gridsize=18, mincnt=1, cmap="Blues")
            fig.colorbar(density, ax=ax, label="Обращения")
        else:
            mark_empty(ax, "В журнале нет пар измерений")
        ax.set(title=caption, xlabel="Токены", ylabel="Задержка, с")
    atlas.save("22_tokens_latency", "Связь объёма запроса и задержки",
               "График объединяет модели и форматы. Цвет показывает число обращений в интервале.", fig, paired)

    paid = data.loc[data.cost_rub.gt(0), ["variant", "label", "prompt_tokens", "output_tokens", "cost_rub"]].copy()
    if len(paid):
        paid["total_tokens"] = paid.prompt_tokens + paid.output_tokens
        fig, ax = chart()
        observed = paid.dropna(subset=["total_tokens"])
        if len(observed):
            sns.scatterplot(data=observed, x="total_tokens", y="cost_rub", hue="label", ax=ax,
                            palette="colorblind", alpha=0.5, s=22, linewidth=0)
        else:
            mark_empty(ax, "Нет подтверждённых пар токенов и стоимости")
        ax.set(xlabel="Входные и выходные токены", ylabel="Подтверждённая стоимость, ₽")
        atlas.save("25_cost_token_volume", "Стоимость ответа при разном объёме токенов",
                   "Тарификация входа и выхода различается. В отчёт вошли подтверждённые положительные списания.", fig, paid)

    timings = data.loc[:, ["variant", "label", "latency_s", "prompt_ns", "output_ns", "load_ns"]].copy()
    if timings[["prompt_ns", "output_ns", "load_ns"]].notna().any().any():
        components = {"prompt_ns": "Чтение входа", "output_ns": "Генерация", "load_ns": "Загрузка модели"}
        times = timings.melt(id_vars=["variant", "label"], value_vars=list(components), var_name="phase", value_name="ns")
        times["seconds"] = times.ns / 1e9
        times["phase_ru"] = times.phase.map(components)
        averages = times.groupby(["label", "phase_ru"]).seconds.mean().unstack()
        fig, ax = chart()
        averages.plot.barh(ax=ax, stacked=True, color=COLORS[:len(components)])
        ax.set(xlabel="Среднее измеренное время фазы, с", ylabel="")
        atlas.save("23_runtime_phases", "Время чтения входа, генерации и загрузки",
                   "Фазы измерены движком Ollama. Клиентская очередь и накладные расходы показаны в задержке.", fig, times)

    if "utc" in data and pd.to_datetime(data.utc, utc=True, errors="coerce").notna().any():
        timestamps = pd.to_datetime(data.utc, utc=True, errors="coerce")
        timeline = data[["variant", "label", "status"]].assign(minute=((timestamps - timestamps.min()).dt.total_seconds() / 60))
        timeline = timeline.dropna(subset=["minute"]).sort_values("minute")
        timeline["cumulative"] = timeline.groupby("label").cumcount() + 1
        fig, ax = chart()
        sns.lineplot(data=timeline, x="minute", y="cumulative", hue="label", ax=ax, palette="colorblind")
        ax.set(xlabel="Минуты с первого обращения", ylabel="Число терминальных обращений")
        atlas.save("24_run_timeline", "Нарастание выполненных обращений по времени",
                   "Ось времени основана на сохранённых отметках запуска. Локальные модели выполнялись группами.", fig, timeline)
        if len(paid):
            burn = pd.concat([paid[["variant", "label", "cost_rub"]], timeline["minute"]], axis=1, join="inner")
            burn = burn.sort_values("minute")
            burn["cumulative_rub"] = burn.groupby("label").cost_rub.cumsum()
            fig, ax = chart()
            sns.lineplot(data=burn, x="minute", y="cumulative_rub", hue="label", ax=ax, palette="colorblind")
            ax.set(xlabel="Минуты с первого обращения", ylabel="Накопленные подтверждённые рубли")
            atlas.save("26_cost_timeline", "Накопление подтверждённых расходов",
                       "Линии накопления показывают списания по участнику и формату.", fig, burn)


def rejection_details(atlas, attempts):
    invalid = [event for event in attempts if event.get("invalid_output") and event["status"] == "invalid_response"]
    if not invalid:
        return
    expected = {"status", "risk_score", "factors", "reason"}
    schema_rows = []
    for event in invalid:
        diagnosis = {
            "variant": event["variant"], "label": display(event["variant"]),
            "status_type": "Нет объекта JSON", "missing_expected": "", "extra_fields": 0,
            "has_valid_integer_score": False, "reason_is_null": False,
        }
        try:
            answer = loads(event["invalid_output"])
        except ValueError:
            answer = None
        if isinstance(answer, dict):
            status_type = {str: "Строка", int: "Целое число", bool: "Логический тип", float: "Вещественное число",
                           list: "Массив", dict: "Объект", type(None): "Null"}
            risk = answer.get("risk_score")
            diagnosis.update(
                status_type=status_type.get(type(answer["status"]), "Иной тип") if "status" in answer else "Поле отсутствует",
                missing_expected=" | ".join(sorted(expected - answer.keys())),
                extra_fields=len(answer.keys() - expected),
                has_valid_integer_score=type(risk) is int and 0 <= risk <= 100,
                reason_is_null="reason" in answer and answer["reason"] is None,
            )
        schema_rows.append(diagnosis)
    detail = pd.DataFrame(schema_rows)
    status_types = detail.groupby(["variant", "label", "status_type"]).size().rename("n").reset_index()
    fig, ax = chart()
    status_types.pivot(index="label", columns="status_type", values="n").fillna(0).plot.barh(
        ax=ax, stacked=True, color=COLORS[:len(status_types.status_type.unique())],
    )
    ax.set(xlabel="Число невалидных ответов", ylabel="")
    ax.legend(loc="lower right", title="")
    atlas.save("27_invalid_status_type", "Тип поля статуса в невалидных ответах",
               "Валидный статус должен быть строкой «scored». Здесь проверяются сохранённые невалидные ответы.", fig, status_types)

    shape = detail.groupby(["variant", "label", "missing_expected", "extra_fields"]).size().rename("n").reset_index()
    shape["pattern"] = shape.apply(
        lambda row: f"Нет поля {row.missing_expected or '—'} / лишних {row.extra_fields}", axis=1,
    )
    fig, ax = chart()
    shape.pivot(index="label", columns="pattern", values="n").fillna(0).plot.barh(
        ax=ax, stacked=True, color=COLORS[:len(shape.pattern.unique())],
    )
    ax.set(xlabel="Число невалидных ответов", ylabel="")
    ax.legend(loc="lower right", title="")
    atlas.save("28_invalid_field_shape", "Пропущенные и лишние поля ответа",
               "Имена непредусмотренных полей и свободное содержимое ответа не экспортируются.", fig, shape)

    scored = detail.groupby(["variant", "label"]).agg(
        invalid=("has_valid_integer_score", "size"), valid_integer=("has_valid_integer_score", "sum"),
    ).reset_index()
    scored["no_valid_integer"] = scored.invalid - scored.valid_integer
    fig, ax = chart()
    scored.set_index("label")[["valid_integer", "no_valid_integer"]].rename(columns={
        "valid_integer": "Балл был допустимым целым числом", "no_valid_integer": "Числовой балл непригоден",
    }).plot.barh(ax=ax, stacked=True, color=COLORS[:2])
    ax.set(xlabel="Число невалидных ответов", ylabel="")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2)
    atlas.save("29_invalid_ordinal_score", "Сколько невалидных ответов содержали числовой балл",
               "Проверка не восстанавливает основной прогноз. Сравнение по смягчённому контракту остаётся разведочным.", fig, scored)


def pilot_comparison():
    atlas = Atlas("pilot_comparison")
    values, states, quorums = [], [], []
    for version in ("v2", "v3"):
        rows = list(read_jsonl(LEDGER.parent / f"smoke_{version}_predictions.jsonl"))
        for variant in rows[0]["components"]:
            terminal = pd.Series([row["statuses"][variant] for row in rows])
            values.extend([
                {"version": version, "variant": variant, "label": display(variant), "metric": metric,
                 "rate": float(terminal.isin(accepted).mean()), "total": len(rows)}
                for metric, accepted in (("Валидная структура", ("abstain", "scored")), ("Числовой балл", ("scored",)))
            ])
            states.extend({"version": version, "variant": variant, "label": display(variant),
                           "status": STATUSES.get(status, status), "n": int(n)}
                          for status, n in terminal.value_counts().items())
        quorums.extend({"version": version, "format": form.upper(),
                        "quorum_n": sum(row[form]["mean_valid"] is not None for row in rows), "n": len(rows)}
                       for form in ("json", "text"))

    data = pd.DataFrame(values)
    fig, axes = plt.subplots(1, 2, figsize=(12.7, 6), sharex=True)
    for ax, version in zip(axes, ("v2", "v3"), strict=True):
        data.loc[data.version.eq(version)].pivot(index="label", columns="metric", values="rate").plot.barh(
            ax=ax, color=COLORS[:2], legend=version == "v3",
        )
        percent(ax, "x")
        ax.set(title=version, xlabel="Доля заявок", ylabel="", xlim=(0, 1.03))
        if version == "v3":
            ax.legend(loc="lower right")
    atlas.save("01_version_coverage", "Покрытие до и после изменения политики",
               "В версиях разные неразмеченные dev-заявки. Сравнение описывает пилоты и не оценивает причинный эффект.", fig, data)

    data = pd.DataFrame(quorums)
    data["share"] = data.quorum_n / data.n
    fig, ax = chart()
    data.pivot(index="version", columns="format", values="share").plot.bar(ax=ax, rot=0, color=COLORS[:2], width=0.55)
    percent(ax)
    ax.set(xlabel="Версия", ylabel="Доля с двумя числовыми ответами", ylim=(0, 1.05))
    atlas.save("02_version_quorum", "Покрытие ансамбля в пилотах v2 и v3",
               "Кворум два означает, что каждая из двух моделей вернула числовой балл в том же формате.", fig, data)

    data = pd.DataFrame(states)
    fig, axes = plt.subplots(1, 2, figsize=(12.7, 6), sharex=True)
    for ax, version in zip(axes, ("v2", "v3"), strict=True):
        shown = data.loc[data.version.eq(version)].pivot(index="label", columns="status", values="n").fillna(0)
        shown.plot.barh(ax=ax, stacked=True, color=[COLORS[0] if name == "Числовой балл" else COLORS[1]
                                                  for name in shown], legend=True)
        ax.set(title=version, xlabel="Количество заявок", ylabel="")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2)
    atlas.save("03_version_statuses", "Как изменились статусы между пилотами",
               "В v2 валидное воздержание было допустимо. V3 применяет проверку входа до обращения.", fig, data)
    return atlas.finish()


def sensitivity(path):
    atlas = Atlas("sensitivity")
    data = pd.read_csv(path, dtype={"observation_id": "string"})
    data["label"] = data.model.map(lambda name: display(name + "/json").split(" · ")[0])
    data["start"] = data.source_pay_0.map({-1: "PAY_0 = −1", 0: "PAY_0 = 0"})
    fig, ax = chart((10.8, 6.7))
    paired = data.dropna(subset=["delta_points"])
    if len(paired):
        sns.stripplot(data=paired, x="delta_points", y="label", hue="start", dodge=True,
                      ax=ax, palette="colorblind", size=8, jitter=False)
    else:
        mark_empty(ax)
    ax.axvline(0, color="#64748b", linestyle="--")
    ax.set(xlabel="Балл при PAY_0=2 минус исходный балл", ylabel="")
    atlas.save("01_pay0_score_changes", "Реакция на замену статуса последнего месяца",
               "Для каждой пары пересчитаны все производные признаки. Ось измеряет изменение оценки модели.", fig, paired)

    fig, axes = plt.subplots(1, 2, figsize=(11.6, 5.8), sharex=True, sharey=True)
    panels = list(data.groupby("label", sort=True))
    for ax, (model, group) in zip(axes, panels, strict=True):
        matched = group.dropna(subset=["baseline_score", "pay_0_as_2_score"])
        if len(matched):
            sns.scatterplot(data=matched, x="baseline_score", y="pay_0_as_2_score", hue="start",
                            ax=ax, palette="colorblind", s=66, alpha=0.76)
        else:
            mark_empty(ax)
        ax.axline((0, 0), (100, 100), color="#64748b", linestyle="--")
        ax.set(title=model, xlabel="Исходный балл", ylabel="Балл после изменения", xlim=(0, 100), ylim=(0, 100))
        ax.set_aspect("equal", adjustable="box")
    atlas.save("02_pay0_before_after", "Парные баллы до и после вмешательства",
               "Над диагональю риск вырос. Несколько наблюдений могут совпасть по координатам.", fig, data)

    repeats = data.dropna(subset=["repeat_delta_points"])
    fig, ax = chart()
    if len(repeats):
        sns.stripplot(data=repeats, x="repeat_delta_points", y="label", hue="start", dodge=True,
                      ax=ax, palette="colorblind", size=8, jitter=False)
    else:
        mark_empty(ax)
    ax.axvline(0, color="#64748b", linestyle="--")
    ax.set(xlabel="Балл повтора минус исходный балл", ylabel="")
    atlas.save("03_repeat_score_changes", "Повторяемость при неизменном запросе",
               "Каждый аккаунт повторён в одной модели. Нулевой сдвиг означает совпадение числовых ответов.", fig, repeats)

    agreement = repeats.assign(score_equal=repeats.repeat_delta_points.eq(0)).groupby("label").agg(
        repeat_n=("observation_id", "size"), score_equal=("score_equal", "sum"),
        factors_equal=("repeat_factors_exact", lambda values: values.eq(True).sum()),
    ).reset_index()
    fig, ax = chart()
    if len(agreement):
        agreement.set_index("label")[["score_equal", "factors_equal"]].rename(columns={
            "score_equal": "Тот же балл", "factors_equal": "Те же коды факторов",
        }).plot.barh(ax=ax, color=COLORS[:2])
    else:
        mark_empty(ax)
    ax.set(xlabel="Число точных совпадений", ylabel="")
    atlas.save("04_repeat_agreement", "Повторяемость баллов и кодов факторов",
               "Коды сравниваются в исходном порядке. Согласие кода не измеряет вклад признака.", fig, agreement)
    return atlas.finish()


def build_atlas(path, section):
    rows = list(read_jsonl(path))
    if not rows:
        raise ValueError("No row-level predictions")
    atlas = Atlas(section)
    scores, status, ensemble, expert, terminal, reserved, attempts = frame_inputs(rows, read_events(LEDGER))
    coverage_charts(atlas, status, scores, ensemble, attempts)
    score_charts(atlas, scores, ensemble, expert)
    factor_charts(atlas, attempts, scores)
    operational(atlas, terminal, reserved, scores)
    rejection_details(atlas, attempts)
    return atlas.finish()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path)
    parser.add_argument("--cohort")
    parser.add_argument("--pilot-comparison", action="store_true")
    parser.add_argument("--sensitivity", type=Path)
    args = parser.parse_args()
    if bool(args.predictions) != bool(args.cohort) or not any((args.predictions, args.pilot_comparison, args.sensitivity)):
        parser.error("Pass predictions plus cohort, pilot-comparison, or sensitivity")
    sns.set_theme(style="whitegrid", context="notebook", font="DejaVu Sans")
    if args.predictions:
        print(f"{args.cohort}: {build_atlas(args.predictions, args.cohort)} charts")
    if args.pilot_comparison:
        print(f"pilot_comparison: {pilot_comparison()} charts")
    if args.sensitivity:
        print(f"sensitivity: {sensitivity(args.sensitivity)} charts")


if __name__ == "__main__":
    main()
