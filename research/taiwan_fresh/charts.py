"""Publish the signed fresh-card experiment as an offline, indexed atlas."""

import argparse
import html
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import hypergeom

from research.evaluate import QUOTAS, agreement, top_ids
from research.taiwan.eda_atlas import Atlas
from research.taiwan.features import RAW_COLUMNS, STATUS_COLUMNS
from research.taiwan_fresh.custody import FORMS, ROOT, STORE, X, verify
from research.taiwan_fresh.evaluation import CONTROLS


ATLAS = ROOT / "results/taiwan/atlas/fresh"
NAMES = {
    "probability": "Прямая вероятность",
    "binary": "Прямой бинарный класс",
    "ordinal5": "Прямая шкала 1–5",
    "ordinal10": "Прямая шкала 1–10",
    "ensemble": "Среднее 4 форматов",
    "expert": "Экспертное правило",
    "boosting": "LightGBM · финансовые поля",
    "logistic": "Логрег · финансовые поля",
    "boosting_full": "LightGBM · полная карточка",
    "logistic_full": "Логрег · полная карточка",
    "vote4": "Доля голосов ≥0,50",
    "median4": "Медиана 4 форматов",
    "quorum3": "Среднее при кворуме 3",
    **{f"without_{form}": f"Среднее без {form}" for form in FORMS},
}
SHORT = dict(zip((*FORMS, "ensemble", *CONTROLS),
                 ("P", "0/1", "1–5", "1–10", "Сред. 4", "Правило", "LGBM‑80", "Логрег‑80", "LGBM‑84", "Логрег‑84")))
MODELS = (*FORMS, "ensemble", *CONTROLS)
COLORS = dict(zip(MODELS, sns.color_palette("colorblind", len(MODELS))))
POLICIES = ("p50", "top05", "top10", "top20")
POLICY_LABELS = {"p50": "Порог", "top05": "Топ 5%", "top10": "Топ 10%", "top20": "Топ 20%"}
SCOPE = {"all": "Все ID", "four_valid": "Четыре валидных ответа"}
DEMOGRAPHICS = ("AGE", "EDUCATION", "MARRIAGE", "SEX")
MARGINS = {"boosting", "logistic", "boosting_full", "logistic_full"}


def _validate(frame, raw):
    if not frame.index.is_unique or not raw.index.is_unique or set(frame.index) != set(raw.index):
        raise ValueError("Atlas expects the exact common account IDs")
    if not frame.group.equals(raw.loc[frame.index, "group"]) or not frame.group.is_unique or set(frame.y) != {0, 1}:
        raise ValueError("Group or label alignment differs from the signed cohort")
    direct = frame[[f"direct_{p}" for p in FORMS]].notna().sum(axis=1)
    if not direct.equals(frame["valid_forms"]):
        raise ValueError("Valid form counts differ from the observed output columns")


def _wilson(events, n):
    n = np.asarray(n, dtype=float)
    positive = n > 0
    with np.errstate(divide="ignore", invalid="ignore"):
        p = np.divide(events, n, out=np.full(n.shape, np.nan), where=positive)
        z = 1.959963984540054
        scale = 1 + z * z / n
        center = (p + z * z / (2 * n)) / scale
        half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / scale
    return p, np.clip(center - half, 0, 1), np.clip(center + half, 0, 1)


def _points(ax, xs, n, events, **kwargs):
    p, lo, hi = _wilson(events, n)
    keep = np.asarray(n) > 0
    ax.errorbar(np.asarray(xs)[keep], p[keep], yerr=[np.maximum(0, p[keep]-lo[keep]),
                                                     np.maximum(0, hi[keep]-p[keep])],
                fmt="o", capsize=3, **kwargs)
    return p, lo, hi


def _curves(atlas, curves, measures):
    for scope, table in curves.groupby("scope", sort=False):
        view = (table.loc[table.model.isin(MODELS)] if scope == "all"
                else table.loc[table.model.isin((*FORMS, "ensemble", "expert", "boosting_full", "logistic_full"))])
        selected = measures[measures.scope.eq(scope)]
        counts = selected.iloc[0]
        fig, (a, b) = plt.subplots(1, 2, figsize=(13, 5), layout="constrained")
        for curve, ax, ylabel, xlabel in (
            ("roc", a, "Доля найденных событий", "Доля ложных срабатываний"),
            ("pr", b, "Точность", "Полнота"),
        ):
            for name, part in view[view.curve.eq(curve)].groupby("model", sort=False):
                row = selected[selected.model.eq(name)].iloc[0]
                score = row.auc if curve == "roc" else row.ap
                ax.plot(part.x, part.y, linewidth=2.2 if name == "ensemble" else 1.35,
                        color=COLORS[name], label=f"{NAMES[name]} · {score:.3f}")
            ax.set(title=curve.upper(), xlabel=xlabel, ylabel=ylabel, xlim=(-.01, 1.01), ylim=(-.01, 1.01))
        a.plot([0, 1], [0, 1], "--", color="#777", lw=.9)
        b.axhline(counts.events / counts.n, ls="--", color="#777", lw=.9)
        for ax in (a, b):
            ax.legend(loc="best", fontsize=7)
        title = f"ROC и PR · {SCOPE[scope]} · n={int(counts.n):,}, событий {int(counts.events):,}"
        fig.suptitle(title)
        atlas.save(fig, f"curves_{scope}", "Сводка и контроль", title, view,
                   "Числа в легенде ROC — AUC, в легенде PR — average precision. "
                   "Контроли LightGBM и логрег обучены на прежней локальной разметке.")


def _score_bins(values, model):
    discrete = {"binary": [0, 1], "ordinal5": list(range(1, 6)), "ordinal10": list(range(1, 11))}
    if model in discrete:
        return pd.Categorical(values, categories=discrete[model], ordered=True)
    return pd.cut(values, np.linspace(0, 1, 11), include_lowest=True)


def _distribution(atlas, frame, model):
    if model in FORMS:
        series = frame[f"direct_{model}"]
        visible = "валидные ответы на исходной шкале"
    elif model == "ensemble":
        series = frame[model].where(frame.valid_forms.eq(4))
        visible = "четыре валидных ответа"
    else:
        series = frame[model]
        visible = "вся когорта"
    categories = _score_bins(series, model)
    counts = pd.DataFrame({"bin": categories, "y": frame.y}).groupby("bin", observed=False)["y"].agg(
        n="size", events="sum",
    ).reset_index()
    counts["nonevents"] = counts["n"] - counts["events"]
    total_events, total_nonevents = counts["events"].sum(), counts["nonevents"].sum()
    counts["event_class_share"] = counts["events"] / total_events if total_events else np.nan
    counts["nonevent_class_share"] = counts["nonevents"] / total_nonevents if total_nonevents else np.nan
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.9), layout="constrained")
    xx = np.arange(len(counts))
    a.bar(xx-.19, counts["nonevent_class_share"], width=.38, color="#286499", label="y=0")
    a.bar(xx+.19, counts["event_class_share"], width=.38, color="#c85f30", label="y=1")
    a.set(ylabel="Доля внутри класса", title="Распределения по фактическому исходу")
    a.legend()
    p, lo, hi = _points(b, xx, counts["n"], counts["events"], color="#c85f30")
    b.axhline(frame.y.mean(), ls="--", color="#777", lw=.9)
    b.set(ylabel="Доля событий · 95% Wilson", ylim=(-.02, 1.02), title="Фактическая частота в каждом уровне")
    unit = "сигмоида маржи [0,1]" if model in MARGINS else "уровень" if model in ("binary","ordinal5","ordinal10") else "балл [0,1]"
    labels = [str(v) for v in counts["bin"]]
    for ax in (a, b):
        suffix = [f"{s}\nn={n:,}" for s, n in zip(labels, counts["n"])] if ax is b else labels
        ax.set_xticks(xx, suffix, rotation=35, ha="right", fontsize=7)
        ax.set_xlabel(unit)
    counts = counts.assign(event_rate=p, wilson_low=lo, wilson_high=hi, model=model)
    title = f"{NAMES[model]} · {visible}, n={series.count():,}/{len(frame):,}"
    fig.suptitle(title)
    atlas.save(fig, f"distribution_{model}", NAMES[model], "Распределения и частоты событий", counts,
               "Wilson описывает наблюдаемые доли. Пунктир — доля событий полной когорты.")


def _matrix(atlas, matrices, model, threshold, scope="all"):
    part = matrices.loc[matrices.model.eq(model) & matrices.scope.eq(scope)].copy()
    if len(part) == 0:
        return
    fig, grid = plt.subplots(3, 4, figsize=(12, 8), layout="constrained")
    for i, (metric, label) in enumerate((
        ("count", "Число"), ("share_actual", "Доля по факту"), ("share_predicted", "Доля по прогнозу"),
    )):
        for j, policy in enumerate(POLICIES):
            subset = part[part.policy.eq(policy)]
            tab = subset.pivot(index="actual", columns="predicted", values=metric).reindex(index=[0,1], columns=[0,1])
            ax = grid[i, j]
            sns.heatmap(tab, annot=True, fmt=".0f" if i == 0 else ".2f", cmap="Blues", cbar=False,
                        vmin=0, vmax=None if i == 0 else 1, square=True, ax=ax)
            name = threshold if policy == "p50" else POLICY_LABELS[policy]
            ax.set(title=name if i == 0 else "", ylabel=f"{label}\nФакт" if j == 0 else "", xlabel="Прогноз" if i == 2 else "")
    title = f"{NAMES[model]} · матрицы решений · {SCOPE[scope]}"
    fig.suptitle(title)
    atlas.save(fig, f"matrix_{model}_{scope}", NAMES[model], "Абсолютные и нормированные ошибки", part,
               "Серии по строкам показывают счётчики, доли по факту и доли по прогнозу. "
               "Пустая ячейка означает нулевой знаменатель. В квотах равенства разобраны по ID.")


def _contrasts(atlas, paired):
    cohorts = (
        ("paired_main", "Сравнение с контролями и форматами",
         paired.loc[paired.candidate.eq("ensemble") & paired.control.isin((*FORMS, *CONTROLS))]),
        ("paired_ablation", "Абляции среднего 4 форматов",
         paired.loc[paired.candidate.eq("ensemble") & ~paired.control.isin((*FORMS, *CONTROLS))]),
        ("paired_direct", "Прямые форматы и контроль",
         paired.loc[paired.candidate.isin(FORMS)]),
    )
    for key, title, source in cohorts:
        part = source.dropna(subset=["delta_auc", "ci_low", "ci_high"]).copy()
        if part.empty:
            continue
        part["contrast"] = part["candidate"].map(NAMES) + " − " + part["control"].map(NAMES)
        names = part["contrast"].drop_duplicates().tolist()
        positions = dict(zip(names, range(len(names))))
        fig, ax = plt.subplots(figsize=(11, max(4.5, len(names)*.43)), layout="constrained")
        for i, (scope, rows) in enumerate(part.groupby("scope", sort=False)):
            point = rows["delta_auc"]
            ax.errorbar(point, rows["contrast"].map(positions)+(i-.5)*.24,
                        xerr=[np.maximum(0, point-rows["ci_low"]), np.maximum(0, rows["ci_high"]-point)],
                        fmt="o", capsize=3, label=SCOPE[scope])
        ax.axvline(0, ls="--", color="#777", lw=.95)
        if "effect_boundary" in part and part.effect_boundary.eq(.02).any():
            row = part.loc[part.effect_boundary.eq(.02)].iloc[0]
            y = positions[row["contrast"]]-.12
            ax.vlines(.02, y-.21, y+.21, color="#b34224", lw=2, label="Первичный порог +0,020")
        ax.set(yticks=range(len(names)), yticklabels=names, xlabel="Парная разница ROC-AUC · 95% интервал",
               title=title)
        ax.invert_yaxis()
        ax.legend(fontsize=8, loc="best")
        atlas.save(fig, key, "Парные сравнения", title, part,
                   "Перевыборки групп на общих ID. Вторичные проверки без поправки на множественность.")


def _quotas(atlas, frame):
    rows = []
    for model in MODELS:
        score = frame[model]
        for quota in QUOTAS:
            ids = top_ids(score, quota)
            cutoff = score.loc[ids].min()
            mandatory = score.gt(cutoff)
            tie = score.eq(cutoff)
            tie_slots = len(ids) - int(mandatory.sum())
            n_tie, e_tie = int(tie.sum()), int(frame.loc[tie, "y"].sum())
            selected_events = int(frame.loc[ids, "y"].sum())
            mandatory_events = int(frame.loc[mandatory, "y"].sum())
            low, high = hypergeom.ppf([.025,.975], n_tie, e_tie, tie_slots)
            rows.append({
                "model": model, "quota": quota, "selected_n": len(ids), "events_selected": selected_events,
                "precision": selected_events / len(ids), "capture": selected_events / frame.y.sum(),
                "lift": (selected_events / len(ids)) / frame.y.mean(), "cutoff": cutoff,
                "above_n": int(mandatory.sum()), "above_events": mandatory_events,
                "tied_n": n_tie, "tied_events": e_tie, "tied_slots": tie_slots,
                "uniform_expected_events": mandatory_events + tie_slots * e_tie / n_tie,
                "uniform_low_events": mandatory_events + low, "uniform_high_events": mandatory_events + high,
            })
    data = pd.DataFrame(rows)
    fig, (a, b) = plt.subplots(1, 2, figsize=(12.5, 5), layout="constrained")
    for name in (*FORMS, "ensemble", "expert", "boosting_full", "logistic_full"):
        part = data[data.model.eq(name)]
        a.plot(part.quota, part.lift, marker="o", color=COLORS[name], label=NAMES[name])
        b.plot(part.quota, part.capture, marker="o", color=COLORS[name])
    a.axhline(1, ls="--", color="#777")
    a.set(title="Лифт", xlabel="Верхняя квота", ylabel="Кратность базовой частоте")
    b.set(title="Захват событий", xlabel="Верхняя квота", ylabel="Доля всех событий")
    a.legend(fontsize=8)
    atlas.save(fig, "quotas", "Квоты", "Общая выборка · квоты 5%, 10%, 20%", data,
               "Исходы подсчитаны при заданных квотах и псевдо-ID как последнем ключе сортировки.")
    fig, ax = plt.subplots(figsize=(9, 4.7), layout="constrained")
    part = data[data.model.eq("binary")].copy()
    x = np.arange(len(part))
    center = part["uniform_expected_events"]
    ax.errorbar(x, center, yerr=[np.maximum(0, center-part["uniform_low_events"]),
                                 np.maximum(0, part["uniform_high_events"]-center)],
                label="Случайный выбор из равных", fmt="o", capsize=4, color="#286499")
    ax.scatter(x, part.events_selected, marker="D", label="Разрыв по ID", color="#b34224")
    ax.set(xticks=x, xticklabels=[f"{q:.0%}\nравных {n:,}, мест {k:,}" for q, n, k in zip(
        part.quota, part.tied_n, part.tied_slots,
    )], ylabel="Выбранные события", title="Бинарный класс · чувствительность верхней квоты к равенствам")
    ax.legend()
    atlas.save(fig, "binary_ties", NAMES["binary"], "Ничьи на границе бинарной квоты", part,
               "Интервал описывает гипергеометрический разброс при равномерном выборе внутри пограничного уровня.")


def _agreement(atlas, frame, native_corr):
    part = frame.loc[frame.valid_forms.eq(4)]
    if part.empty:
        return
    pair = pd.DataFrame(agreement(part, list(MODELS)))
    pair = pair[pair.quota.eq(.1)]
    fig, axs = plt.subplots(1, 2, figsize=(14, 6), layout="constrained")
    for ax, metric, desc in zip(axs, ("spearman", "top_k_overlap"), ("Spearman", "Совпадение верхних 10%")):
        values = pd.DataFrame(np.eye(len(MODELS)), index=MODELS, columns=MODELS)
        for row in pair.itertuples():
            values.loc[row.left, row.right] = values.loc[row.right, row.left] = getattr(row, metric)
        labels = [SHORT[k] for k in MODELS]
        sns.heatmap(values, annot=True, fmt=".2f", cmap="vlag" if metric == "spearman" else "Blues",
                    vmin=-1 if metric == "spearman" else 0, vmax=1, xticklabels=labels, yticklabels=labels,
                    cbar=False, ax=ax, annot_kws={"fontsize": 8})
        ax.set_title(desc)
        ax.tick_params(axis="x", labelrotation=35)
    fig.suptitle(f"Согласие при наличии всех четырёх ответов · n={len(part):,}, событий {part.y.sum():,}")
    atlas.save(fig, "agreement", "Согласие", "Корреляции и пересечение верхней квоты", pair,
               "Общий набор ID для всех пар. Пограничные равенства в топ-10 разобраны по ID.")
    fig, ax = plt.subplots(figsize=(6, 4.8), layout="constrained")
    corr = native_corr.reindex(index=FORMS, columns=FORMS)
    short = [SHORT[name] for name in FORMS]
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="vlag", vmin=-1, vmax=1, square=True,
                xticklabels=short, yticklabels=short, ax=ax)
    ax.set_title("Прямые баллы · корреляция на валидных парах")
    atlas.save(fig, "native_agreement", "Согласие", "Корреляции прямых ответов", corr.rename_axis("model").reset_index(),
               "Каждая ячейка использует собственное пересечение двух валидных форматов.")


def _spread(atlas, frame):
    part = frame.loc[frame.valid_forms.eq(4)]
    if part.empty:
        return
    scores = part.loc[:, list(FORMS)]
    spread = scores.max(axis=1)-scores.min(axis=1)
    vote_count = scores.ge(.5).sum(axis=1)
    binary_disagrees = scores.binary.ge(.5).ne(scores.drop(columns="binary").ge(.5).sum(axis=1).ge(2))
    df = pd.DataFrame({"spread": spread, "votes": vote_count, "binary_disagrees": binary_disagrees,
                       "y": part.y, "ensemble": part.ensemble})
    df["bin"] = pd.cut(df.spread, np.linspace(0,1,6), include_lowest=True)
    rows = []
    for level, subset in df.groupby("bin", observed=False):
        rows.append({"spread_bin": str(level), "n": len(subset), "events": int(subset.y.sum()),
                     "binary_disagrees": int(subset.binary_disagrees.sum())})
    counts = pd.DataFrame(rows)
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.5), layout="constrained")
    x = np.arange(len(counts))
    a.bar(x, counts.n, color="#286499")
    a.set(xticks=x, xticklabels=counts["spread_bin"], ylabel="Число записей", title="Размах четырёх нормированных баллов")
    p, lo, hi = _points(b, x, counts.n, counts.events, color="#c85f30")
    d = counts.binary_disagrees / counts.n.replace(0, np.nan)
    b.scatter(x, d, marker="x", color="#222", label="Бинарный класс расходится с большинством остальных")
    b.set(xticks=x, xticklabels=counts["spread_bin"], ylabel="Доля", title="Исход и несогласие по интервалам размаха")
    b.legend(fontsize=7)
    atlas.save(fig, "spread", "Согласие", "Размах баллов, бинарное несогласие и риск",
               counts.assign(event_rate=p, wilson_low=lo, wilson_high=hi, disagreement_rate=d),
               "Размах считается только для четырёх валидных ответов. Голоса заданы по порогу 0,50.")
    summary = df.groupby(["votes", "binary_disagrees"]).y.agg(n="size", events="sum").reset_index()
    fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
    for flag, group in summary.groupby("binary_disagrees"):
        _points(ax, group.votes + (.08 if flag else -.08), group.n, group.events,
                label="Бинарный класс расходится" if flag else "Бинарный класс согласен")
    ax.set(xticks=np.arange(5), xlabel="Число голосов риска ≥0,50", ylabel="Доля событий · 95% Wilson",
           title="Голосование по четырём форматам")
    ax.legend()
    atlas.save(fig, "vote_disagreement", "Согласие", "Голоса и расхождение бинарного ответа", summary,
               "Группы разделены по совпадению бинарного решения с большинством трёх оставшихся форматов.")


def _coverage(atlas, frame, tab, predictions):
    rows = []
    for scope, mask in (("все", frame.y.notna()), ("y=0", frame.y.eq(0)), ("y=1", frame.y.eq(1))):
        for name in (*FORMS, "ensemble"):
            valid = frame[f"direct_{name}"].notna() if name in FORMS else frame.valid_forms.eq(4)
            selected = valid & mask
            rows.append({"model": name, "outcome": scope, "valid": int(selected.sum()),
                         "n": int(mask.sum()), "coverage": float(selected.sum()/mask.sum())})
    data = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(9, 5), layout="constrained")
    for i, (scope, part) in enumerate(data.groupby("outcome", sort=False)):
        ax.barh(np.arange(len(part))+(i-1)*.23, part.coverage, height=.2, label=scope)
    ax.set(yticks=np.arange(5), yticklabels=[NAMES[k] for k in (*FORMS,"ensemble")], xlim=(0,1.04),
           xlabel="Доля валидных ответов без подстановки", title="Охват ответов и доля экспертной подстановки")
    ax.legend()
    atlas.save(fig, "coverage", "Охват", "Доступность по исходу", data,
               "Для среднего требуется четыре валидных ответа. Доли посчитаны до подстановки.")
    part = tab[~tab.model.isin(CONTROLS)].copy()
    fig, ax = plt.subplots(figsize=(9, 5), layout="constrained")
    levels = part.model.map(NAMES)
    ax.barh(levels, part["valid"], label="Валидные", color="#286499")
    ax.barh(levels, part.n-part["valid"], left=part["valid"], label="С подстановкой", color="#be522a")
    ax.set(xlabel="Число записей", title="Охват альтернативных агрегаций и абляций")
    ax.legend()
    atlas.save(fig, "coverage_policies", "Охват", "Валидность разных агрегаций", part,
               "Абляции одного формата используют три оставшихся ответа. Кворум 3 допускает любой набор из трёх.")
    if predictions is None:
        return
    status = predictions[[name+"_status" for name in FORMS]].rename(columns={p+"_status":p for p in FORMS})
    status = status.melt(var_name="format", value_name="status").value_counts().rename("n").reset_index()
    mat = status.pivot(index="format", columns="status", values="n").reindex(FORMS).fillna(0)
    fig, ax = plt.subplots(figsize=(9, 4), layout="constrained")
    sns.heatmap(mat, annot=True, fmt=".0f", cmap="Blues", ax=ax, yticklabels=[NAMES[k] for k in FORMS])
    ax.set(title="Терминальные статусы четырёх форматов", xlabel="Статус проверки", ylabel="")
    atlas.save(fig, "response_statuses", "Охват", "Статусы прямых ответов", status,
               "Scored обозначает валидный структурированный ответ. Прочие статусы дают экспертную подстановку.")


def _calibration(atlas, bins, quality):
    bins = bins[bins.n.gt(0)].copy()
    if bins.empty:
        return
    fig, (a, b) = plt.subplots(1, 2, figsize=(10.5, 4.5), layout="constrained")
    _, low, high = _points(a, bins.predicted, bins.n, bins.events, color="#b34224")
    a.plot([0, 1], [0, 1], "--", color="#777")
    a.set(xlim=(0, 1), ylim=(0, 1), title="Согласие с наблюдаемой частотой",
          xlabel="Средняя прямая вероятность", ylabel="Доля событий · 95% Wilson")
    b.bar(np.arange(len(bins)), bins.n, color="#286499")
    b.set(xticks=np.arange(len(bins)), xticklabels=[f"{v:.2f}" for v in bins.predicted],
          title="Поддержка интервалов", xlabel="Средняя вероятность", ylabel="Число записей")
    row = quality.iloc[0]
    fig.suptitle(f"Прямая вероятность · валидные n={int(row.n):,}, событий {int(row.events):,}"
                 f" · Brier {row.brier:.3f} · log loss {row.log_loss:.3f}")
    atlas.save(fig, "probability_reliability", NAMES["probability"], "Надёжность прямой вероятности",
               bins.assign(wilson_low=low, wilson_high=high, brier=row.brier, log_loss=row.log_loss),
               "Только валидные вероятностные ответы. Сигмоиды контролей и порядковые шкалы здесь не калибруются.")


def _operations(atlas, responses, prediction):
    rows = []
    for line in responses.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        response = json.loads(line)
        rows.append({k: response.get(k) for k in (
            "id", "variant", "status", "route", "billing_verified", "cost_rub", "latency_ms", "exposure_micro_rub",
        )})
    data = pd.DataFrame(rows)
    if (len(data) != len(prediction) * len(FORMS) or set(data.id) != set(prediction.index)
            or set(data.variant) != set(FORMS) or data.duplicated(["id", "variant"]).any()):
        raise ValueError("Response ledger is not paired with the signed forecast table")
    statuses = data.pivot(index="id", columns="variant", values="status").reindex(
        index=prediction.index, columns=FORMS,
    )
    saved = prediction[[f"{name}_status" for name in FORMS]].set_axis(FORMS, axis=1)
    if not np.array_equal(statuses, saved):
        raise ValueError("Response statuses differ from frozen predictions")
    fees = pd.to_numeric(data.cost_rub, errors="coerce")
    exposures = pd.to_numeric(data.exposure_micro_rub, errors="coerce") / 1e6
    valid_bills = data.billing_verified.eq(True) & fees.notna()
    data["cost_verified_rub"] = fees.where(valid_bills)
    data["unresolved_bound_rub"] = exposures.where(~valid_bills)
    data["latency_ms"] = pd.to_numeric(data.latency_ms, errors="coerce")
    by = data.groupby("variant").agg(
        attempts=("id","size"), scored=("status",lambda s: s.eq("scored").sum()),
        verified_cost_rub=("cost_verified_rub","sum"), unresolved_bound_rub=("unresolved_bound_rub","sum"),
        known_cost_n=("cost_verified_rub","count"), latency_n=("latency_ms","count"),
        latency_p50_ms=("latency_ms","median"), latency_p90_ms=("latency_ms",lambda s:s.quantile(.9)),
        latency_p95_ms=("latency_ms",lambda s:s.quantile(.95)),
    ).reindex(FORMS).reset_index()
    fig, (a, b) = plt.subplots(1,2,figsize=(11.5,4.7),layout="constrained")
    x = np.arange(len(by))
    a.bar(x, by.verified_cost_rub, label="Подтверждённая стоимость", color="#286499")
    a.bar(x, by.unresolved_bound_rub, bottom=by.verified_cost_rub,
          label="Верхняя граница неподтверждённого", color="#d19a43")
    a.set(ylabel="₽", title="Расходы и консервативная граница")
    a.legend(fontsize=8)
    for name, label in (("latency_p50_ms","p50"),("latency_p90_ms","p90"),("latency_p95_ms","p95")):
        b.plot(x, by[name], marker="o", label=label)
    b.set(ylabel="Мс", title="Задержка зарегистрированных обращений")
    b.legend(fontsize=8)
    for ax in (a,b):
        ax.set_xticks(x, [SHORT[name] for name in FORMS])
    atlas.save(fig,"operations","Охват","Расходы и задержка по формату",by,
               "Задержка отражает измерение из журнала. Резерв неподтверждённого списания указан отдельно.")


def _threshold_metrics(atlas, table):
    subset = table.loc[table.scope.eq("all") & table.model.isin(MODELS)].copy()
    fig, axs = plt.subplots(2, 2, figsize=(11, 8), layout="constrained")
    for ax, metric, desc in zip(axs.ravel(), ("recall", "precision", "FPR", "FNR"),
                                ("Полнота", "Точность", "Доля ложных срабатываний", "Доля пропущенных событий")):
        grid = subset.pivot(index="model", columns="policy", values=metric).reindex(index=MODELS, columns=POLICIES)
        sns.heatmap(grid, annot=True, fmt=".2f", cmap="Blues", vmin=0, vmax=1, cbar=False, ax=ax,
                    xticklabels=[POLICY_LABELS[k] for k in POLICIES], yticklabels=[SHORT[k] for k in MODELS])
        ax.set(title=desc, xlabel="", ylabel="")
    fig.suptitle("Операционные метрики · порог 0,50 и верхние квоты")
    atlas.save(fig, "threshold_overview", "Сводка и контроль", "Точность и ошибки по политикам", subset,
               "Контроли используют сигмоиду сырой маржи. Порог и квоты заданы заранее. Пустое значение не определено.")


def _inputs(atlas, observations, frame):
    observed = observations.reindex(frame.index)
    colors = {key: COLORS[key] for key in (*FORMS, "ensemble")}
    scores = pd.DataFrame({
        **{key: frame[key].where(frame[f"direct_{key}"].notna()) for key in FORMS},
        "ensemble": frame.ensemble.where(frame.valid_forms.eq(4)),
    })
    for field in (*RAW_COLUMNS, *DEMOGRAPHICS):
        x = observed[field]
        # Preserve status and context codes. Continuous amounts use cohort quantiles for display only.
        discrete = field in STATUS_COLUMNS or field in DEMOGRAPHICS[1:]
        if discrete:
            bins = pd.Categorical(x, categories=sorted(x.dropna().unique()), ordered=True)
        elif x.nunique() > 1:
            bins = pd.qcut(x, 8, duplicates="drop", precision=2)
        else:
            bins = pd.Categorical(x, categories=x.dropna().unique(), ordered=True)
        base = pd.DataFrame({"bin": bins, "y": frame.y}).groupby("bin", observed=False)["y"].agg(n="size",events="sum")
        by_feature = []
        fig, (a, b) = plt.subplots(1, 2, figsize=(13, 4.7), layout="constrained")
        loc = np.arange(len(base))
        for key in scores:
            avg = pd.DataFrame({"bin": bins, "score": scores[key]}).groupby("bin", observed=False)["score"].agg(
                score_n="count", score_mean="mean", score_median="median",
            )
            a.plot(loc, avg["score_mean"], color=colors[key], marker="o", label=NAMES[key])
            by_feature.append(base.join(avg).reset_index().assign(model=key, field=field))
        p, lo, hi = _points(b, loc, base.n, base.events, color="#b34224")
        b.axhline(frame.y.mean(), ls="--", color="#777")
        a.set(title="Средний балл среди валидных ответов", ylabel="Нормированный балл [0,1]", ylim=(-.02,1.02))
        a.legend(fontsize=8, loc="best")
        b.set(title="Фактическая частота событий", ylabel="Доля · 95% Wilson", ylim=(-.02,1.02))
        xlabel = "Код" if discrete else "Лет" if field == "AGE" else "NT$"
        for ax in (a, b):
            ax.set(xticks=loc, xlabel=xlabel)
            ax.set_xticklabels([f"{level}\nn={n:,}" for level, n in zip(base.index,base.n)],
                               fontsize=7, rotation=40, ha="right")
        fig.suptitle(f"{field} · баллы и исходы по наблюдаемому полю")
        plot_data = pd.concat(by_feature, ignore_index=True)
        plot_data["event_rate"] = np.tile(p,len(scores.columns))
        plot_data["wilson_low"] = np.tile(lo,len(scores.columns))
        plot_data["wilson_high"] = np.tile(hi,len(scores.columns))
        atlas.save(fig, f"input_{field}", "Факты карточки", f"Баллы и фактический риск · {field}", plot_data,
                   "Коды сохранены, границы денежных интервалов и возраста используются только на графике. "
                   "Ассоциации описательные. Линии слева исключают экспертные подстановки.")


def _interactive(atlas, curves):
    import plotly.express as px

    data = curves.loc[curves.scope.eq("all") & curves.model.isin(MODELS)].copy()
    if data.empty:
        return
    data["Название"] = data.model.map(NAMES)
    graph = px.line(data, x="x", y="y", color="Название", facet_col="curve",
                    labels={"x":"FPR / полнота", "y":"TPR / точность"}, title="ROC и PR · вся когорта")
    graph.update_layout(height=520, legend_orientation="h", legend_y=-.23)
    file = "figures/interactive_curves.html"
    table = "tables/interactive_curves.csv"
    data.to_csv(atlas.out / table, index=False)
    graph.write_html(atlas.out / file, include_plotlyjs=True, full_html=True)
    atlas.rows.append({"section":"Сводка и контроль", "title":"ROC и PR · интерактивно",
                       "file":file, "data":table, "description":"Встроенная библиотека Plotly. Нажмите на метод в легенде, чтобы скрыть линию."})


def _index(atlas, measures):
    esc = html.escape
    sections = {}
    for row in atlas.rows:
        sections.setdefault(row["section"], []).append(row)
    position = {name: f"section-{i+1}" for i, name in enumerate(sections)}
    links = "".join(f'<a href="#{position[name]}">{esc(name)} <small>{len(rows)}</small></a>'
                    for name, rows in sections.items())
    counts = measures.loc[measures.scope.eq("all")].iloc[0]
    metrics = measures.loc[measures.scope.eq("all") & measures.model.isin(MODELS)]
    summary = "".join(
        f"<tr><td>{esc(NAMES[r.model])}</td><td>{r.auc:.4f}</td><td>{r.ap:.4f}</td>"
        f"<td>{r.ks:.4f}</td><td>{r.tied_pairs:.2%}</td></tr>" for r in metrics.itertuples()
    )
    cards = []
    for title, rows in sections.items():
        section = [f'<section id="{position[title]}"><h2>{esc(title)}</h2><div class="grid">']
        for row in rows:
            file, data = esc(row["file"], quote=True), esc(row["data"], quote=True)
            media = (f'<iframe src="{file}" title="{esc(row["title"], quote=True)}" loading="lazy"></iframe>'
                     if row["file"].endswith(".html") else
                     f'<a href="{file}"><img src="{file}" alt="{esc(row["title"], quote=True)}" loading="lazy"></a>')
            section.append(f'<article><h3>{esc(row["title"])}</h3>{media}<p>{esc(row["description"])}</p>'
                           f'<p class="links"><a href="{file}">Открыть рисунок</a><a href="{data}">CSV</a></p></article>')
        section.append('</div></section>')
        cards.extend(section)
    css = """
    :root{font:16px/1.5 system-ui,sans-serif;color:#142737;background:#eef3f6}
    body{margin:0} header,main{max-width:1450px;margin:auto;padding:1.6rem}
    header{padding-bottom:.5rem} h1{font-size:clamp(2rem,4vw,3.8rem);line-height:1.06;margin:.4rem 0 1rem}
    nav{display:flex;flex-wrap:wrap;gap:.45rem;margin-top:1rem} a{color:#155a76}
    nav a{padding:.32rem .65rem;background:white;border-radius:4px;text-decoration:none}
    table{border-collapse:collapse;background:white;width:min(100%,850px);margin-top:1rem}
    th,td{padding:.38rem .55rem;text-align:right;border-bottom:1px solid #dfe7ed} td:first-child,th:first-child{text-align:left}
    .grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,510px),1fr));gap:1rem}
    article{background:white;border:1px solid #e0e8ee;border-radius:6px;padding:.9rem;min-width:0}
    article h3{margin:.05rem 0 .4rem} img{max-width:100%;height:auto;display:block;margin:auto}
    iframe{width:100%;min-height:585px;border:0} .links{display:flex;gap:1rem;margin-bottom:.1rem}
    """
    page = f"""<!doctype html><html lang="ru"><head><meta charset="utf-8"><meta name="viewport"
    content="width=device-width, initial-scale=1"><title>Полная карточка · атлас</title><style>{css}</style></head>
    <body><header><h1>Риск по полной карточке</h1>
    <p>{int(counts.n):,} ранее не оценённых карт · {int(counts.events):,} событий следующего месяца.</p>
    <p>Четыре прямых формата одной модели DeepSeek. Среднее 4 форматов использует один снимок модели.
    Исторические контроли обучены на прежней локальной разметке. Проверены карты одного эмитента и снимка.</p>
    <p><a href="catalog.csv">Каталог графиков и таблиц</a></p><nav aria-label="Разделы">{links}</nav>
    </header><main><h2>Метрики на всех общих ID</h2>
    <table><thead><tr><th>Метод</th><th>ROC-AUC</th><th>AP</th><th>KS</th><th>Пар с одинаковым баллом</th></tr></thead>
    <tbody>{summary}</tbody></table>{''.join(cards)}</main></body></html>"""
    (atlas.out / "index.html").write_text(page, encoding="utf-8")


def build(store, observations, out):
    frame = pd.read_csv(store/"paired_scores.csv", index_col="id", dtype={"id":str,"group":str})
    raw = pd.read_csv(observations, index_col="id", dtype={"id":str,"group":str})
    _validate(frame, raw)
    measure = pd.read_csv(store/"metrics.csv")
    curve = pd.read_csv(store/"curves.csv")
    matrices = pd.read_csv(store/"matrices.csv")
    predicted = pd.read_csv(store/"predictions.csv", index_col="id", dtype={"id":str})
    if set(predicted.index) != set(frame.index) or not predicted.index.is_unique:
        raise ValueError("Prediction statuses differ from evaluated IDs")
    atlas = Atlas(out)
    sns.set_theme(style="whitegrid", font="DejaVu Sans", font_scale=.92)
    _curves(atlas, curve, measure)
    _threshold_metrics(atlas, pd.read_csv(store/"thresholds.csv"))
    _contrasts(atlas, pd.read_csv(store/"paired.csv"))
    _quotas(atlas, frame)
    _agreement(atlas, frame, pd.read_csv(store/"format_spearman.csv", index_col=0))
    _spread(atlas, frame)
    _coverage(atlas, frame, pd.read_csv(store/"coverage.csv"), predicted)
    if (store/"responses.jsonl").exists():
        _operations(atlas, store/"responses.jsonl", predicted)
    _calibration(atlas, pd.read_csv(store/"calibration_bins.csv"), pd.read_csv(store/"probability_quality.csv"))
    for name in MODELS:
        _distribution(atlas, frame, name)
        _matrix(atlas, matrices, name, "Скор ≥0,50")
        if name in (*FORMS, "ensemble"):
            _matrix(atlas, matrices, name, "Скор ≥0,50", scope="four_valid")
    _inputs(atlas, raw, frame)
    _interactive(atlas, curve)
    atlas.catalog()
    _index(atlas, measure)
    return len(atlas.rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    verify()
    print({"figures": build(STORE, X, ATLAS), "atlas": str(ATLAS)})


if __name__ == "__main__":
    main()
