"""Reproduce the development feature atlas for the Taiwan issuer snapshot."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from research.taiwan.eda import _validate
from research.taiwan.features import (
    BILL_COLUMNS, FEATURE_GROUPS, MONTHS, PAYMENT_COLUMNS, RAW_COLUMNS, STATUS_COLUMNS,
    build_features, expert_score, raw_view,
)
from research.taiwan.median_ratios import median_ratios


MONTH_RU = dict(zip(MONTHS, ("Сентябрь", "Август", "Июль", "Июнь", "Май", "Апрель")))
FAMILY_RU = {
    "raw": "Исходные поля", "delinquency": "Просрочка",
    "utilization": "Использование лимита", "repayment": "Погашение",
    "trailing_reference": "Разность с прошлой медианой",
    "median_ratio": "Кратность прошлой медиане", "expert": "Экспертный балл",
}
COLORS = ("#2563a6", "#c95e24")


def _wilson(events, n):
    p = events / n
    z = 1.959963984540054
    den = 1 + z * z / n
    center = (p + z * z / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return center - half, center + half


def _unit(name):
    if name.startswith(("BILL_AMT", "PAY_AMT")) or name == "LIMIT_BAL":
        return "NT$"
    if name in STATUS_COLUMNS:
        return "исходный код"
    if name == "expert_score":
        return "балл [0, 1]"
    if name.startswith(("delay_", "status_")) or "count" in name:
        return "месяцы или переходы"
    if "ratio_to_prior3_median" in name:
        return "кратность медиане"
    if name == "coverage_shortfall_limit_5m":
        return "доля лимита"
    if "coverage" in name:
        return "отношение платежей к выпискам"
    if "slope" in name:
        return "доля лимита за месяц"
    return "отношение или разность долей"


class Atlas:
    def __init__(self, out):
        self.out = out
        self.rows = []
        for folder in ("figures", "tables"):
            (out / folder).mkdir(parents=True, exist_ok=True)

    def save(self, fig, key, section, title, data, description):
        figure = f"figures/{key}.png"
        table = f"tables/{key}.csv"
        data.to_csv(self.out / table, index=False)
        fig.savefig(self.out / figure, dpi=116, facecolor="white")
        plt.close(fig)
        self.rows.append(dict(section=section, title=title, file=figure, data=table, description=description))

    def catalog(self):
        pd.DataFrame(self.rows, columns=["section", "title", "file", "data", "description"]).to_csv(
            self.out / "catalog.csv", index=False,
        )


def _factor_distribution(axis, data, name, y):
    rows = []
    discrete = data.nunique() <= 14
    for label, color in zip((0, 1), COLORS):
        observed = data[y.eq(label)].dropna()
        if not len(observed):
            continue
        if discrete:
            p = observed.value_counts(normalize=True).sort_index()
            axis.plot(p.index, p, marker="o", color=color, alpha=.85, label=f"y={label}, n={len(observed):,}")
            coords, values = p.index, p
        else:
            grid = np.r_[0, .001, .005, np.linspace(.01, .99, 99), .995, .999, 1]
            coords, values = observed.quantile(grid), grid
            axis.plot(coords, values, color=color, label=f"y={label}, n={len(observed):,}")
        rows.extend({"type": "distribution", "outcome": label, "x": x, "value": v, "n": len(observed)}
                    for x, v in zip(coords, values))
    if not discrete:
        med = data.abs().median()
        if data.abs().max() > 25 * max(med, 0.01):
            axis.set_xscale("symlog", linthresh=max(med / 5, 0.0001))
    axis.set(title="Распределение наблюдаемых значений", xlabel=_unit(name),
             ylabel="Доля значения" if discrete else "Накопленная доля")
    axis.legend(loc="best", fontsize=8)
    return rows


def _factor_sheet(atlas, column, values, y, profile, family):
    fig, grid = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
    section = FAMILY_RU[family]
    fig.suptitle(f"{section} · {column} · development n={len(y):,}, событий {int(y.sum()):,}", fontsize=14)
    distribution = _factor_distribution(grid[0, 0], values, column, y)

    reference = min(profile["fold"])
    profile = profile.copy()
    supported = profile["valid_n"].gt(0)
    low, high = _wilson(profile.loc[supported, "valid_events"], profile.loc[supported, "valid_n"])
    profile.loc[supported, "wilson_low"] = low.clip(0, 1)
    profile.loc[supported, "wilson_high"] = high.clip(0, 1)
    snapshot = profile.loc[profile["fold"].eq(reference) & supported]
    if column in STATUS_COLUMNS:
        snapshot = snapshot.sort_values("bin", key=lambda label: pd.to_numeric(label, errors="coerce"))
    lower, upper = snapshot["wilson_low"], snapshot["wilson_high"]
    pos = np.arange(len(snapshot))
    risk_axis = grid[0, 1]
    p = snapshot["bad_rate_valid"].to_numpy()
    risk_axis.errorbar(pos, p, yerr=np.maximum(0, np.vstack([p - lower, upper - p])), fmt="o", color=COLORS[1], capsize=3)
    labels = [str(x).replace("missing", "пропуск").replace("unseen", "новый код")
              for x in snapshot["bin"]]
    risk_axis.set_xticks(pos, [f"{label}\nn={n:,}" for label, n in zip(labels, snapshot["valid_n"])],
                         rotation=38, ha="right", fontsize=7)
    risk_axis.axhline(y.mean(), ls="--", color="#777777", linewidth=1)
    risk_axis.set(title=f"Доля событий по обучающим бинам · фолд {reference}",
                  ylabel="Доля и 95% Wilson", ylim=(-.03, 1.03))

    woe_axis = grid[1, 0]
    for fold, part in profile.loc[profile["valid_n"].gt(0)].groupby("fold"):
        woe_axis.scatter(part["woe_train"], part["bad_rate_valid"],
                         s=10 + 3 * np.sqrt(part["valid_n"]), alpha=.66, label=f"{fold}")
    woe_axis.set(xlabel="WOE из обучающей части", ylabel="Доля событий в проверочной части",
                  title="WOE и поддержка · пять фолдов")
    woe_axis.axvline(0, color="#888888", lw=.65)
    woe_axis.legend(title="Фолд", ncol=5, fontsize=8)

    missing_rows = []
    miss_axis = grid[1, 1]
    for i, mask in enumerate((values.notna(), values.isna())):
        n = int(mask.sum())
        events = int(y[mask].sum())
        low, high = _wilson(events, n) if n else (np.nan, np.nan)
        p = events / n if n else np.nan
        missing_rows.append({
            "type": "coverage", "population": ("наблюдаемое", "пропуск")[i], "n": n,
            "events": events, "value": p, "wilson_low": low, "wilson_high": high,
        })
        if n:
            miss_axis.errorbar(i, p, yerr=[[max(p - low, 0)], [max(high - p, 0)]],
                               fmt="o", capsize=4, color=COLORS[0])
        miss_axis.text(i, .93, f"n={n:,}\nсобытий {events:,}", ha="center", va="top", fontsize=8)
    miss_axis.set(xticks=[0, 1], xticklabels=["Наблюдаемое", "Пропуск"],
                  ylabel="Доля событий и 95% Wilson", ylim=(-.03, 1.03), xlim=(-.48, 1.48),
                  title="Охват и риск при пропуске")
    miss_axis.axhline(y.mean(), ls="--", color="#777777", linewidth=1)
    source = pd.concat([pd.DataFrame(distribution), profile.assign(type="woe_bin"),
                        pd.DataFrame(missing_rows)], ignore_index=True)
    atlas.save(fig, column, section, column, source,
               "Распределения при y=0 и y=1, проверочная доля событий с Wilson, "
               "обучающий WOE и поддержка бинов, охват и риск при пропусках. "
               "Размер точек WOE связан с проверочной поддержкой.")


def _monthly_tracks(atlas, table):
    specs = [
        ("positive_delay_rate", "Положительный код просрочки", "доля"),
        ("bill_median_ntd", "Медиана выписки", "NT$"),
        ("payment_median_ntd", "Медиана платежа", "NT$"),
        ("util_median", "Медиана использования лимита", "доля лимита"),
        ("util_p90", "90-й перцентиль использования лимита", "доля лимита"),
        ("negative_bill_n", "Отрицательные выписки", "число записей"),
        ("zero_payment_n", "Нулевые платежи", "число записей"),
    ]
    for name, title, unit in specs:
        fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
        month_order = list(reversed(MONTHS))
        for label, color in zip((0, 1), COLORS):
            subset = table[table["y"].eq(label)]
            band = subset.groupby("month")[name].agg(["min", "mean", "max"]).reindex(month_order)
            ax.fill_between(range(6), band["min"], band["max"], alpha=.18, color=color)
            ax.plot(range(6), band["mean"], marker="o", label=f"y={label}", color=color)
        ax.set(xticks=range(6), xticklabels=[MONTH_RU[m] for m in month_order], ylabel=unit,
               title=f"{title} · апрель–сентябрь, одна когорта")
        ax.legend()
        atlas.save(fig, f"monthly_{name}", "Месячный профиль", title,
                   table[["fold", "y", "month", "n", name]],
                   "Линия показывает среднее метрики по пяти проверочным фолдам. Полоса показывает их диапазон.")


def _status_transitions(atlas, raw, y):
    for old, new in zip(range(5, 0, -1), range(4, -1, -1)):
        fig, axs = plt.subplots(1, 2, figsize=(11, 4.8), layout="constrained")
        title = f"Переход статуса · {MONTH_RU[MONTHS[old]]} → {MONTH_RU[MONTHS[new]]}"
        fig.suptitle(title)
        tab = []
        for ax, label in zip(axs, (0, 1)):
            older = raw.loc[y.eq(label), STATUS_COLUMNS[old]].clip(upper=3)
            newer = raw.loc[y.eq(label), STATUS_COLUMNS[new]].clip(upper=3)
            labels = [-2, -1, 0, 1, 2, 3]
            counts = pd.crosstab(older, newer).reindex(index=labels, columns=labels, fill_value=0)
            shares = counts.div(counts.sum(axis=1).replace(0, np.nan), axis=0)
            tick = ["−2", "−1", "0", "1", "2", "3+"]
            sns.heatmap(shares, annot=counts, fmt="d", vmin=0, vmax=1, cmap="Blues", ax=ax,
                        xticklabels=tick, yticklabels=tick, cbar=label == 1)
            ax.set(title=f"y={label} · n={int(y.eq(label).sum()):,}",
                   xlabel="Код нового месяца", ylabel="Код предыдущего месяца")
            tab.append(counts.rename_axis(index="older_code", columns="newer_code").stack()
                       .rename("n").reset_index().assign(outcome=label))
        atlas.save(fig, f"transition_status_{MONTHS[new]}", "Месячные переходы", title, pd.concat(tab),
                   "Ячейка содержит число записей, цвет кодирует долю внутри исходного статуса. Коды 3+ объединены.")


def _amount_transitions(atlas, raw, features, y):
    sources = {
        "bill": (raw[list(BILL_COLUMNS)].set_axis(MONTHS, axis=1), "Выписки", "NT$"),
        "payment": (raw[list(PAYMENT_COLUMNS)].set_axis(MONTHS, axis=1), "Платежи", "NT$"),
        "coverage": (features[[f"coverage_{m}" for m in MONTHS[:5]]].set_axis(MONTHS[:5], axis=1),
                     "Покрытие предыдущей выписки", "отношение"),
    }
    for key, (values, title, unit) in sources.items():
        rows = []
        for older, newer in zip(reversed(values.columns[1:]), reversed(values.columns[:-1])):
            delta = values[newer] - values[older]
            for label in (0, 1):
                subset = delta[y.eq(label)].dropna()
                q = subset.quantile([.05, .25, .5, .75, .95])
                rows.append(dict(newer=newer, older=older, outcome=label, n=len(subset), p05=q.iloc[0],
                                 p25=q.iloc[1], median=q.iloc[2], p75=q.iloc[3], p95=q.iloc[4]))
        data = pd.DataFrame(rows)
        fig, ax = plt.subplots(figsize=(9, 4.5), layout="constrained")
        for label, color in zip((0, 1), COLORS):
            part = data[data["outcome"].eq(label)]
            x = np.arange(len(part)) + (label - .5) * .19
            ax.vlines(x, part["p05"], part["p95"], color=color, alpha=.36)
            ax.vlines(x, part["p25"], part["p75"], color=color, linewidth=4)
            ax.scatter(x, part["median"], color=color, label=f"y={label}")
        ax.axhline(0, color="grey", lw=.8)
        ticks = data.drop_duplicates("newer")
        labels = [f"{MONTH_RU[a]} → {MONTH_RU[b]}" for a, b in zip(ticks["older"], ticks["newer"])]
        ax.set(xticks=range(len(labels)), xticklabels=labels, ylabel=f"Изменение, {unit}", title=title)
        ax.tick_params(axis="x", labelrotation=15)
        ax.legend()
        atlas.save(fig, f"transition_{key}", "Месячные переходы", title, data,
                   "Разница между соседними месяцами. Показаны медиана, p25–p75 и p05–p95 на наблюдаемых парах.")


def _streak_recency(atlas, f, y, recency):
    level = {0: "Сен", 1: "Авг", 2: "Июл", 3: "Июн", 4: "Май", 5: "Апр", 6: "Нет кода"}
    plot = f[["delay_recency_6m", "delay_longest_streak_6m"]].assign(y=y)
    data = plot.groupby(["delay_longest_streak_6m", "delay_recency_6m"])["y"].agg(n="size", events="sum").reset_index()
    data["event_rate"] = data["events"] / data["n"]
    rates = data.pivot(index="delay_longest_streak_6m", columns="delay_recency_6m", values="event_rate")
    support = data.pivot(index="delay_longest_streak_6m", columns="delay_recency_6m", values="n")
    fig, ax = plt.subplots(figsize=(9, 5), layout="constrained")
    sns.heatmap(rates, annot=support.fillna(0).astype(int), fmt="d", vmin=0, vmax=1, cmap="Blues",
                ax=ax, xticklabels=[level[int(x)] for x in rates.columns])
    ax.set(title="Риск по давности и длине максимальной серии", xlabel="Последний положительный код",
           ylabel="Самая длинная серия, месяцев")
    atlas.save(fig, "recency_streak", "Просрочка", "Давность × длина серии", data,
               "Ячейка показывает поддержку, цвет — долю событий. Комбинации без наблюдений оставлены пустыми.")
    fig, ax = plt.subplots(figsize=(8.5, 4.5), layout="constrained")
    pos = np.arange(len(recency))
    low, high = _wilson(recency["events"], recency["n"])
    recency = recency.assign(wilson_low=low, wilson_high=high)
    ax.errorbar(pos, recency["event_rate"], yerr=[recency["event_rate"]-low, high-recency["event_rate"]],
                fmt="o", capsize=3, color=COLORS[1])
    ax.set(xticks=pos, xticklabels=[f"{label}\nn={n:,}" for label, n in zip(level.values(), recency["n"])],
           ylabel="Доля событий, 95% Wilson", title="Последний положительный код и исход")
    atlas.save(fig, "recency_risk", "Просрочка", "Доля события по давности", recency,
               "Сопоставление держателей карт одного снимка по последнему положительному статусу.")


def _correlation_psi(atlas, data, psi):
    for name, columns in (("Исходные поля", list(RAW_COLUMNS)),
                          ("Просрочка", list(FEATURE_GROUPS["delinquency"])),
                          ("Использование лимита", list(FEATURE_GROUPS["utilization"])),
                          ("Погашение", list(FEATURE_GROUPS["repayment"]))):
        corr = data[columns].corr(method="spearman")
        cluster = sns.clustermap(corr.fillna(0), vmin=-1, vmax=1, center=0, cmap="vlag", figsize=(10, 9),
                                 dendrogram_ratio=.12, xticklabels=True, yticklabels=True)
        cluster.fig.suptitle(f"{name} · кластеры по Spearman", x=.55, y=.98)
        key = columns[0]
        atlas.save(cluster.fig, f"corr_{key}", "Корреляции", f"{name} · кластеры Spearman",
                   corr.rename_axis("feature").reset_index(),
                   "Зависимость по наблюдаемым парам, порядок по иерархической кластеризации профилей корреляции.")
    fig, ax = plt.subplots(figsize=(10, 5), layout="constrained")
    strongest = psi.groupby("feature")["psi"].max().nlargest(16).index
    part = psi[psi["feature"].isin(strongest)].copy()
    part["fold"] = part["fold"].astype(str)
    sns.stripplot(data=part, x="psi", y="feature", hue="fold", order=strongest, jitter=False, ax=ax)
    ax.set(xlabel="PSI", ylabel="", title="16 признаков с наибольшим PSI по групповым фолдам")
    atlas.save(fig, "psi_by_fold", "Устойчивость", "Сдвиг между групповыми фолдами", part,
               "Сравнение обучающей и проверочной частей пяти фолдов одного снимка, бины обучающие.")


def _sensitivity(atlas, evidence):
    shift = pd.read_csv(evidence / "cpi_feature_shift.csv")
    subset = shift.loc[shift["feature"].str.contains("reference_sep|util_sep|coverage_pooled_5m|util_change_3m")]
    fig, ax = plt.subplots(figsize=(9, 4), layout="constrained")
    pos = np.arange(len(subset))
    ax.scatter(subset["nominal_median"], pos, label="Номинальные", color=COLORS[0])
    ax.scatter(subset["adjusted_median"], pos, label="Сентябрьские цены", color=COLORS[1])
    ax.hlines(pos, subset["nominal_median"], subset["adjusted_median"], color="#777777")
    ax.set(yticks=pos, yticklabels=subset["feature"], xlabel="Отношение к лимиту или выписке",
           title="CPI · влияние на медианы коэффициентов")
    ax.legend()
    atlas.save(fig, "cpi_medians", "Чувствительность", "CPI и финансовые коэффициенты", subset,
               "Отдельный ретроспективный пересчёт в сентябрьские цены по январской публикации CPI.")
    ranks = pd.read_csv(evidence / "cpi_oof_ranks.csv", usecols=["fold", "rank_delta_pct_points"])
    fig, ax = plt.subplots(figsize=(8.5, 4.2), layout="constrained")
    bins = np.arange(-42, 43, 2)
    rows = []
    for fold, part in ranks.groupby("fold"):
        counts, edges = np.histogram(part["rank_delta_pct_points"], bins=bins)
        ax.stairs(counts / len(part), edges, label=f"Фолд {fold}")
        rows.append(pd.DataFrame({"fold": fold, "lower": edges[:-1], "upper": edges[1:], "n": counts,
                                  "fold_n": len(part), "share": counts / len(part)}))
    ax.set(title="CPI · как меняется процентиль риска", xlabel="Разница процентилей внутри фолда, п.п.",
           ylabel="Доля записей в интервале")
    ax.legend(ncol=3)
    atlas.save(fig, "cpi_ranks", "Чувствительность", "CPI и изменения ранга риска", pd.concat(rows),
               "Ранги двух фиксированных LightGBM, переобученных с одинаковыми фолдами и настройками.")
    ratio = pd.read_csv(evidence / "median_ratio_availability.csv")
    fig, ax = plt.subplots(figsize=(9.5, 4.5), layout="constrained")
    y = np.arange(len(ratio))
    ax.barh(y, ratio["available_n"], label="Доступно", color=COLORS[0])
    ax.barh(y, ratio["zero_reference_n"], left=ratio["available_n"], label="Нулевая медиана", color="#e4a449")
    ax.barh(y, ratio["negative_reference_n"], left=ratio["available_n"]+ratio["zero_reference_n"],
            label="Отрицательная медиана", color=COLORS[1])
    ax.set(yticks=y, yticklabels=ratio["feature"], xlabel="Число записей",
           title="Кратность прошлой медиане · охват")
    ax.legend()
    atlas.save(fig, "trailing_ratio_coverage", "Чувствительность", "Кратность медиане и нулевые базы", ratio,
               "Расчёт для номинальных выписок и платежей. Неположительная медиана даёт пропуск.")


def run(path, evidence, out):
    dev = pd.read_csv(path, usecols=["id", "group", "fold", "y", *RAW_COLUMNS])
    _validate(dev)
    raw, features = raw_view(dev), build_features(dev)
    ratios = median_ratios(dev)
    data = pd.concat([raw, features, expert_score(features), ratios], axis=1)
    profile = pd.concat([
        pd.read_csv(evidence / "woe_folds.csv", dtype={"bin": str}),
        pd.read_csv(evidence / "median_ratio_woe_folds.csv", dtype={"bin": str}).assign(family="median_ratio"),
    ])
    atlas = Atlas(out)
    sns.set_theme(style="whitegrid", font="DejaVu Sans", font_scale=.94)
    _monthly_tracks(atlas, pd.read_csv(evidence / "monthly_by_outcome.csv"))
    _status_transitions(atlas, raw, dev["y"])
    _amount_transitions(atlas, raw, features, dev["y"])
    _streak_recency(atlas, features, dev["y"], pd.read_csv(evidence / "recency_summary.csv"))
    _correlation_psi(atlas, data, pd.read_csv(evidence / "psi_folds.csv"))
    _sensitivity(atlas, evidence)
    atlas.catalog()
    print(f"Portfolio panels complete: {len(atlas.rows)}", flush=True)
    for (column, family), part in profile.groupby(["feature", "family"], sort=False):
        _factor_sheet(atlas, column, data[column], dev["y"], part, family)
        if len(atlas.rows) % 10 == 0:
            atlas.catalog()
            print(f"Atlas progress: {len(atlas.rows)}", flush=True)
    atlas.catalog()
    assert set(profile["feature"]) == set(data.columns)
    print(f"Atlas complete: {len(atlas.rows)}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dev", type=Path, default=Path("data/taiwan/dev.csv"))
    parser.add_argument("--evidence", type=Path, default=Path("results/taiwan/features"))
    parser.add_argument("--out", type=Path, default=Path("results/taiwan/atlas/features"))
    args = parser.parse_args()
    run(args.dev, args.evidence, args.out)
