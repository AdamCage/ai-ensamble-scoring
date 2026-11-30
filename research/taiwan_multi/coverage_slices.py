"""Describe score coverage and top-100 default overlap after signed outcome release."""

import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.ticker import PercentFormatter

from research.evaluate import indexed_csv, require_ids
from research.taiwan.features import STATUS_COLUMNS, raw_view
from research.taiwan.eda_atlas import Atlas
from research.taiwan_multi.atlas import OUT as ATLAS_OUT, save
from research.taiwan_multi.evaluation import DATA, DIRECT, MEANS, OUT, REPEATS, aligned


MODELS = ("mean1", "mean4", "expert", "boosting_full")
SCOPE_NAMES = {"all": "Все карты", "all16_valid": "16/16", "incomplete": "Меньше 16/16"}
SECTION = "Покрытие и выявление дефолтов"
TOP_N = 100


def rate(count, n):
    return count / n if n else np.nan


def populations(complete):
    return {"all": pd.Series(True, index=complete.index), "all16_valid": complete,
            "incomplete": ~complete}


def descriptions(x, paired, scopes, valid):
    profile, fallback, covariates = [], [], []
    pay = raw_view(x).PAY_0
    status = {"all": pd.Series(True, index=x.index), "PAY_0 ≤ 0": pay.le(0),
              "PAY_0 > 0": pay.gt(0), "PAY_0 неизвестен": pay.isna()}
    fields = raw_view(x).join(x[["AGE", "EDUCATION", "MARRIAGE", "SEX"]])
    discrete = (*STATUS_COLUMNS, "EDUCATION", "MARRIAGE", "SEX")
    for scope, members in scopes.items():
        scope_n = int(members.sum())
        scope_events = int(paired.loc[members, "y"].sum())
        for label, selection in status.items():
            y = paired.loc[members & selection, "y"]
            n, events = len(y), int(y.sum())
            profile.append(dict(scope=scope, pay_0=label, scope_n=scope_n,
                                cohort_n=len(x), n=n, share_of_scope=rate(n, scope_n),
                                events=events, default_rate=rate(events, n)))
        for k, model in zip(REPEATS, MEANS, strict=True):
            mask = members & valid[model].isna()
            count, events = int(mask.sum()), int(paired.loc[mask, "y"].sum())
            fallback.append(dict(scope=scope, k=k, n=scope_n, scope_events=scope_events,
                                 fallback=count, fallback_rate=rate(count, scope_n),
                                 fallback_events=events, fallback_default_rate=rate(events, count)))
        for name in fields:
            values = fields.loc[members, name].dropna()
            base = dict(scope=scope, field=name, n=scope_n, observed=len(values),
                        missing=scope_n - len(values))
            if name in discrete:
                # Keep the same categories in all three groups, including categories with zero count.
                for code in sorted(fields[name].dropna().unique()):
                    count = int(values.eq(code).sum())
                    covariates.append(dict(**base, code=code, count=count,
                                           share_of_observed=rate(count, len(values))))
            else:
                p05, p25, p50, p75, p95 = values.quantile([.05, .25, .50, .75, .95])
                covariates.append(dict(**base, p05=p05, p25=p25, median=p50, p75=p75, p95=p95))
    return pd.DataFrame(profile), pd.DataFrame(fallback), pd.DataFrame(covariates)


def top_defaults(paired, scopes):
    top = pd.DataFrame(False, index=paired.index, columns=list(MODELS))
    cutoffs = {}
    for model in MODELS:
        # The frozen table already contains the protocol's canonical score precision.
        score = paired[model].to_numpy(dtype=float)
        order = np.lexsort((paired.index.to_numpy(dtype=str), -score))
        top.iloc[order[:TOP_N], top.columns.get_loc(model)] = True
        cutoff = score[order[TOP_N - 1]]
        cutoffs[model] = dict(cutoff=cutoff, ties_at_cutoff=int((score == cutoff).sum()),
                              selected_at_cutoff=int((top[model] & (score == cutoff)).sum()))

    tp = top.loc[paired.y.eq(1)]
    sizes = tp.sum(axis=1)
    summary, patterns, overlaps = [], [], []
    for scope, members in scopes.items():
        subset = tp.loc[members.reindex(tp.index)]
        counts = sizes.loc[subset.index]
        base = dict(scope=scope, n=int(members.sum()), events=len(subset), cohort_quota=TOP_N)
        for model in MODELS:
            found = int(subset[model].sum())
            flagged = int(top.loc[members, model].sum())
            summary.append(dict(**base, model=model, flagged=flagged, tp=found,
                                exclusive_tp=int((subset[model] & counts.eq(1)).sum()),
                                common_to_all_tp=int(counts.eq(len(MODELS)).sum()),
                                recall=rate(found, len(subset)), precision=rate(found, flagged),
                                **cutoffs[model]))
            for other in MODELS:
                overlaps.append(dict(**base, model=model, other=other,
                                     tp_overlap=int((subset[model] & subset[other]).sum())))
        for membership, rows in subset.groupby(list(MODELS), sort=True):
            patterns.append(dict(**base, **dict(zip(MODELS, membership, strict=True)), count=len(rows)))
    return pd.DataFrame(summary), pd.DataFrame(overlaps), pd.DataFrame(patterns)


def build(x, paired, valid, output):
    if len(x) < TOP_N:
        raise ValueError(f"Top {TOP_N} requires at least {TOP_N} cards")
    scopes = populations(paired.all16_valid)
    profile, fallback, covariates = descriptions(x, paired, scopes, valid)
    summary, overlaps, patterns = top_defaults(paired, scopes)
    atlas = Atlas(output)
    palette = dict(zip(SCOPE_NAMES.values(), sns.color_palette("colorblind", 3), strict=True))

    def profile_plot(axis):
        labels = ["Дефолт", "PAY_0 > 0", "PAY_0 ≤ 0", "PAY_0 неизвестен"]
        rows = profile.assign(
            metric=profile.pay_0.replace({"all": "Дефолт"}),
            fraction=np.where(profile.pay_0.eq("all"), profile.default_rate, profile.share_of_scope),
            scope_name=profile.scope.map(SCOPE_NAMES),
        )
        order = [f"{name} · n={int(scopes[scope].sum())}" for scope, name in SCOPE_NAMES.items()]
        rows["group"] = rows.scope_name + " · n=" + rows.scope_n.astype(str)
        sns.barplot(rows, x="metric", y="fraction", hue="group", order=labels, hue_order=order,
                    palette=list(palette.values()), errorbar=None, ax=axis)
        axis.set(xlabel="", ylabel="Доля карт в группе", ylim=(0, 1))
        axis.yaxis.set_major_formatter(PercentFormatter(1))
        axis.legend(title=None)

    def fallback_plot(axis):
        rows = fallback.assign(group=fallback.scope.map(SCOPE_NAMES))
        sns.lineplot(rows, x="k", y="fallback_rate", hue="group", palette=palette,
                     hue_order=list(palette), marker="o", errorbar=None, ax=axis)
        axis.set(xlabel="Число назначенных повторов на формат", ylabel="Доля экспертных подстановок",
                 xticks=REPEATS, ylim=(-.015, 1.015))
        axis.yaxis.set_major_formatter(PercentFormatter(1))
        axis.legend(title=None)

    def overlap_plot(axis):
        table = overlaps.loc[overlaps.scope.eq("all")].pivot(index="model", columns="other", values="tp_overlap")
        table = table.reindex(index=MODELS, columns=MODELS)
        overall = summary.loc[summary.scope.eq("all")].set_index("model").loc[list(MODELS)]
        row_labels = [f"{m} · только у него {row.exclusive_tp}" for m, row in overall.iterrows()]
        sns.heatmap(table, annot=True, fmt="d", vmin=0, cmap="Blues", ax=axis,
                    yticklabels=row_labels, cbar_kws={"label": "Обнаруженные дефолты"})
        axis.tick_params(axis="both", labelrotation=0)
        axis.set(xlabel=f"Дефолты среди первых {TOP_N} карт каждой модели",
                 ylabel=f"Все карты · n={len(paired)} · дефолтов {int(paired.y.sum())}")
        axis.text(0, -0.17, f"Во всех четырёх списках · {overall.common_to_all_tp.iloc[0]}",
                  transform=axis.transAxes, ha="left")

    save(atlas, "coverage_profile", SECTION, "Исходы и текущая просрочка по полноте ответов",
         profile, "PAY_0 размечается по исходному коду. Доли на графике используют все карты "
                  "соответствующей группы. CSV включает частоту дефолта внутри каждой категории PAY_0.",
         profile_plot)
    save(atlas, "expert_fallback", SECTION, "Экспертная подстановка по числу повторов",
         fallback, "Подстановка используется, когда в префиксе хотя бы один формат без валидного "
                   "ответа. Знаменатель указан для каждой группы. При n=0 доля отсутствует.",
         fallback_plot)
    save(atlas, "top100_overlap", SECTION, "Пересечения дефолтов в верхних 100 картах",
         overlaps, "Убывание замороженного балла, при равенстве лексикографическое возрастание "
                   "псевдо-ID. Диагональ показывает все TP модели. В CSV срезы отражают вклад "
                   "группы в общую квоту. Ранжирование внутри групп не выполняется.",
         overlap_plot, size=(10, 5))
    for name, table in (("coverage_covariates", covariates), ("top100_summary", summary),
                        ("top100_exact_membership", patterns)):
        table.to_csv(output / "tables" / f"{name}.csv", index=False)
    atlas.catalog()
    (output / "README.md").write_text(
        "# Полнота ответов и выявление дефолтов\n\n"
        "В группе «16/16» валидны все 16 подписанных слотов. «Меньше 16/16» включает "
        "каждую оставшуюся карту. Строки `all` относятся ко всей когорте. "
        "Таблица [исходных полей](tables/coverage_covariates.csv) показывает число доступных "
        "значений, частоты кодов и квантили числовых полей.\n\n"
        "[Квоты и знаменатели](tables/top100_summary.csv) используют единый для каждой модели "
        "список из 100 карт, включая экспертную подстановку. Балл сортируется по убыванию, "
        "равенства по возрастанию псевдо-ID. Доли внутри срезов используют число дефолтов "
        "в срезе для recall и число попавших в общий список карт среза для precision. "
        "[Точные комбинации](tables/top100_exact_membership.csv) показывают пересечения списков "
        "среди дефолтов, включая пропущенные всеми моделями.\n\n"
        "Полнота формируется после начала вызовов. Она может зависеть от ограничений частоты, "
        "волны отправки и валидности ответа. Срезы описательны. Наблюдаемые различия "
        "не устанавливают причину пропуска или эффект повторов. Равенства на границе "
        "квоты могут менять состав списков. Объём равенств указан в таблице квот. "
        "Малые группы и текущий PAY_0 ограничивают обобщение на новые периоды и эмитентов.\n",
        encoding="utf-8",
    )


def main():
    from research.taiwan_multi.custody import SIZE, verify

    verify()
    paired = indexed_csv(OUT / "paired_scores.csv")
    x, predictions, controls, y = [indexed_csv(path) for path in
                                    (DATA / "x.csv", OUT / "predictions.csv", OUT / "controls.csv", DATA / "y.csv")]
    if len(x) != SIZE:
        raise ValueError("Invalid released cohort size")
    require_ids(paired, x.index, "Paired scores")
    expected, _, normalized, valid = aligned(x, predictions, controls, y)
    expected = expected.join(normalized)
    pd.testing.assert_frame_equal(paired[expected.columns], expected, check_dtype=False,
                                  rtol=0, atol=1e-15, check_exact=False)
    # Use replayed values to preserve exact score ties across CSV parser versions.
    build(x, expected, valid, ATLAS_OUT.with_name("multi_coverage"))


if __name__ == "__main__":
    main()
