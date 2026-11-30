"""Build the released Taiwan LightGBM SHAP atlas on the raw-margin scale."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from research.evaluate import indexed_csv, require_ids
from research.taiwan.features import BILL_COLUMNS, FEATURE_GROUPS, PAYMENT_COLUMNS, STATUS_COLUMNS

ML = Path("results/taiwan/ml")
OUT = Path("results/taiwan/atlas/shap")
Y_PATH = Path("data/taiwan/sealed/holdout_y.csv")
COLOR = {0: "#326b93", 1: "#ad493c"}
GROUPS = {
    "delinquency": "Задержка", "utilization": "Использование лимита",
    "repayment": "Погашение", "trailing_reference": "Предыдущая медиана",
}


class Atlas:
    def __init__(self, path):
        self.path = path
        self.catalog = []
        (path / "plots").mkdir(parents=True, exist_ok=True)
        (path / "data").mkdir(parents=True, exist_ok=True)

    def save_data(self, key, frame):
        name = f"data/{key}.csv"
        frame.to_csv(self.path / name, index=False)
        return name

    def save_figure(self, fig, section, key, title, source, description, vector=False):
        for extension in (("png", "svg") if vector else ("png",)):
            filename = f"plots/{key}.{extension}"
            fig.savefig(self.path / filename, dpi=145, bbox_inches="tight")
            self.catalog.append({"section": section, "title": title, "file": filename,
                                 "data": source, "description": description})
        plt.close(fig)


def prepared(saved, scores, y, atlas):
    ids = pd.Index(saved["ids"], dtype="string", name="id")
    require_ids(scores, ids, "Frozen scores")
    require_ids(y, ids, "Released outcomes")
    if set(y.y.unique()) != {0, 1} or not ids.is_unique:
        raise ValueError("Both classes and unique ID required")
    labels = y.loc[ids, "y"].to_numpy()
    values, base_vector, features = saved["values"], saved["base"], saved["feature_values"]
    names = saved["feature_names"].tolist()
    base = float(base_vector[0])
    margins = scores.loc[ids, "boosting_tuned"].to_numpy()
    error = float(np.max(np.abs(base_vector + values.sum(axis=1) - margins)))
    if error > 1e-8 or not np.allclose(base_vector, base, atol=1e-12, rtol=0):
        raise ValueError("SHAP base or additivity check failed")
    order = np.argsort(-np.abs(values).mean(axis=0), kind="stable")
    wide = pd.DataFrame({"id": ids, "y": labels, "base": base, "raw_margin": margins})
    wide.to_csv(atlas.path / "data" / "observations.csv", index=False)
    for name, array in (("contributions", values), ("feature_values", features)):
        pd.DataFrame(array, columns=names).assign(id=ids, y=labels).to_csv(
            atlas.path / "data" / f"{name}.csv", index=False)
    return ids, labels, base, margins, values, features, names, order, error


def plot_summaries(atlas, ids, y, base, margins, values, features, names, order):
    top, rest = order[:20], order[20:]
    titles = [names[i] for i in top]
    effects = values[:, top]
    # Restrict the beeswarm to 20 individual effects to keep labels readable.
    # Grouping the tail is reserved for the decision plot, which remains additive.
    decision_titles = titles + ["Остальные признаки"]
    paths = np.column_stack([effects, values[:, rest].sum(axis=1)])
    max_bee = max(np.abs(effects).max() * 1.04, .01)
    choices = {}
    ranges = [np.array([base])]
    for label in (0, 1):
        pool = np.flatnonzero(y == label)
        atypical = pool[np.lexsort((ids[pool].to_numpy(dtype=str), margins[pool] * (1 if label else -1)))][:24]
        typical = pool[np.lexsort((ids[pool].to_numpy(dtype=str),
                                   np.abs(margins[pool] - np.median(margins[pool]))))]
        typical = typical[~np.isin(typical, atypical)][:24]
        chosen = np.r_[atypical, typical]
        choices[label] = (pool, chosen, ["Крайний риск"] * len(atypical) + ["Возле медианы"] * len(typical))
        ranges.append(base + np.cumsum(paths[chosen, ::-1], axis=1).ravel())
    flow = np.concatenate(ranges)
    pad = max(.01, np.ptp(flow) * .05)
    decision_xlim = (float(flow.min() - pad), float(flow.max() + pad))
    percentile = pd.DataFrame(features[:, top]).rank(pct=True).to_numpy()
    bee_source = atlas.save_data("beeswarm_points", pd.DataFrame({
        "id": np.repeat(ids.to_numpy(dtype=str), len(top)), "y": np.repeat(y, len(top)),
        "feature": np.tile(titles, len(ids)), "raw_value": features[:, top].ravel(),
        "feature_percentile": percentile.ravel(), "shap": effects.ravel(),
    }))
    for label, (pool, chosen, roles) in choices.items():
        np.random.seed(20261130)
        explanation = shap.Explanation(values=effects[pool], data=percentile[pool],
                                       base_values=np.full(len(pool), base), feature_names=titles)
        axis = shap.plots.beeswarm(explanation, order=np.arange(len(top)), max_display=len(top),
                                  show=False, color_bar_label="Процентиль признака в общей выборке")
        for collection in axis.collections:
            collection.set_clim(0, 1)
        axis.set(xlim=(-max_bee, max_bee), xlabel="Вклад в исходный балл LightGBM",
                 title=f"SHAP beeswarm, фактический y={label} · n={len(pool)}")
        atlas.save_figure(axis.figure, "SHAP по классам", f"beeswarm_y{label}",
                          f"Beeswarm · y={label}", bee_source,
                          "Двадцать признаков, порядок по общей средней абсолютной величине SHAP. Цвет — процентиль факта.",
                          vector=True)
        plt.figure()
        shap.decision_plot(base, paths[chosen], feature_names=decision_titles,
                           feature_order=np.arange(len(decision_titles))[::-1], xlim=decision_xlim,
                           feature_display_range=slice(None, None, -1), show=False)
        axis = plt.gca()
        axis.set(xlabel="Исходный балл LightGBM",
                 title=f"SHAP decision, фактический y={label} · {len(chosen)} из {len(pool)}")
        table = pd.DataFrame(paths[chosen], columns=decision_titles).assign(
            id=ids[chosen], y=label, role=roles, raw_margin=margins[chosen], base=base)
        path = atlas.save_data(f"decision_y{label}", table)
        atlas.save_figure(axis.figure, "SHAP по классам", f"decision_y{label}",
                          f"Decision plot · y={label}", path,
                          "До 24 крайних оценок и до 24 оценок около медианы класса. Сумма остальных признаков сохраняет аддитивность.",
                          vector=True)
    return {"beeswarm_xlim": [-max_bee, max_bee], "decision_xlim": decision_xlim,
            "decision_coverage": {str(k): {"class_n": len(v[0]), "plot_n": len(v[1])} for k, v in choices.items()}}


def unit(name):
    if name.startswith(("BILL_AMT", "PAY_AMT")) or name == "LIMIT_BAL":
        return "NTD"
    if name in STATUS_COLUMNS:
        return "код статуса"
    if "_count_" in name or name == "delay_cures_5t":
        return "число эпизодов"
    if name.startswith("delay_"):
        return "месяцы"
    if name == "util_slope_6m":
        return "доля лимита в месяц"
    return "отношение или разность отношений"


def dependence(atlas, ids, y, values, features, names, order):
    selected, candidates = order[:8], order[:25]
    ranked = pd.DataFrame(features[:, candidates], columns=[names[i] for i in candidates])
    correlations = ranked.corr(method="spearman").abs()
    for position in selected:
        primary = names[position]
        by_corr = correlations[primary].drop(primary).dropna()
        alternate = by_corr.idxmax() if len(by_corr) else names[next(i for i in candidates if i != position)]
        color_position = names.index(alternate)
        table = pd.DataFrame({"id": ids, "y": y, "feature_value": features[:, position],
                              "shap": values[:, position], "color_value": features[:, color_position],
                              "color_percentile": pd.Series(features[:, color_position]).rank(pct=True)})
        source = atlas.save_data(f"dependence_{primary}", table)
        fig, axes = plt.subplots(1, 2, sharex=True, sharey=True, figsize=(12.5, 4.5),
                                 layout="constrained")
        for label, axis in zip((0, 1), axes, strict=True):
            part = table.loc[table.y.eq(label) & table.feature_value.notna()]
            with_color = part.loc[part.color_percentile.notna()]
            axis.scatter(part.feature_value, part.shap, s=12, c="#a7adb3", alpha=.4)
            points = axis.scatter(with_color.feature_value, with_color.shap, c=with_color.color_percentile,
                                  cmap="viridis", vmin=0, vmax=1, s=17, alpha=.72)
            axis.axhline(0, lw=.7, color="#7b8390")
            axis.set(title=f"y={label} · {len(part)} из {int((y == label).sum())} с наблюдением",
                     xlabel=f"{primary} · {unit(primary)}")
        fig.colorbar(points, ax=axes, label=f"Процентиль {alternate} на общих ID")
        axes[0].set_ylabel("Вклад в исходный балл LightGBM")
        fig.suptitle(f"Вклад и наблюдаемое значение · {primary}")
        atlas.save_figure(fig, "Зависимости вкладов", f"dependence_{primary}", f"Зависимость · {primary}", source,
                          "Общие оси; цвет — наблюдаемый факт с наибольшей абсолютной корреляцией Спирмена среди 25 важных признаков. Серый — нет факта цвета.")


def family_tables(atlas, y, values, names):
    membership = {name: GROUPS[group] for group, members in FEATURE_GROUPS.items() for name in members}
    membership.update({name: "Задержка" for name in STATUS_COLUMNS})
    membership.update({name: "Использование лимита" for name in (*BILL_COLUMNS, "LIMIT_BAL")})
    membership.update({name: "Погашение" for name in PAYMENT_COLUMNS})
    rows = []
    for family in dict.fromkeys(membership.get(name, "Прочее") for name in names):
        columns = [i for i, name in enumerate(names) if membership.get(name, "Прочее") == family]
        for label in (0, 1):
            subset = values[y == label][:, columns]
            net = subset.sum(axis=1)
            rows.append({"family": family, "y": label, "n": len(net), "features": len(columns),
                         "mean_net": net.mean(), "mean_abs_net": np.abs(net).mean(),
                         "mean_sum_abs": np.abs(subset).sum(axis=1).mean()})
    table = pd.DataFrame(rows)
    source = atlas.save_data("family_contributions", table)
    labels = table.family.unique()
    for column, heading in (("mean_net", "Средний чистый вклад"),
                            ("mean_abs_net", "Средний модуль чистого вклада"),
                            ("mean_sum_abs", "Средняя сумма модулей вкладов")):
        fig, axis = plt.subplots(figsize=(11, 4), layout="constrained")
        for label in (0, 1):
            part = table.loc[table.y.eq(label)]
            x = np.arange(len(labels)) + (label - .5) * .31
            axis.bar(x, part[column], .28, color=COLOR[label], label=f"y={label}, n={part.n.iloc[0]}")
        axis.set_xticks(np.arange(len(labels)), labels, rotation=10, ha="right")
        axis.set(ylabel="Исходный балл LightGBM", title=heading)
        axis.axhline(0, color="#666", lw=.8)
        axis.legend()
        atlas.save_figure(fig, "Финансовые семейства", column, heading, source,
                          "Вклады сгруппированы по финансовому смыслу. Коррелированные признаки могут делить вклад.")


def waterfalls(atlas, ids, y, base, margins, values, features, names):
    order = np.lexsort((ids.to_numpy(dtype=str), -margins))
    flagged = np.zeros(len(ids), dtype=bool)
    count = int(np.ceil(.10 * len(ids)))
    flagged[order[:count]] = True
    cutoff = float(margins[order[count - 1]])
    selected = []
    definitions = ((1, True, "TP", "Пойманный дефолт"), (0, True, "FP", "Ложное срабатывание"),
                   (1, False, "FN", "Пропущенный дефолт"), (0, False, "TN", "Верный отрицательный"))
    for number, (label, decision, code, label_text) in enumerate(definitions, start=1):
        pool = np.flatnonzero((y == label) & (flagged == decision))
        if not len(pool):
            selected.append({"number": number, "case": code, "y": label, "eligible_n": 0})
            continue
        ordering = np.lexsort((ids[pool].to_numpy(dtype=str), -np.abs(margins[pool] - cutoff)))
        i = pool[ordering[0]]
        summary = {"number": number, "case": code, "id": ids[i], "y": label, "eligible_n": len(pool),
                   "raw_margin": margins[i], "quota_boundary": cutoff, "base": base,
                   "gap_to_boundary": margins[i] - cutoff}
        selected.append(summary)
        table = pd.DataFrame({"feature": names, "feature_value": features[i], "shap": values[i],
                              "direction": np.where(values[i] > 0, "выше", np.where(values[i] < 0, "ниже", "ноль"))})
        source = atlas.save_data(f"waterfall_{code.lower()}", table.assign(**summary))
        explanation = shap.Explanation(values=values[i], base_values=base,
                                       data=features[i], feature_names=names)
        axis = shap.plots.waterfall(explanation, max_display=14, show=False)
        fig = axis.figure
        fig.suptitle(f"№ {number} · {label_text} ({code}) · y={label}\n"
                     f"Баллы: {margins[i]:.3f}, граница квоты: {cutoff:.3f}", y=1.07,
                     fontsize=13, fontweight="bold")
        atlas.save_figure(fig, "Индивидуальные решения", f"waterfall_{code.lower()}",
                          f"№ {number} · {label_text} ({code})", source,
                          "Крайний разрыв с границей отбора 10% внутри данной клетки. Равный разрыв разрешается по ID.",
                          vector=True)
    atlas.save_data("waterfall_selection", pd.DataFrame(selected))


def render(saved, scores, y, path):
    atlas = Atlas(path)
    ids, labels, base, margins, effects, features, names, order, error = prepared(saved, scores, y, atlas)
    summary = plot_summaries(atlas, ids, labels, base, margins, effects, features, names, order)
    dependence(atlas, ids, labels, effects, features, names, order)
    family_tables(atlas, labels, effects, names)
    waterfalls(atlas, ids, labels, base, margins, effects, features, names)
    pd.DataFrame(atlas.catalog).to_csv(path / "catalog.csv", index=False)
    (path / "metadata.json").write_text(json.dumps({
        "n": len(ids), "events": int(labels.sum()), "scale": "positive-class LightGBM raw margin",
        "base": base, "max_additivity_error": error, "feature_order": [names[i] for i in order],
        "reference": "LightGBM training-path-dependent TreeSHAP reference",
        **summary,
    }, ensure_ascii=False, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    from research.taiwan.seal import verify

    verify(require_release=True)
    with np.load(ML / "shap_holdout.npz") as saved:
        render(saved, indexed_csv(ML / "scores_holdout.csv"), indexed_csv(Y_PATH), args.out)


if __name__ == "__main__":
    main()
