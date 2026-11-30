"""Blind assembly and released evaluation of the supplementary DeepSeek arm."""

import argparse
import hashlib
import json

import numpy as np
import pandas as pd

from research.evaluate import (
    EXPERT, QUOTAS, agreement, compare_auc, indexed_csv, llm_scores, metrics, require_ids, top_ids,
)
from research.taiwan.evaluation import BOOSTING, COHORTS, DATA, RESULTS, checked_pairs


MODEL = "DeepSeek V4.1 Flash Latest"
ROOT = DATA.parent.parent.resolve()
DEEPSEEK = RESULTS / "deepseek"
BASE_VALID = "llm/json/valid"
BASE = "llm/json/fallback"
SINGLE = "deepseek_single_fallback"
STRICT = "deepseek_mean_quorum3_fallback"
QUORUM_TWO = "deepseek_mean_quorum2_fallback"
VOTE = "deepseek_vote_quorum3_fallback"
CONTROLS = (EXPERT, BOOSTING, BASE)
CANDIDATES = (SINGLE, STRICT, QUORUM_TWO, VOTE)
DISPLAY = {
    EXPERT: "Экспертный балл",
    BOOSTING: "LightGBM, локальная разметка",
    BASE: "Исходный JSON-ансамбль",
    SINGLE: "DeepSeek",
    STRICT: "Среднее трёх · кворум 3",
    QUORUM_TWO: "Среднее · кворум ≥2",
    VOTE: "Доля голосов ≥0,5 · кворум 3",
}
COLORS = dict(zip((*CONTROLS, *CANDIDATES), ("#777777", "#202336", "#008a71", "#2869b7",
                                            "#d05718", "#a54287", "#a17b00")))


def _paths(cohort):
    return DEEPSEEK / f"{cohort}_scores.csv", DEEPSEEK / f"{cohort}_supplemental_scores.csv"


def score_arms(original, incoming, previous_variants):
    """Derive every supplemental score from immutable component scores."""
    require_ids(incoming, original.index, "DeepSeek scores")
    if not {"score_valid", "score_fallback", "status"}.issubset(incoming.columns):
        raise ValueError("DeepSeek score file needs id, score_valid, score_fallback and status")
    rows = incoming.reindex(original.index)
    parsed = pd.to_numeric(rows["score_valid"], errors="raise")
    fallback = pd.to_numeric(rows["score_fallback"], errors="raise")
    if rows["status"].isna().any() or rows["status"].astype(str).str.strip().eq("").any():
        raise ValueError("Missing DeepSeek response status")
    if rows["status"].astype(str).str.lower().isin({"pending", "reserved", "unattempted"}).any():
        raise ValueError("DeepSeek has unresolved rows")
    if not np.array_equal(rows["status"].eq("scored"), parsed.notna()):
        raise ValueError("DeepSeek terminal status and valid score disagree")
    if not parsed.dropna().between(0, 1).all() or not fallback.between(0, 1).all():
        raise ValueError("DeepSeek scores must be in [0, 1]")
    expert = original[EXPERT]
    if not expert.between(0, 1).all() or not np.allclose(fallback, parsed.fillna(expert), atol=1e-12, rtol=0):
        raise ValueError("Unexpected DeepSeek fallback or expert score")

    names = [name for name in previous_variants if name.endswith("/json")]
    if len(names) != 2:
        raise ValueError("Expected exactly two original JSON components")
    columns = [f"llm/{name}/valid" for name in names]
    if not all(original[name].dropna().between(0, 1).all() for name in columns):
        raise ValueError("Original component score outside [0, 1]")
    values = original[columns].assign(deepseek=parsed)
    valid_n = values.notna().sum(axis=1)
    mean = values.mean(axis=1)
    spread = values.max(axis=1) - values.min(axis=1)
    vote = values.ge(.5).mean(axis=1).where(valid_n.eq(3))
    data = pd.DataFrame({
        "deepseek_status": rows["status"].astype(str),
        "deepseek_single_valid": parsed,
        SINGLE: fallback,
        "deepseek_prior_a_valid": values.iloc[:, 0],
        "deepseek_prior_b_valid": values.iloc[:, 1],
        "deepseek_n_valid": valid_n,
        "deepseek_spread_valid": spread.where(valid_n.eq(3)),
        "deepseek_mean_quorum3_valid": mean.where(valid_n.eq(3)),
        STRICT: mean.where(valid_n.eq(3)).fillna(expert),
        "deepseek_mean_quorum2_valid": mean.where(valid_n.ge(2)),
        QUORUM_TWO: mean.where(valid_n.ge(2)).fillna(expert),
        "deepseek_vote_quorum3_valid": vote,
        VOTE: vote.fillna(expert.ge(.5).astype(float)),
    }, index=original.index)
    return data


def build_blind_supplement(cohort, output=None):
    """Assemble supplemental scores without opening any outcome files."""
    from research.taiwan.seal import write_once

    size, runner, previous_variants, old_predictions = COHORTS[cohort]
    split = indexed_csv(DATA / "splits.csv")
    expected = split.index[split["split"].eq(cohort)]
    if len(expected) != size:
        raise ValueError(f"{cohort}: expected {size} IDs")
    original = llm_scores(RESULTS / old_predictions, runner=runner, variants=previous_variants)
    old_ml = indexed_csv(RESULTS / "ml" / f"scores_{cohort}.csv")
    require_ids(original, expected, "Original JSON and text score manifest")
    require_ids(old_ml, expected, "Expert score manifest")
    if not np.allclose(original["llm_expert"], old_ml[EXPERT], atol=1e-12, rtol=0):
        raise ValueError("Cross-backend expert score differs")
    incoming, existing = _paths(cohort)
    original = original.join(old_ml[[EXPERT]])
    result = score_arms(original, indexed_csv(incoming), previous_variants)
    write_once(output or existing, result.to_csv())
    return result


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _bindings(freeze, cohort):
    paths = _paths(cohort)
    for path in paths:
        key = path.resolve().relative_to(ROOT).as_posix()
        if freeze["files"].get(key) != _sha(path):
            raise ValueError(f"{key} was not verified against the pre-release freeze")
    return {path.as_posix(): _sha(path) for path in paths}


def _datasets(frame):
    all_valid = frame["deepseek_n_valid"].eq(3) & frame[BASE_VALID].notna()
    return {"whole": frame, "common_valid": frame.loc[all_valid]}


def _statistics(frame, cohort):
    summary, curves, quotas, pairs, agreements, cases = [], [], [], [], [], []
    for scope, rows in _datasets(frame).items():
        if rows.y.nunique() != 2:
            summary.append({"scope": scope, "n": len(rows), "events": int(rows.y.sum()),
                            "status": "insufficient_outcomes"})
            continue
        scope_key = f"{cohort}_deepseek_{scope}"
        for name in (*CONTROLS, *CANDIDATES):
            estimates, curve, by_quota = metrics(rows.y.to_numpy(), rows[name].to_numpy(),
                                                 rows.index.to_numpy(dtype=str))
            summary.append({"scope": scope, "model": name, **estimates})
            curves.append(curve.assign(scope=scope, model=name))
            quotas.extend({"scope": scope, "model": name, **row} for row in by_quota)
        pairs.extend(compare_auc(rows, SINGLE, CONTROLS, scope_key))
        pairs.extend(compare_auc(rows, STRICT, (*CONTROLS, SINGLE), scope_key))
        for candidate in (QUORUM_TWO, VOTE):
            pairs.extend(compare_auc(rows, candidate, (*CONTROLS, SINGLE, STRICT), scope_key))
        agreements.extend({"scope": scope, **row} for row in agreement(rows, [*CONTROLS, *CANDIDATES]))
        for quota in QUOTAS:
            for candidate, control in ((STRICT, BASE), (STRICT, BOOSTING), (SINGLE, EXPERT)):
                high_c = top_ids(rows[candidate], quota)
                high_b = top_ids(rows[control], quota)
                for kind, ids in (("candidate_only", high_c.difference(high_b)), ("control_only", high_b.difference(high_c))):
                    for ident in ids:
                        r = rows.loc[ident]
                        cases.append({"scope": scope, "quota": quota, "candidate": candidate, "control": control,
                                      "id": ident, "selection": kind, "y": int(r.y),
                                      "candidate_score": r[candidate], "control_score": r[control],
                                      "valid_components": int(r.deepseek_n_valid), "status": r.deepseek_status})
    return {
        "metrics": pd.DataFrame(summary),
        "curves": pd.concat(curves, ignore_index=True) if curves else pd.DataFrame(),
        "quotas": pd.DataFrame(quotas),
        "paired": pd.DataFrame(pairs),
        "agreement": pd.DataFrame(agreements),
        "cases": pd.DataFrame(cases),
    }


def _coverage(frame):
    definitions = {
        SINGLE: frame["deepseek_single_valid"].notna(),
        BASE: frame[BASE_VALID].notna(),
        STRICT: frame["deepseek_n_valid"].eq(3),
        QUORUM_TWO: frame["deepseek_n_valid"].ge(2),
        VOTE: frame["deepseek_n_valid"].eq(3),
    }
    data = []
    for model, valid in definitions.items():
        for mask, label in ((pd.Series(True, index=frame.index), "all"), (frame.y.eq(0), "0"), (frame.y.eq(1), "1")):
            denom = int(mask.sum())
            n_valid = int((valid & mask).sum())
            data.append({"model": model, "outcome": label, "n": denom, "valid_n": n_valid,
                         "valid_fraction": n_valid / denom if denom else np.nan, "fallback_n": denom - n_valid})
    return pd.DataFrame(data)


def _operations(cohort, ids):
    source = DEEPSEEK / f"cost_latency_{cohort}.csv"
    if not source.exists():
        return {}, None
    data = pd.read_csv(source)
    if data.empty:
        return {"operations": data}, source
    identity = "observation_id" if "observation_id" in data.columns else "id"
    if not {identity, "cost_rub", "latency_ms", "status"}.issubset(data.columns):
        raise ValueError(f"{source}: no usable operations schema")
    if not data[identity].isin(ids).all() or data[identity].duplicated().any():
        raise ValueError(f"{source}: unexpected or repeated operation ID")
    fields = [identity, "status", "cost_rub", "latency_ms", "billing_verified", "reserved_micro_rub",
              "returned_model", "provider", "resolved_snapshot", "request_id", "input_hash",
              "prompt_tokens", "output_tokens"]
    data = data.loc[:, [name for name in fields if name in data]].copy()
    verified = data["billing_verified"].fillna(False).astype(str).str.lower().eq("true") if "billing_verified" in data else pd.Series(
        False, index=data.index,
    )
    receipts_path = DEEPSEEK / "receipts_reconciled.json"
    if "request_id" in data and receipts_path.exists():
        receipts = json.loads(receipts_path.read_text(encoding="utf-8"))
        matched_costs = pd.to_numeric(data["request_id"].map(
            {key: receipt["total_cost_rub"] for key, receipt in receipts.items()}
        ), errors="raise")
        actual = pd.to_numeric(data["cost_rub"], errors="raise")
        verified |= matched_costs.notna() & np.isclose(
            matched_costs.to_numpy(dtype=float, na_value=np.nan),
            actual.to_numpy(dtype=float, na_value=np.nan), atol=1e-12, rtol=0,
        )
    data["cost_verified"] = verified
    for column in ("cost_rub", "latency_ms"):
        data[column] = pd.to_numeric(data[column], errors="raise")
        if not (data[column].dropna().ge(0) & np.isfinite(data[column].dropna())).all():
            raise ValueError(f"{source}: invalid {column}")
    rows = []
    groups = [("all", "all", data)]
    groups.extend(("all", status, group) for status, group in data.groupby("status"))
    if "provider" in data.columns:
        groups.extend((provider, "all", group) for provider, group in data.groupby("provider"))
    for provider, status, group in groups:
        latency, cost = group["latency_ms"], group["cost_rub"]
        verified_cost = cost[group["cost_verified"]]
        reserve = group.get("reserved_micro_rub", pd.Series(np.nan, index=group.index))
        unknown = ~group["cost_verified"]
        rows.append({
            "provider": provider, "status": status, "attempts": len(group), "ids": group[identity].nunique(),
            "reported_cost_n": cost.count(), "reported_cost_total_rub": cost.sum(min_count=1),
            "verified_cost_n": verified_cost.count(), "verified_cost_total_rub": verified_cost.sum(min_count=1),
            "unknown_charge_n": int(unknown.sum()),
            "unverified_reserved_rub": reserve[unknown].sum(min_count=1) / 1e6,
            "verified_cost_average_rub": verified_cost.mean(), "latency_n": latency.count(),
            "latency_p50_ms": latency.median(), "latency_p90_ms": latency.quantile(.9),
            "latency_p95_ms": latency.quantile(.95),
        })
    return {"operations": data, "operations_summary": pd.DataFrame(rows)}, source


def _plots(cohort, tables, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns
    from research.taiwan.eda_atlas import Atlas

    atlas = Atlas(out)
    sns.set_theme(style="whitegrid", font="DejaVu Sans", font_scale=.94)
    section = "DeepSeek · " + cohort
    for (scope, curve), rows in tables["curves"].groupby(["scope", "curve"]) if len(tables["curves"]) else ():
        sizes = tables["metrics"].loc[tables["metrics"]["scope"].eq(scope)].iloc[0]
        fig, ax = plt.subplots(figsize=(8.8, 5), layout="constrained")
        for name, part in rows.groupby("model", sort=False):
            ax.plot(part["x"], part["y"], color=COLORS[name], label=DISPLAY[name], alpha=.84)
        if curve == "roc":
            ax.plot([0, 1], [0, 1], color="#7f7f7f", ls=":", lw=1)
            ax.set(xlabel="Доля ложных срабатываний", ylabel="Доля найденных событий")
        else:
            ax.axhline(sizes["event_rate"], color="#7f7f7f", ls=":", lw=1)
            ax.set(xlabel="Полнота", ylabel="Точность")
        readable = "вся когорта" if scope == "whole" else "общие валидные ответы"
        title = f"{curve.upper()} · {readable}"
        ax.set(title=f"{cohort} · {title} · n={int(sizes['n']):,}, событий {int(sizes['events']):,}")
        ax.legend(loc="best", fontsize=8)
        atlas.save(fig, f"{cohort}_{scope}_{curve}", section, title, rows,
                   "Сопоставление на одних ID. LightGBM использует локальную разметку.")
    pairs = tables["paired"]
    if "delta_auc" in pairs:
        rows = pairs.loc[pairs["candidate"].isin([SINGLE, STRICT]) & pairs["delta_auc"].notna()].copy()
        rows["contrast"] = rows["candidate"].map(DISPLAY) + " − " + rows["control"].map(DISPLAY)
        fig, ax = plt.subplots(figsize=(10.6, 6), layout="constrained")
        order = list(rows["contrast"].drop_duplicates())
        position = dict(zip(order, range(len(order))))
        for i, (scope, part) in enumerate(rows.groupby("scope", sort=False)):
            part = part.copy()
            part["pos"] = part["contrast"].map(position) + (i - .5) * .23
            ax.errorbar(part["delta_auc"], part["pos"],
                        xerr=np.maximum(0, [part["delta_auc"] - part["ci_low"], part["ci_high"] - part["delta_auc"]]),
                        fmt="o", capsize=3, label=scope)
        ax.axvline(0, ls="--", color="#777777", lw=1)
        ax.set(yticks=range(len(order)), yticklabels=order, xlabel="Парная разница ROC-AUC",
               title=f"{cohort} · парные сравнения и 95%-е интервалы")
        ax.legend()
        atlas.save(fig, f"{cohort}_paired_auc", section, "Парные разницы ROC-AUC", rows,
                   "2000 перевыборок групп. Whole использует зафиксированный fallback, common_valid использует одинаковые ID.")
    quotas = tables["quotas"]
    if len(quotas):
        rows = quotas.loc[quotas["scope"].eq("whole")]
        fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.7), layout="constrained")
        for name, group in rows.groupby("model", sort=False):
            a.plot(group["quota"], group["lift"], marker="o", color=COLORS[name], label=DISPLAY[name])
            b.plot(group["quota"], group["capture"], marker="o", color=COLORS[name])
        a.set(title="Лифт", xlabel="Верхняя доля риска", ylabel="Кратность портфельной доле событий")
        b.set(title="Охват событий", xlabel="Верхняя доля риска", ylabel="Доля всех событий в квоте")
        a.axhline(1, color="#777777", lw=1, ls=":")
        a.legend(fontsize=7)
        fig.suptitle(f"{cohort} · приоритизация на квотах 5%, 10%, 20%")
        atlas.save(fig, f"{cohort}_quotas", section, "Охват и лифт на фиксированных квотах", rows,
                   "При равных скорингах порядок по ID. Таблица включает выбранные объёмы и события.")
    cover = tables["coverage"]
    fig, ax = plt.subplots(figsize=(8.9, 4.8), layout="constrained")
    names = list(cover["model"].unique())
    for i, (label, part) in enumerate(cover.groupby("outcome", sort=False)):
        scores = part.set_index("model").reindex(names)
        ax.barh(np.arange(len(names)) + (i - 1) * .23, scores["valid_fraction"], height=.21, label=label)
    ax.set(yticks=range(len(names)), yticklabels=[DISPLAY[name] for name in names], xlim=(0, 1.03),
           xlabel="Доля с валидным результатом", title=f"{cohort} · доступность без экспертного fallback")
    ax.legend(title="Исход")
    atlas.save(fig, f"{cohort}_coverage", section, "Охват по исходу и правилам", cover,
               "Валидность определяется до просмотра исхода. Для каждой группы приведён знаменатель.")
    table = tables["agreement"]
    if len(table):
        fig, axs = plt.subplots(1, 2, figsize=(11.2, 5), layout="constrained")
        subset = table.loc[table["quota"].eq(.10) & table["scope"].eq("common_valid")]
        if len(subset):
            names = list(DISPLAY)
            for ax, value, title, vmin in zip(
                axs, ("spearman", "top_k_overlap"), ("Корреляция Spearman", "Совпадение верхних 10%"), (-1, 0),
            ):
                mat = pd.DataFrame(np.eye(len(names)), index=names, columns=names)
                for row in subset.itertuples():
                    field = getattr(row, value)
                    mat.loc[row.left, row.right] = mat.loc[row.right, row.left] = field
                short = ["Эксперт", "LightGBM", "JSON ×2", "DeepSeek", "Сред. 3", "Сред. ≥2", "Голоса"]
                sns.heatmap(mat, ax=ax, annot=True, fmt=".2f", cmap="vlag" if vmin < 0 else "Blues",
                            vmin=vmin, vmax=1, xticklabels=short, yticklabels=short,
                            cbar=False, annot_kws={"fontsize": 8})
                ax.set_title(title)
                ax.tick_params(axis="x", labelrotation=42)
            fig.suptitle(f"{cohort} · согласие на общем валидном наборе, n={int(subset.n_common.iloc[0]):,}")
            atlas.save(fig, f"{cohort}_agreement", section, "Согласие и пересечение верхней квоты", subset,
                       "Парная корреляция и пересечение 10% наиболее рискованных IDs на одинаковом наборе.")
        else:
            plt.close(fig)
    operations = tables.get("operations")
    if operations is not None and len(operations):
        for column, title, xlabel in (
            ("latency_ms", "Задержка DeepSeek", "Миллисекунды"),
            ("cost_rub", "Подтверждённая стоимость вызова DeepSeek", "Рубли"),
        ):
            valid = operations[column].notna()
            if column == "cost_rub":
                valid &= operations["cost_verified"]
            rows = operations.loc[valid, ["status", column]]
            if rows.empty:
                continue
            fig, ax = plt.subplots(figsize=(8, 4.4), layout="constrained")
            for status, part in rows.groupby("status"):
                levels = np.sort(part[column])
                ax.step(levels, np.arange(1, len(levels) + 1) / len(levels),
                        label=f"{status} · n={len(levels)}", where="post")
            ax.set(title=f"{cohort} · {title}", xlabel=xlabel, ylabel="Накопленная доля")
            ax.legend(fontsize=8)
            atlas.save(fig, f"{cohort}_{column}", section, title, rows,
                       "По завершённым обращениям с доступным значением. Базовые модели могут иметь иной backend.")
    atlas.catalog()


def evaluate_supplement(cohort, freeze):
    binding = _bindings(freeze, cohort)
    base = checked_pairs(cohort)
    _, _, original_variants, _ = COHORTS[cohort]
    raw_path, supplement_path = _paths(cohort)
    blind = indexed_csv(supplement_path)
    expected = score_arms(base, indexed_csv(raw_path), original_variants)
    pd.testing.assert_frame_equal(
        expected, blind, check_dtype=False, check_exact=False, rtol=1e-12, atol=1e-12,
    )
    frame = base.join(blind)
    tables = _statistics(frame, cohort)
    tables["coverage"] = _coverage(frame)
    tables["statuses"] = frame.groupby("deepseek_status")["y"].agg(n="size", events="sum").reset_index()
    operations, operations_path = _operations(cohort, frame.index)
    tables.update(operations)
    out = RESULTS / "evaluation" / cohort
    out.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(out / f"deepseek_{name}.csv", index=False)
    frame[[*CONTROLS, BASE_VALID, "group", "y", *blind.columns]].to_csv(out / "deepseek_paired_scores.csv")
    metadata = {
        "cohort": cohort, "deepseek_model": MODEL,
        "deepseek_snapshot": "deepseek/deepseek-v4.1-flash-1017",
        "deepseek_routes_observed": tables["operations"]["provider"].value_counts().to_dict()
        if "operations" in tables and "provider" in tables["operations"] else None,
        "deepseek_representation": "Same 80 application facts as the frozen JSON representation, variant-specific system prompt",
        "original_backend": COHORTS[cohort][1],
        "original_json_variants": [name for name in original_variants if name.endswith("/json")],
        "common_valid": "Valid DeepSeek and both original JSON component responses on shared IDs",
        "strict": "Three valid scores, arithmetic mean; otherwise expert score",
        "quorum_two": "Mean of available scores if at least two valid, otherwise expert score",
        "vote": "Fraction of three valid scores >=0.5; otherwise indicator expert >=0.5",
        "status": "Supplementary comparison, distinct from the original protocol",
        "group_bootstrap": "95% percentile interval with 2,000 draws on fixed paired scores",
        "score_files_sha256": binding,
    }
    if operations_path is not None:
        operations_hash = _sha(operations_path)
        key = operations_path.resolve().relative_to(ROOT).as_posix()
        metadata["operations"] = {"path": key, "sha256": operations_hash,
                                  "pre_release_frozen": freeze["files"].get(key) == operations_hash}
    (out / "deepseek_metadata.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    _plots(cohort, tables, RESULTS / "atlas" / "deepseek" / cohort)


def _catalog():
    root = RESULTS / "atlas" / "deepseek"
    parts = []
    for cohort in COHORTS:
        path = root / cohort / "catalog.csv"
        if path.exists():
            table = pd.read_csv(path)
            table["file"] = cohort + "/" + table["file"]
            table["data"] = cohort + "/" + table["data"]
            parts.append(table)
    if parts:
        pd.concat(parts, ignore_index=True).to_csv(root / "catalog.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["blind", "evaluate"])
    parser.add_argument("--cohort", choices=COHORTS)
    args = parser.parse_args()
    if args.command == "blind":
        for cohort in [args.cohort] if args.cohort else COHORTS:
            build_blind_supplement(cohort)
        return
    from research.taiwan.seal import verify

    freeze = verify(require_release=True)
    for cohort in [args.cohort] if args.cohort else COHORTS:
        evaluate_supplement(cohort, freeze)
    _catalog()


if __name__ == "__main__":
    main()
