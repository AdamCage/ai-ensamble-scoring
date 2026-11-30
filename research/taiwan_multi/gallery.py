"""Integrate the reviewed 4×4 cohort into the existing offline reader and registry."""
import json
from pathlib import Path

import pandas as pd

from research.taiwan import atlas_index
from research.taiwan.prepare import ROOT, digest
from research.taiwan_multi.atlas import specifications
from research.taiwan_multi.custody import RELEASE, STORE, verify

COHORT = "multi"
LABEL = "1 000 карт · по четыре повтора четырёх форматов"
ATLAS = STORE.parent / "atlas"
FAMILIES = {
    "expert": "fresh_expert", "boosting": "boost", "boosting_full": "boost",
    "logistic": "logit", "logistic_full": "logit",
}
REGISTRY_ENTRIES = (
    ("multi_design", "План четырёх прямых форматов и четырёх повторов", "registration.json"),
    ("multi_repeats", "Качество на общей и полной подвыборках", "metrics.csv"),
    ("multi_double_mean", "Парные эффекты усреднения повторов и форматов", "paired.csv"),
    ("multi_coverage", "Валидные ответы и доли подстановки", "coverage.csv"),
    ("multi_operations", "Стоимость и сроки выполнения", "runtime.json"),
    ("multi_independent_review", "Независимый пересчёт результатов", "post_review.json"),
)


def reader_records(store, atlas):
    _, names = specifications()
    ranking = pd.read_csv(store / "metrics.csv")
    thresholds = pd.read_csv(store / "thresholds.csv")
    coverage = pd.read_csv(store / "coverage.csv").set_index("model").coverage
    fields = ranking[["scope", "model", "n", "events", "auc", "ap", "pr_auc"]].rename(
        columns={"n": "metric_n", "events": "metric_events"})
    joined = thresholds.merge(fields, on=["scope", "model"], validate="many_to_one")
    if len(joined) != len(thresholds) or not joined.n.eq(joined.metric_n).all() or not joined.events.eq(
        joined.metric_events
    ).all():
        raise ValueError("Threshold and ranking populations differ")
    recorded = set(joined.loc[joined.scope.eq("all"), "model"])
    if recorded != set(names):
        raise ValueError("Reader expected all frozen score policies and prefixes")
    outcomes = set(joined.scope.unique())
    if not outcomes <= {"all", "all16_valid"}:
        raise ValueError("Unexpected reader scope")
    rows = []
    for row in joined.to_dict("records"):
        model, scope = row["model"], row["scope"]
        pr = f"multi/figures/reader_pr_{model}.png"
        dist = f"multi/figures/reader_distribution_{model}.png"
        if not (atlas / pr).is_file() or not (atlas / dist).is_file():
            raise ValueError(f"Missing real model figures for {model}")
        row.update(
            family=FAMILIES.get(model, "deepseek"), cohort=COHORT, form=names[model], model=names[model],
            scope=scope, groups=row["n"], coverage=float(coverage.loc[model]) if scope == "all" else 1.0,
            base="../multi/", table_name="thresholds.csv", matrix_name="matrices.csv", ci_table="paired.csv",
            pr_img=pr, distribution_img=dist, roc_auc=row["auc"], average_precision=row["ap"],
            pr_auc_trapezoid=row["pr_auc"],
        )
        rows.append(row)
    return json.loads(pd.DataFrame(rows).to_json(orient="records", double_precision=12))


def patch_reader(original, added):
    prefix, data = original.split("const rows=", 1)
    old_rows, data = data.split(",F=", 1)
    older = [row for row in json.loads(old_rows) if row.get("cohort") != COHORT]
    if not any(row.get("cohort") == "fresh" for row in older):
        raise ValueError("Existing reader must contain the reviewed fresh cohort")
    if not any(row.get("family") == "deepseek" for row in older):
        raise ValueError("Existing reader lacks the established DeepSeek family")
    previous = json.dumps([*added, *older], ensure_ascii=False, allow_nan=False)
    text = prefix + "const rows=" + previous + ",F=" + data
    cohort_key = ',S={"multi":' + json.dumps(LABEL, ensure_ascii=False) + ","
    if ',S={"multi":' not in text:
        text = text.replace(",S={", cohort_key, 1)
    if "all16_valid:'Все 16 ответов валидны'" not in text:
        text = text.replace("global:'Один общий ответ'", "global:'Один общий ответ',all16_valid:'Все 16 ответов валидны'", 1)
    if "r.base+(r.ci_table||'intervals.csv')" not in text:
        text = text.replace("r.base+'intervals.csv'", "r.base+(r.ci_table||'intervals.csv')", 1)
    if "r.cohort==='multi'?'Балл ≥ 0,50'" not in text:
        text = text.replace("elem('pol').options[0].text=", "elem('pol').options[0].text=r.cohort==='multi'?'Балл ≥ 0,50':", 1)
    if "r.cohort==='multi'?' · оба среза показаны рядом'" not in text:
        text = text.replace("+r.model+(", "+r.model+(r.cohort==='multi'?' · оба среза показаны рядом':", 1)
    if 'href="multi/index.html"' not in text:
        text = text.replace("Атлас графиков</a>", 'Атлас графиков</a> · <a href="multi/index.html">Повторы DeepSeek</a>', 1)
    return text


def registry_rows(store, root):
    rows = []
    for run, question, path in REGISTRY_ENTRIES:
        artifact = store / path
        rows.append({
            "run": run, "question": question, "cohort": COHORT, "n": 1000,
            "artifact": artifact.relative_to(root).as_posix(), "artifact_sha256": digest(artifact),
            "seed": 20261130, "code_snapshot_sha256": digest(Path(__file__)),
            "splits_sha256": digest(store / "cohort.json"), "status": "completed",
        })
    return pd.DataFrame(rows)


def build():
    verify()
    review = json.loads((STORE / "post_review.json").read_text(encoding="utf-8"))
    if review.get("release") is not True or review.get("release_sha256") != digest(RELEASE):
        raise ValueError("Independent post-review of the same outcome release is required")
    reader = ATLAS / "metrics_by_split.html"
    registry = STORE.parent / "runs.csv"
    patched = patch_reader(reader.read_text(encoding="utf-8"), reader_records(STORE, ATLAS))
    prior = pd.read_csv(registry)
    add = registry_rows(STORE, ROOT)
    new = pd.concat([prior.loc[~prior.run.isin(add.run)], add], ignore_index=True)
    shelves = atlas_index.SHELVES
    try:
        atlas_index.SHELVES = {
            "multi": "Двойное среднее · повторы DeepSeek", "multi_coverage": "Пропуски и найденные дефолты",
            "multi_shap": "SHAP · новая когорта повторов",
            "fresh": "Новая когорта · четыре формата", "fresh_shap": "SHAP · четыре формата", **shelves,
        }
        atlas_index.build()
    finally:
        atlas_index.SHELVES = shelves
    reader.write_text(patched, encoding="utf-8")
    new.to_csv(registry, index=False)


if __name__ == "__main__":
    build()
