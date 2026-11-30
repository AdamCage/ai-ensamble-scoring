"""Include the registered fresh cohort in the shared offline atlas and model reader."""
import json

import pandas as pd

from research.taiwan import atlas_index, metric_reader, report_html
from research.taiwan.prepare import ROOT, digest
from research.taiwan_fresh.custody import STORE, verify
from research.taiwan_fresh.supplement import SNAPSHOT, verify_supplement


NAMES = {
    "ensemble":("deepseek","Среднее четырёх форматов"), "probability":("deepseek","Вероятность"),
    "binary":("deepseek","Бинарный класс"), "ordinal5":("deepseek","Категория 1–5"),
    "ordinal10":("deepseek","Категория 1–10"), "boosting_full":("boost","84 поля"),
    "boosting":("boost","80 финансовых полей"), "logistic_full":("logit","84 поля"),
    "logistic":("logit","80 финансовых полей"), "expert":("fresh_expert","Экспертное правило"),
}


def build():
    verify()
    verify_supplement()
    report_html.build()
    atlas_index.SHELVES = {"fresh":"Новый рынок · четыре ответа на карту",
                           "fresh_shap":"SHAP новой когорты", **atlas_index.SHELVES}
    atlas_index.build()
    metric_reader.build()
    atlas = STORE.parent/"atlas"
    reader = atlas/"metrics_by_split.html"
    text = reader.read_text(encoding="utf-8")
    original_rows = json.loads(text.split("const rows=",1)[1].split(",F=",1)[0])
    ranks = pd.read_csv(STORE/"metrics.csv")
    thresholds = pd.read_csv(STORE/"thresholds.csv")
    coverage = pd.read_csv(STORE/"coverage.csv").set_index("model").coverage
    thresholds = thresholds.merge(ranks[["scope","model","events","auc","ap","pr_auc"]],
                                  on=["scope","model"], validate="many_to_one")
    added = []
    for model,(fam,form) in NAMES.items():
        for rec in thresholds.loc[thresholds.model.eq(model)].to_dict("records"):
            scope = rec["scope"]
            rec.update(family=fam,cohort="fresh",form=form,scope="all" if scope=="all" else "Четыре валидных ответа",
                       model=form,groups=rec["n"],coverage=coverage[model] if scope=="all" else 1.0,
                       base="../fresh/",table_name="thresholds.csv",matrix_name="matrices.csv",ci_table="paired.csv",
                       pr_img=f"fresh/figures/curves_{scope}.png",
                       distribution_img=f"fresh/figures/distribution_{model}.png",
                       roc_auc=rec["auc"],average_precision=rec["ap"],pr_auc_trapezoid=rec["pr_auc"])
            for img in ("pr_img","distribution_img"):
                if not (atlas/rec[img]).is_file():
                    raise FileNotFoundError(rec[img])
            added.append(rec)
    rows = json.loads(pd.DataFrame(added).to_json(orient="records",double_precision=12))+original_rows
    old_binding = text.split("const rows=",1)[1].split(",F=",1)[0]
    text=text.replace("const rows="+old_binding+",F=", "const rows="+json.dumps(rows,ensure_ascii=False,allow_nan=False)+",F=",1)
    text=text.replace(',F={', ',F={"fresh_expert":"Экспертное правило",',1)
    text=text.replace(',S={', ',S={"fresh":"Новый рынок · 1 000 полных заявок",',1)
    text=text.replace("r.base+'intervals.csv'", "r.base+(r.ci_table||'intervals.csv')")
    text=text.replace("+(form==='table'?'':' · 50/100 на порядковой шкале риска')",
                      "+(r.cohort==='fresh'?' · распределение на графике охватывает все 1 000 карт':form==='table'?'':' · 50/100 на порядковой шкале риска')")
    text=text.replace("=form==='table'?'p ≥ 0,50'", "=r.cohort==='fresh'?'Оценка ≥ 0,50':form==='table'?'p ≥ 0,50'")
    text=text.replace('Атлас графиков</a>','Атлас графиков</a> · <a href="fresh/index.html">Полные заявки и четыре формата</a>',1)
    reader.write_text(text,encoding="utf-8")
    from research.taiwan.run_registry import build as original_registry
    original_registry()
    registry=STORE.parent/"runs.csv"
    prior=pd.read_csv(registry)
    additions=[]
    for label,question,file in [
            ("fresh_design","Полная заявка без размеченной истории рынка","registration.json"),
            ("fresh_four_formats","Четыре прямых решения одной модели на тех же клиентах","metrics.csv"),
            ("fresh_ensemble","Польза среднего по сравнению с каждым форматом и табличными моделями","paired.csv"),
            ("fresh_operations","Попытки, параллелизм, оплаченные и неизвестные суммы","operations.json"),
            ("fresh_independent_review","Независимый пересчёт результатов","post_review.json")]:
        p=STORE/file
        additions.append(dict(run=label,question=question,cohort="fresh",n=1000,artifact=p.relative_to(ROOT).as_posix(),
                    artifact_sha256=digest(p),seed=20261130,code_snapshot_sha256=digest(SNAPSHOT),
                    splits_sha256=digest(STORE/"cohort.json"),status="completed"))
    pd.concat([prior,pd.DataFrame(additions)],ignore_index=True).to_csv(registry,index=False)


if __name__=="__main__":
    build()
