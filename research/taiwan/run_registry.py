"""Summarize study stages in one registry using the released artifacts."""
import json

import pandas as pd

from .prepare import DATA, OUT, ROOT, digest
from .seal import verify


def build():
    frozen=verify(require_release=True)
    ml=json.loads((OUT/"ml/metadata.json").read_text())
    logs=pd.read_csv(OUT/"operations/calls.csv")
    runs=[]
    def add(run,question,cohort,n,artifact,metric=None,value=None):
        source=ROOT/artifact
        if not source.is_file():raise FileNotFoundError(source)
        runs.append(dict(run=run,question=question,cohort=cohort,n=n,key_metric=metric,value=value,
                         artifact=artifact,artifact_sha256=digest(source),seed=20261130,
                         code_snapshot_sha256=frozen["files"]["data/taiwan/sealed/code.zip"],
                         splits_sha256=frozen["files"]["data/taiwan/splits.csv"],status="completed"))
    add("stage0","Состав, повторность, отсечка и отбор по группам","source",30000,"results/taiwan/input_manifest.json")
    add("feature_eda","Распределения, WOE, AUC и устойчивость финансовых признаков","dev",24045,"results/taiwan/features/factor_summary.csv")
    for seed in ml["studies"]:
        p=f"results/taiwan/ml/optuna_{seed}.csv"
        add(f"optuna_{seed}","Широкий подбор LightGBM с TPE и early stopping","dev",24045,p,
            "trials",len(pd.read_csv(ROOT/p)))
    add("logistic_matrix","Кодировки статусов и числовые преобразования","dev",24045,"results/taiwan/ml/logit_matrix.csv")
    add("inflation","Чувствительность к историческому CPI","dev",24045,"results/taiwan/features/cpi_paired_auc.csv")
    add("prior_median","Прямое деление на медиану трёх предыдущих месяцев","dev",24045,"results/taiwan/ml/paired_median_ratios_oof.csv")
    for cohort in ["holdout","external"]:
        n={"holdout":1000,"external":500}[cohort]
        for label,file,question in [
                ("two_llm","paired_bootstrap.csv","Два исходных участника, варианты формата и агрегации"),
                ("supervised","paired_ml.csv","Парные абляции, локальная история и supervised-контроли"),
                ("individual","metrics.csv","Качество компонентов и контрольных моделей")]:
            add(f"{cohort}_{label}",question,cohort,n,f"results/taiwan/evaluation/{cohort}/{file}")
        add(f"{cohort}_deepseek","Пятый запрос на те же карты и трёхмодельный ансамбль",cohort,n,f"results/taiwan/deepseek/{cohort}_supplemental_scores.csv")
    add("segment_transfer","Низкие и высокие лимиты, одинаковые целевые ID","holdout_high_limit",622,"results/taiwan/evaluation/holdout/segment_scores.csv")
    add("shap","Объяснение LightGBM по фактическим классам","holdout",1000,"results/taiwan/ml/shap_plot_metadata.json")
    add("llm_operations","Расходы, задержки, отказы и кворум","all_runs",logs.id.nunique(),"results/taiwan/operations/totals.json",
        "terminal_events",len(logs))
    add("repeat_pay0","Чувствительность к PAY_0 и повторяемость ответа","dev",12,"results/taiwan/llm/sensitivity.json")
    add("global_system_only","Пять независимых инструкций без сведений о клиентах","global",0,"results/taiwan/system_only/summary.csv")
    add("direct_formats","Вероятность, бинарный класс и две порядковые шкалы DeepSeek без индивидуальных данных","global",0,"results/taiwan/format_hypotheses/summary.csv")
    add("offline_resolution","Точность ранжирования ранее полученных индивидуальных баллов при укрупнении шкал","holdout_and_external",1500,"results/taiwan/atlas/score_resolution/paired_differences.csv")
    pd.DataFrame(runs).to_csv(OUT/"runs.csv",index=False)


if __name__=="__main__":
    build()
