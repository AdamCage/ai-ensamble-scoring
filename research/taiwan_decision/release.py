"""Prepare the offline study report and anonymous replay inputs after outcome release."""
import argparse
import csv
import io
import json
import shutil

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from research.taiwan.prepare import DATA, ROOT, digest
from .analysis import load_scores
from .cohort import CODE, STORE
from .custody import validate_hashes

PUBLIC = ROOT/"public/decision-atlas/study"
MODELS = {"tdecision":"T-Decision 9B Q8_0","drex":"Drex Max Finance","liquid":"Liquid d1.3 Ultra",
          "bison":"Bison 31B","deepseek":"DeepSeek Flash 1017","ensemble":"Среднее четырёх Decision Models",
          "expert":"Экспертное правило","logistic_full":"Логрег, 84 поля","boosting_full":"LightGBM, 84 поля"}


def table(name):
    return pd.read_csv(STORE/(name+".csv"))


def single(frame, **keys):
    return frame.loc[np.logical_and.reduce([frame[k].eq(v).to_numpy() for k,v in keys.items()])].squeeze(axis=0)


def export_inputs():
    validate_hashes(STORE/"score_freeze.json")
    validate_hashes(STORE/"test_freeze.json")
    validate_hashes(STORE/"test_release.json")
    PUBLIC.mkdir(parents=True,exist_ok=True)
    x,raw,rule,_,_ = load_scores()
    out = x[["group","split","PAY_0"]].copy()
    out["history_order"] = out.groupby("split",sort=False).cumcount()+1
    for subset in ["test","calibration"]:
        y=pd.read_csv(DATA/"decision"/f"{subset}_y.csv").set_index("id").y
        out.loc[y.index,"y"]=y
    out["y"]=out.y.astype(int)
    out["expert"]=rule.expert
    out=out.join(raw[[m for m in MODELS if m not in ("expert","ensemble")]])
    out.to_csv(PUBLIC/"predictions.csv")
    shutil.copy2(CODE/"protocol.md",PUBLIC/"protocol.md")
    shutil.copy2(STORE/"calibration_coefficients.csv",PUBLIC/"coefficients.csv")


def export():
    export_inputs()
    all_metrics=table("metrics_ranking")
    metrics=all_metrics[all_metrics.slice.eq("all")].set_index("model")
    utility=table("utility_ranking")
    top=utility[utility.slice.eq("all") & utility.quota.eq(.1)].set_index("model")
    paired=table("paired_ranking")
    quality=table("metrics_calibration")
    delta=table("paired_calibration")
    cal=quality[quality.slice.eq("own_valid")]
    loss=lambda m,method,n: single(cal,model=m,method=method,n_requested=n)
    discrimination=single(paired,slice="all",metric="roc_auc",model="tdecision",reference="deepseek")
    practical=single(paired,slice="all",metric="roc_auc",model="tdecision",reference="expert")
    probabilistic=single(delta,slice="own_valid",model="tdecision",method="monotone",n_requested=1000,
                         metric="log_loss",uncertainty="train_refit_test")
    def ci(r): return f"{r.estimate:+.4f} (95% ДИ {r.lower:+.4f} … {r.upper:+.4f})"
    raw_t, calibrated_t = loss("tdecision","raw",0), loss("tdecision","monotone",1000)
    detected=int(metrics.loc["tdecision","events"])
    best=max(MODELS, key=lambda m:metrics.loc[m,"roc_auc"])
    best_decision=max(["tdecision","drex","liquid","bison"], key=lambda m:metrics.loc[m,"roc_auc"])
    auc_interpret = ("Интервал поддерживает преимущество T-Decision." if discrimination.lower>0 else
                     "Интервал поддерживает преимущество DeepSeek." if discrimination.upper<0 else
                     "Интервал включает ноль, поэтому превосходство по ранжированию не установлено.")
    practical_interpret = ("Пройден зарегистрированный порог +0,020." if practical.lower>.02 else
                           "Верхняя граница ниже порога +0,020." if practical.upper<.02 else
                           "Порог +0,020 лежит внутри интервала.")
    pd_interpret = ("Обе границы ниже нуля — калибровка улучшила прогноз." if probabilistic.upper<0 else
                    "Интервал изменения включает ноль." if probabilistic.lower<=0 else
                    "Обе границы выше нуля — после калибровки ошибка выросла.")
    study_cost = pd.read_csv(STORE/"remote.csv")
    smoke=pd.read_csv(STORE/"remote_smoke.csv")
    billed=pd.concat([study_cost,smoke])
    local_runtime=json.loads((STORE/"local_runtime.json").read_bytes())
    rows=["# Decision Models в поведенческом скоринге",
          f"На 1 000 новых картах зарегистрировано {detected} дефолтов за следующий месяц. "
          f"Среди четырёх Decision Models наибольший наблюдаемый ROC-AUC у {MODELS[best_decision]} "
          f"({metrics.loc[best_decision,'roc_auc']:.4f}), среди всех приведённых методов — у {MODELS[best]} "
          f"({metrics.loc[best,'roc_auc']:.4f}). Это описательный порядок на одном эмитенте.",
          f"Основное сравнение T-Decision минус DeepSeek дало {ci(discrimination)} ROC-AUC. {auc_interpret} "
          f"Против экспертного правила разница составила {ci(practical)}. {practical_interpret}",
          f"На {int(probabilistic.n)} картах исходный log loss T-Decision равен {raw_t.log_loss:.4f}, "
          f"после калибровки на {int(calibrated_t.n_used)} валидных картах — {calibrated_t.log_loss:.4f}. "
          f"Изменение {ci(probabilistic)} с перевыборкой обеих выборок. {pd_interpret}",
          "## Ранжирование и вероятность",
          "| Модель | ROC-AUC | AP | Дефолтов в верхней сотне | Покрытие | Исходный log loss (N) |\n"
          "|---|---:|---:|---:|---:|---:|"]
    for m in MODELS:
        o=metrics.loc[m]
        quality_cell="—" if m=="expert" else f"{loss(m,'raw',0).log_loss:.4f} ({int(loss(m,'raw',0).n)})"
        rows[-1]+=f"\n| {MODELS[m]} | {o.roc_auc:.4f} | {o.ap:.4f} | {int(top.loc[m,'defects'])} | {o.coverage:.1%} | {quality_cell} |"
    rows+=["Ранжирование охватывает всех 1 000 карт. При пропуске используется экспертный балл. Log loss рассчитан на валидных ответах каждого метода. Для межмодельного сравнения вероятностей в атласе есть срез общих карт. Логрег и бустинг использовали 24 045 прежних размеченных наблюдений.",
           "![Парные различия ROC-AUC относительно T-Decision](paired_auc.png)",
           "## Сколько истории потребовалось T-Decision",
           f"Средний исходный прогноз составил {raw_t.mean_pd:.1%} при фактической частоте {raw_t.event_rate:.1%}. "
           f"После калибровки средний прогноз равен {calibrated_t.mean_pd:.1%}.",
           "![Наблюдаемая частота дефолта относительно исходного и калиброванного прогноза](reliability.png)",
           "| Объём истории | Валидных | Log loss | Brier |\n|---:|---:|---:|---:|"]
    for n in (100,250,500,1000):
        r=loss("tdecision","monotone",n)
        rows[-1]+=f"\n| {n} | {int(r.n_used)} | {r.log_loss:.4f} | {r.brier:.4f} |"
    coefficients = single(table("calibration_coefficients"),scope="own",model="tdecision",method="monotone",n_requested=1000)
    calibrated = expit(coefficients.intercept + coefficients.slope*logit(np.array([.1,.5,.9])))
    rows.append(f"На этой когорте получена формула `logit(PD) = {coefficients.intercept:.4f} "
                f"+ {coefficients.slope:.4f} × logit(P(да))`. Исходные оценки 10%, 50% и 90% "
                f"переходят в {calibrated[0]:.1%}, {calibrated[1]:.1%} и {calibrated[2]:.1%}. "
                "Коэффициенты всех вариантов доступны в [таблице калибраторов](coefficients.csv).")
    rows+=["## Стоимость и ограничения",
           f"Выполнено 8 000 попыток на картах и четыре внешние синтетические пробы. Подтверждено {billed.cost_rub.sum():.2f} ₽, "
           f"верхняя оценка с открытыми резервами {billed.upper_rub.sum():.2f} ₽. Верхняя оценка проекта "
           f"{964.661541+billed.upper_rub.sum():.2f} ₽ при потолке 1 500 ₽. Локальные вычисления измеряются отдельно от оплаты API.",
           f"T-Decision отдала {local_runtime['valid_rows']} валидных ответов на RTX 4080 SUPER. "
           f"Медиана локальной задержки {local_runtime['median_latency_ms']:.0f} мс на карту, "
           f"занятость видеопамяти всего устройства в пике {local_runtime['peak_device_used_mib_while_healthy']} МиБ. "
           f"Формат весов GGUF Q8_0, ревизия llama.cpp `{local_runtime['llama_source_commit'][:7]}`. "
           "Числа в рублях отражают плату внешнему API. Учёт электроэнергии и амортизации GPU в эксперимент не входил.",
           "Во время серии Baseten возвращал ограничение частоты внутри HTTP 503. После первых 778 клиентских слотов подача запросов замедлена. Неудачные попытки сохранены. Сравнение с экспертной подстановкой учитывает доступность сервиса. В статистических таблицах также приведены результаты на общих валидных ответах.",
           "Drex в ответах идентифицировался именем маршрута. Единственный опубликованный endpoint при регистрации — DeepInfra. Версия весов за этим именем независимо не подтверждена. Публичные данные UCI могли входить в предварительное обучение моделей. Дизайн проверяет карты одного эмитента за один месяц. Для переноса на иной рынок нужны его наблюдения и исходы.",
           "## Офлайн-проверка",
           "Откройте [атлас](../index.html), [протокол](protocol.md) или [прогнозы с псевдо-ID](predictions.csv). "
           "Для независимого пересчёта из папки study выполните `python replay.py` в окружении с NumPy, pandas и SciPy. "
           "Первичные данные предоставил I-Cheng Yeh. [UCI 350, CC BY 4.0](https://doi.org/10.24432/C55S3H)"]
    (PUBLIC/"REPORT.md").write_text("\n\n".join(rows)+"\n",encoding="utf-8")
    shutil.copyfile(STORE/"remote_tariffs.json",PUBLIC/"tariffs.json")
    return PUBLIC


def register_report():
    """Record the independently checked report in the existing study-wide registry."""
    review_path = STORE/"post_review.json"
    review = json.loads(review_path.read_bytes())
    if review.get("accepted") is not True or review.get("release_sha256")!=digest(STORE/"test_release.json"):
        raise ValueError("The outcome release lacks an independent results check")
    report = PUBLIC/"REPORT.md"
    freeze = json.loads((STORE/"score_freeze.json").read_bytes())
    runtime = json.loads((STORE/"local_runtime.json").read_bytes())
    public_runtime = {key:runtime[key] for key in (
        "model_revision","llama_source_commit","gpu_driver","model_sha256","device_vram_mib",
        "peak_device_used_mib_while_healthy","valid_rows","median_latency_ms")}
    evidence = {
        "study":"Taiwan UCI 350, December 2026 decision-model benchmark",
        "calibration_n":1000, "test_n":1000, "target":"default payment next month",
        "external_models_as_returned":freeze["snapshots"], "local":public_runtime,
        "external_attempts_on_cards":freeze["api_attempts"], "synthetic_external_attempts":freeze["synthetic_attempts"],
        "series_upper_including_reserves_rub":freeze["upper_micro_rub"]/1e6,
        "project_upper_including_reserves_rub":freeze["project_upper_micro_rub"]/1e6,
        "source":"https://doi.org/10.24432/C55S3H",
        "cohort_sha256":digest(STORE/"registration.json"),"protocol_lock_sha256":digest(STORE/"methods_freeze.json"),
        "forecast_freeze_sha256":digest(STORE/"test_freeze.json"),
        "test_release_sha256":review["release_sha256"],"independent_results_accepted":True,
        "public_predictions_sha256":digest(PUBLIC/"predictions.csv"),
        "independent_replay_sha256":digest(PUBLIC/"replay.py"),
    }
    (PUBLIC/"evidence.json").write_text(json.dumps(evidence,indent=2)+"\n",encoding="utf-8")
    registry = STORE.parent/"runs.csv"
    source = registry.read_bytes()
    reader = csv.DictReader(io.StringIO(source.decode("utf-8-sig")))
    previous = {row["run"]:row for row in reader}
    row = {"run":"decision_models_20261202","question":"Ранг риска и калибровка Decision Models на общих картах",
           "cohort":"decision_test","n":"1000","artifact":report.relative_to(ROOT).as_posix(),
           "artifact_sha256":digest(report),"seed":"20261130","code_snapshot_sha256":digest(CODE/"analysis.py"),
           "splits_sha256":digest(STORE/"registration.json"),"status":"completed"}
    if row["run"] in previous:
        if previous[row["run"]]["artifact_sha256"]!=row["artifact_sha256"]:
            raise ValueError("Previously registered report has changed")
        return
    output=io.StringIO(newline="")
    csv.DictWriter(output,fieldnames=reader.fieldnames,lineterminator="\n").writerow(row)
    temp=registry.with_suffix(".decision.tmp")
    temp.write_bytes(source + (b"" if source.endswith(b"\n") else b"\n") + output.getvalue().encode("utf-8"))
    temp.replace(registry)

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--register",action="store_true")
    if parser.parse_args().register:
        register_report()
    else:
        print(export())

