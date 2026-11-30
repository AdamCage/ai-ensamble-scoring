"""Write the corrected experiment into the illustrated research report."""
import json

import pandas as pd

from research.taiwan_fresh.custody import STORE, verify
from research.taiwan_fresh.publish import NAMES


DISPLAY = {**{k:v[1] for k,v in NAMES.items()}, "boosting_full":"LightGBM, 84 поля",
           "logistic_full":"Логрег, 84 поля","boosting":"LightGBM, 80 полей","logistic":"Логрег, 80 полей"}


def f(value, decimals=3):
    return f"{value:.{decimals}f}".replace(".",",")


def delta(row):
    def signed(v):
        return ("+" if v>=0 else "−")+f(abs(v))
    return f"{signed(row.delta_auc)} [{signed(row.ci_low)}; {signed(row.ci_high)}]"


def build():
    verify()
    m=pd.read_csv(STORE/"metrics.csv")
    all_m=m[m.scope=="all"].set_index("model")
    valid=m[m.scope=="four_valid"].set_index("model")
    pairs=pd.read_csv(STORE/"paired.csv")
    contrast=pairs[(pairs.scope=="all") & (pairs.candidate=="ensemble")].set_index("control")
    rates=pd.read_csv(STORE/"coverage.csv").set_index("model")
    th=pd.read_csv(STORE/"thresholds.csv")
    top=th[(th.scope=="all")&(th.policy=="top10")].set_index("model")
    prob=pd.read_csv(STORE/"probability_quality.csv").iloc[0]
    op=json.loads((STORE/"operations.json").read_text())
    ex=json.loads((STORE/"example_request.json").read_text())
    direct=" / ".join(str(json.loads(r["visible_response"])["value"]).replace(".",",") if r["status"]=="scored"
                      else r["status"] for r in ex["calls"])
    row=all_m.loc["ensemble"]
    threshold=contrast.loc["expert"]
    decision={"below_boundary":"Парный интервал целиком ниже требуемого улучшения.",
              "inconclusive":"Интервал пересекает границу требуемого улучшения.",
              "above_boundary":"Нижняя граница интервала превышает требуемое улучшение."}[threshold.decision]
    compare_table=[]
    for model in ["probability","binary","ordinal5","ordinal10","ensemble","expert","logistic_full","boosting_full","logistic","boosting"]:
        r=all_m.loc[model]
        compare_table.append(f"| {DISPLAY[model]} | {int(rates.at[model,'valid'])} | {f(r.auc)} [{f(r.auc_ci_low)}; {f(r.auc_ci_high)}] | {f(r.ap)} | {f(r.pr_auc)} | {int(top.at[model,'TP'])} |")
    n=int(row.n); events=int(row.events); n_valid=int(rates.at["ensemble","valid"])
    e=valid.loc["ensemble"]
    content = f"""## Четыре прямых решения DeepSeek на полной заявке

На **{n} новых картах с {events} дефолтами** равновесное среднее четырёх форматов дало **ROC-AUC {f(row.auc)}**. Прямая вероятность дала {f(all_m.at['probability','auc'])}, фиксированное экспертное правило — {f(all_m.at['expert','auc'])}, логрег и LightGBM с исторической разметкой на тех же 84 полях — {f(all_m.at['logistic_full','auc'])} и {f(all_m.at['boosting_full','auc'])}. У ансамбля получилось {int(row.levels_used)} различных оценок. Все четыре числовых ответа получены по {n_valid} картам.

В основной оценке парная разница ROC-AUC «среднее минус правило» составила **{delta(threshold)}**, целевой эффект был +0,020. {decision} Для сравнения «среднее минус прямая вероятность» разница равна **{delta(contrast.loc['probability'])}**. Разница с LightGBM на полных данных — **{delta(contrast.loc['boosting_full'])}**. Все интервалы рассчитаны парным групповым бутстрэпом по 2 000 перевыборкам. У контролей с обучением было 24 045 размеченных наблюдений, у DeepSeek не было ни одной переданной метки. [Парные интервалы](fresh/paired.csv) · [Прогнозы по общим ID](fresh/paired_scores.csv)

| Метод | Собственных валидных оценок | ROC-AUC и 95% ДИ | AP | PR-AUC, трапеции | Дефолтов в верхних 100 |
|---|---:|---:|---:|---:|---:|
{chr(10).join(compare_table)}

При отсутствии обязательного ответа основная политика подставляет экспертную оценку только этой карты. В таблице каждая модель оценивается на всех {n} картах. На пересечении {n_valid} карт с четырьмя валидными решениями у ансамбля ROC-AUC {f(e.auc)} и AP {f(e.ap)}. Бинарная шкала присваивает одинаковые оценки множеству клиентов. Для квот порядок при равенстве задан псевдо-ID, а для ROC вклад каждой равной пары составляет ½. [Детализация покрытия](fresh/coverage.csv) · [Чувствительность квот к совпадениям](fresh/quota_ties.csv) · [Матрицы и пороговые решения](fresh/thresholds.csv)

![ROC и precision–recall на полной новой выборке](atlas/fresh/figures/curves_all.png)

Смысл четырёх ответов различается. Модель отдельно возвращала вероятность, бинарный класс и две категории. Для средней оценки бинарный класс и вероятность использовались на шкале 0…1, а категория j из K преобразовывалась в (j−1)/(K−1). Веса равны ¼. Например, на первой по псевдо-ID карте четыре фактических ответа в этом порядке — **{direct}**. Любой пользовательский текст и все системные инструкции можно увидеть в одном сохранённом примере. [Пример без сокращений](fresh/example_request.json) · [Поля каждой карты](fresh/inputs.jsonl) · [Системные инструкции](fresh/catalog.json)

На валидных вероятностных ответах среднее предсказание {f(prob.mean_probability*100,1)}% при фактической частоте {f(prob.observed_rate*100,1)}%. Brier score {f(prob.brier)}, log loss {f(prob.log_loss)}. Только прямая вероятность была запрошена как вероятность события. Равновесное среднее служит порядковым баллом. [Сверка вероятности](fresh/probability_quality.csv) · [Наблюдаемые частоты](fresh/calibration_bins.csv)

![Надёжность прямой вероятности](atlas/fresh/figures/probability_reliability.png)

DeepSeek получил только запись конкретного клиента, определения полей и инструкцию на английском. В запросах отсутствовали название страны и источника, примеры размеченных заявок, частота дефолтов и данные других клиентов. Все правила и веса закреплены до открытия исходов этой тысячи. Исследователям уже был знаком бенчмарк, а формулы признаков унаследованы из предыдущей работы. Содержимое предобучения модели неизвестно. В UCI наблюдаются действующие карты за один период одного рынка. Вывод ограничен доступностью сведений и этим портфелем. [Предрегистрация](fresh/protocol.md) · [Проверка отправки](fresh/design_review.json) · [Проверка нового результата](fresh/post_review.json)

Выполнено {op['external_attempts']} платных попыток, по {op['max_per_card']} на каждую карту, до {op['peak_parallel']} параллельно. Для новой серии подтверждено {f(float(op['fresh_confirmed_rub']),2)} ₽. По {op['fresh_unpriced']} попыткам не получена окончательная стоимость. Консервативная верхняя граница новой серии {f(op['fresh_upper_rub'],2)} ₽, за весь проект с прежними сериями — {f(float(op['combined_upper_rub']),2)} ₽ при лимите 1 500 ₽. [Расходы и резервы](fresh/operations.json) · [Офлайн-повторение](fresh/README.md)

Для нового бустинга с доступом ко всем 84 полям отдельно построены beeswarm и decision plots для двух фактических классов. [Beeswarm для y=0](atlas/fresh_shap/plots/beeswarm_y0.png) · [Beeswarm для y=1](atlas/fresh_shap/plots/beeswarm_y1.png) · [Decision для y=0](atlas/fresh_shap/plots/decision_y0.png) · [Decision для y=1](atlas/fresh_shap/plots/decision_y1.png)

[Атлас четырёх форматов](atlas/fresh/index.html) · [Все модели, пороговые метрики и нормированные матрицы](atlas/metrics_by_split.html) · [Таблица экспериментов](runs.csv)

"""
    path=STORE.parent/"REPORT.md"
    original=path.read_text(encoding="utf-8")
    marker="**В прежнем сравнении нескольких моделей"
    intro,tail=original.split(marker,1)
    intro=intro.split("## Четыре прямых решения DeepSeek на полной заявке")[0]
    path.write_text(intro+content+marker+tail,encoding="utf-8")


if __name__=="__main__":
    build()
