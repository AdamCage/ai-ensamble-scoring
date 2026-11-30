"""Refresh the lead of the shared report from the released repeated-format study."""
import json
from decimal import Decimal

import pandas as pd

from research.taiwan import report_html
from .custody import STORE, verify

TITLE="## Четыре формата DeepSeek по четыре раза"
PAST="## Предыдущая проверка с одним вызовом каждого формата"
LABELS={"mean1":"Четыре формата × 1", "mean2":"Четыре формата × 2", "mean3":"Четыре формата × 3",
        "mean4":"Четыре формата × 4", "probability_k4":"Вероятность × 4", "binary_k4":"Класс × 4",
        "ordinal5_k4":"Категория 1–5 × 4", "ordinal10_k4":"Категория 1–10 × 4", "expert":"Экспертное правило",
        "logistic_full":"Логрег, 84 поля", "boosting_full":"LightGBM, 84 поля"}


def fmt(value, precision=4, signed=False):
    return format(float(value), ("+" if signed else "") + "." + str(precision) + "f").replace(".",",").replace("-","−")


def span(row):
    return f"{fmt(row.delta_auc,signed=True)} (95% ДИ от {fmt(row.ci_low,signed=True)} до {fmt(row.ci_high,signed=True)})"


def build():
    verify()
    if not json.loads((STORE/"post_review.json").read_bytes()).get("release"):
        raise ValueError("Missing post-release verification")
    table=pd.read_csv(STORE/"metrics.csv")
    metrics=table.loc[table.scope.eq("all")].set_index("model")
    thresholds=pd.read_csv(STORE/"thresholds.csv").query("scope=='all' and policy=='top10'").set_index("model")
    pairs=pd.read_csv(STORE/"paired.csv").set_index(["scope","candidate","control"])
    a=pairs.loc["all","mean4","mean1"]
    b=pairs.loc["all","mean4","expert"]
    comp=pairs.loc["all16_valid","mean4","mean1"]
    direct=pairs.loc["all","mean4","probability_k4"]
    e=metrics.loc["mean4"]
    progress=pd.read_csv(STORE/"cost_by_prefix.csv").set_index("k")
    phase=pd.read_csv(STORE/"operations_by_period.csv").query("format=='all'").set_index("period")
    costs=json.loads((STORE/"runtime.json").read_bytes())
    old=json.loads((STORE.parent/"fresh/operations.json").read_bytes())
    total=Decimal(old["combined_confirmed_rub"])+Decimal(costs["confirmed_rub"])
    choices=json.loads((STORE/"one_draw_choices_summary.json").read_bytes())["choices"]["auc"]
    stability=pd.read_csv(STORE/"stability.csv")
    probability=pd.read_csv(STORE/"probability_quality.csv").set_index("model").loc["probability_k4"]
    utility=pd.read_csv(STORE/"utility_paired.csv").set_index(["scope","candidate","control","metric"])
    capture=utility.loc["all","mean4","expert","capture_at_10"]
    equal=", ".join(f"{n} {fmt(100*v,1)}%" for n,v in zip(
        stability.format.map({"binary":"класс","probability":"вероятность","ordinal5":"1–5","ordinal10":"1–10"}),
        stability.all_four_equal,strict=True))
    k1,k4=progress.loc[1],progress.loc[4]
    outcome=("Интервал подтверждает положительный прирост от повторов." if a.ci_low>0 else
             "Интервал показывает потерю ROC-AUC при добавлении повторов." if a.ci_high<0 else
             "Парный интервал включает ноль. Прирост от повторов на всей когорте остаётся неопределённым.")
    effect=("Нижняя граница выше заранее заданных +0,020." if b.ci_low>.02 else
            "Верхняя граница ниже заранее заданных +0,020." if b.ci_high<.02 else
            "Интервал пересекает заранее заданные +0,020. Данные не устанавливают преимущество такой величины.")
    rows="\n".join(f"| {label} | {fmt(metrics.at[m,'auc'])} | {fmt(metrics.at[m,'ap'])} | {fmt(metrics.at[m,'pr_auc'])} | {int(thresholds.at[m,'TP'])} |"
                   for m,label in LABELS.items())
    main=f"""**Ансамбль DeepSeek при 16 попытках на карту получил ROC-AUC {fmt(e.auc)} на 1 000 ранее не оценённых картах.** На тех же картах четыре формата по одному разу дали {fmt(metrics.at['mean1','auc'])}, фиксированное экспертное правило — {fmt(metrics.at['expert','auc'])}, а LightGBM с размеченной историей — {fmt(metrics.at['boosting_full','auc'])}. Разница между 16 и 4 запросами составила {span(a)}. {outcome}

{TITLE}

Из 1 000 действующих карт у {int(e.events)} зарегистрирован дефолт по оплате в следующем месяце. Каждый запрос содержал одну карту с 23 исходными полями и 61 показателем её шестимесячной финансовой истории. DeepSeek получал системную инструкцию и JSON этой карты, без её исхода, чужих заявок, примеров решений и частот рынка. Четыре отдельных генерации при температуре 0,7 получали идентичный вход для каждого формата. Шкалы категорий 1–5 и 1–10 линейно переводились в диапазон 0…1. Сначала усреднялись валидные повторы каждого формата, затем четырём средним присваивался равный вес. Если формат не дал ни одного балла, для карты применялось закреплённое экспертное правило. [Фактические запросы и 16 ответов одной карты](multi/example_request.json) · [Зафиксированный протокол](multi/protocol.md)

| Метод | ROC-AUC | Average precision | PR-AUC, трапеции | Дефолтов в верхних 100 |
|---|---:|---:|---:|---:|
{rows}

Разница ROC-AUC между 16 ответами и экспертным правилом составила **{span(b)}**. {effect} При квоте проверки в 100 карт ансамбль выявил {int(thresholds.at['mean4','TP'])} из {int(e.events)} дефолтов, правило — {int(thresholds.at['expert','TP'])}, LightGBM — {int(thresholds.at['boosting_full','TP'])}. Все три оценки получены на общих картах. Обученным моделям были доступны 24 045 размеченных наблюдений разработки. [Парные интервалы ROC-AUC](multi/paired.csv) · [Парные интервалы AP и capture@10%](multi/utility_paired.csv) · [Пороговые метрики](multi/thresholds.csv)

Разница в доле найденных дефолтов при проверке верхних 10% между двойным средним и правилом — {fmt(100*capture.delta,1,True)} п. п. (диагностический парный 95% ДИ от {fmt(100*capture.ci_low,1,True)} до {fmt(100*capture.ci_high,1,True)} п. п.). Прямой вероятностный формат в среднем по своим валидным повторам оценил риск в {fmt(100*probability.mean_forecast,1)}% при фактической частоте {fmt(100*probability.observed_rate,1)}% на {int(probability.n)} картах, Brier score {fmt(probability.brier)}.

Для {int(k4.cards_all_repeats)} карт валидны все 16 исходных ответов. На них разница между четырьмя и одним повтором на формат составила {span(comp)}. На всей выборке экспертная подстановка понадобилась {1000-int(k1.cards_each_format)} картам с одним повтором и {1000-int(k4.cards_each_format)} с четырьмя. Поэтому основной контраст включает влияние повторов на доступность балла. Для каждого формата доля полностью совпавших четвёрок среди валидных четвёрок составила {equal}. [Покрытие](multi/coverage.csv) · [Стабильность повторов](multi/stability.csv) · [Калибровка прямых вероятностей](multi/probability_quality.csv)

Четыре прямых вероятностных ответа, усреднённые без других форматов, дали ROC-AUC {fmt(metrics.at['probability_k4','auc'])} при четырёх попытках на карту. Для 16 ответов относительно этого варианта разница равна {span(direct)}. На картах с полным набором ответов доступны 256 способов выбрать по одному номеру повтора в каждом из четырёх форматов. Для них медианный ROC-AUC равен {fmt(choices['median'])}, диапазон от {fmt(choices['min'])} до {fmt(choices['max'])}. Доля вариантов выше двойного среднего составила {fmt(100*choices['share_better_than_mean4'],1)}%. Эти величины описывают выбор сохранённых ответов на одних и тех же картах. [Все комбинации](multi/one_draw_choices.csv)

![Качество по числу повторов](atlas/multi/figures/prefix_auc.png)

![Разброс по выбору одного ответа из четырёх](multi/one_draw_choices.png)

**Применимость на новом рынке.** Эксперимент показывает, какой порядок риска выдаёт DeepSeek по собственной истории действующей карты при отсутствии рыночной разметки в запросах. Средний балл объединяет вероятность, класс и категории и имеет порядковый смысл. Вся оценка относится к одному тайваньскому эмитенту в 2005 году. Выбор сравниваемых форматов опирался на ранее опубликованные результаты этого рынка. Для вывода о первичной выдаче, переносе в другую страну и калибровке в вероятность нужен отдельный поток соответствующих заявок с впоследствии наблюдаемыми исходами. Фиксированный экспертный балл задаёт воспроизводимый ориентир до накопления разметки. [Срезы по текущей просрочке](multi/pay_0_slices.csv) · [Независимый пересчёт](multi/post_review.json)

| Режим | Фактически доступная информация | Что проверено |
|---|---|---|
| Zero-shot при выводе | Системное задание и факты одной карты. В запросах ноль примеров и ноль меток рынка. | Ранжирование действующих карт. Предыдущие результаты эмитента были известны исследователям при выборе дизайна повторов. |
| История исходного сегмента | В прежнем тесте бустингу предоставлены 9 183 размеченные карты с лимитом менее 100 000 NTD. | Проверен перенос на 622 карты другого диапазона лимита у того же эмитента. Для переноса между странами подтверждающей выборки нет. |
| Размеченная локальная история | 24 045 записей разработки того же рынка, 5 336 дефолтов. | Ретроспективный контроль. У исходов разработки и теста общий календарный горизонт, поэтому роли прошлой истории и будущего потока смоделированы разбиением. |

**Цена и доступность.** Из 16 000 отдельных попыток валидны {costs['scored']}. Чеки подтверждают {fmt(costs['confirmed_rub'],2)} ₽ за эту серию, в том числе {fmt(k4.confirmed_rub-k1.confirmed_rub,2)} ₽ за двенадцать дополнительных попыток на каждую из 1 000 карт. Консервативная оценка этой серии с резервами по строкам без счёта — {fmt(costs['branch_upper_rub'],2)} ₽. По всем этапам подтверждено {fmt(total,2)} ₽, верхняя оценка {fmt(costs['project_upper_rub'],2)} ₽ при общем лимите 1 500 ₽. Клиент был настроен на 256 одновременно выполняющихся запросов. Измеренный максимум обращений к RouterAI — {costs['max_active_posts']}. На первых {int(phase.at['initial','attempts'])} слотах шлюз вернул 429 в {int(phase.at['initial','throttled'])} случаях. После введения паузы и равномерной подачи число 429 составило {int(phase.at['paced','throttled'])} из {int(phase.at['paced','attempts'])}. Каждая попытка учтена однократно. [Два периода отправки](multi/operations_by_period.csv) · [Расход по числу повторов](multi/cost_by_prefix.csv)

Расход по номерам повторов измерен при перемешанной очереди отправок. Номер повтора и физическая очерёдность получения одинакового текста могут различаться. Прогноз затрат на отдельно запущенный короткий ансамбль требует учитывать тариф кешированных токенов. [Цена по физическому порядку отправки идентичного текста](multi/cost_by_delivery_order.csv)

**Что стоит проверить для улучшения LLM.** Первый предложенный тест сравнивает два однопроходных промпта при одинаковом числе вызовов. Новый вариант показывает историю месяц за месяцем, сопоставляет платёж с предшествующим положительным счётом, просит оценить устойчивость, ухудшение или восстановление и вернуть порядковый балл 0…1000. Основание — на прошлой выборке среди 784 карт без текущей положительной просрочки AUC прежнего ансамбля составил 0,578, бустинга — 0,705. Такой промпт пока ждёт независимой проверки. Одну более дешёвую идею проверили локально по старым прогнозам. Экспертный порядок внутри равных баллов дал +0,00208 ROC-AUC (95% ДИ от −0,00005 до +0,00431), в верхних 100 оказалось 55 дефолтов против 54. [Пять гипотез и условия проверки](multi/improvement_options.md) · [Историческая проверка равенств](multi/tiebreak_historical.csv)

[Атлас DeepSeek 4×4](atlas/multi/index.html) · [Интерактивные метрики и матрицы ошибок всех моделей](atlas/metrics_by_split.html) · [Beeswarm y=0](atlas/multi_shap/plots/beeswarm_y0.png) · [Beeswarm y=1](atlas/multi_shap/plots/beeswarm_y1.png) · [Decision y=0](atlas/multi_shap/plots/decision_y0.png) · [Decision y=1](atlas/multi_shap/plots/decision_y1.png) · [Как пересчитать результат](multi/README.md)
"""
    path=STORE.parent/"REPORT.md"
    previous=path.read_text(encoding="utf-8")
    first,rest=previous.split("\n",1)
    if PAST in rest:
        rest=rest.split(PAST,1)[1]
    path.write_text(first+"\n\n"+main+"\n"+PAST+"\n\n"+rest.lstrip(),encoding="utf-8")
    report_html.build()


if __name__=="__main__":
    build()
