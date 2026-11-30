"""Publish reviewed UCI aggregate tables and a short public report with portable links."""
import json
import shutil
from pathlib import Path

import pandas as pd

from .custody import STORE, verify
from .report import LABELS, fmt, span

TAG="uci350-4x4-v1"
REPO="https://github.com/AdamCage/ai-ensamble-scoring"


def build():
    verify()
    if not json.loads((STORE/"post_review.json").read_bytes()).get("release"):
        raise ValueError("Independent post-review pending")
    root=Path(__file__).resolve().parents[2]
    target=root/"public"
    tables=target/"tables"
    figures=target/"figures"
    tables.mkdir(parents=True,exist_ok=True)
    figures.mkdir(exist_ok=True)
    for name in ("metrics","paired","utility_paired","thresholds","matrices","coverage","stability",
                 "repeat_agreement","agreement","quota_ties","pay_0_slices","probability_quality","calibration_bins",
                 "cost_by_prefix","cost_by_delivery_order","operations_by_period","tiebreak_historical","one_draw_choices"):
        shutil.copyfile(STORE/(name+".csv"),tables/(name+".csv"))
    for name in ("protocol.md","environment.txt"):
        shutil.copyfile(STORE/name,target/name)
    prompts=json.loads((STORE/"prompts.json").read_bytes())
    (target/"prompts.json").write_text(json.dumps({key:prompts[key] for key in
             ("model","route","temperature","repeats","fields","payload_templates")},ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    for name in ("prefix_auc","paired_auc","top10_ties","cost_performance","reader_pr_mean4",
                 "reader_distribution_mean4","calibration_valid_prob"):
        shutil.copyfile(STORE.parent/"atlas/multi/figures"/(name+".png"),figures/(name+".png"))
    shutil.copyfile(STORE/"one_draw_choices.png",figures/"one_draw_choices.png")
    ops=json.loads((STORE/"runtime.json").read_bytes())
    flow=pd.read_csv(tables/"cost_by_prefix.csv").set_index("k")
    scores=pd.read_csv(tables/"metrics.csv").query("scope=='all'").set_index("model")
    top=pd.read_csv(tables/"thresholds.csv").query("scope=='all' and policy=='top10'").set_index("model")
    contrast=pd.read_csv(tables/"paired.csv").set_index(["scope","candidate","control"])
    repeat=contrast.loc["all","mean4","mean1"]
    expert=contrast.loc["all","mean4","expert"]
    complete=contrast.loc["all16_valid","mean4","mean1"]
    events=int(scores.at["mean4","events"])
    rowtable="\n".join(f"| {name} | {fmt(scores.at[k,'auc'])} | {fmt(scores.at[k,'ap'])} | {int(top.at[k,'TP'])} |"
                       for k,name in LABELS.items())
    take=("Повторы дали положительный прирост ROC-AUC на полной когорте." if repeat.ci_low>0 else
          "При добавлении повторов ROC-AUC снизился на полной когорте." if repeat.ci_high<0 else
          "Парный интервал изменения ROC-AUC включает ноль.")
    decision=("Ансамбль превысил заранее заданную границу выигрыша над экспертным правилом." if expert.ci_low>.02 else
              "Верхняя граница интервала ниже требуемого выигрыша +0,020 ROC-AUC." if expert.ci_high<.02 else
              "Интервал пересекает заданную границу выигрыша +0,020 ROC-AUC.")
    note=f"""# DeepSeek для ранжирования риска дефолта по кредитным картам

На **1 000 ранее не оценённых картах UCI** двойное среднее DeepSeek при 16 попытках на карту дало **ROC-AUC {fmt(scores.at['mean4','auc'])}**. На тех же картах четыре формата по одному разу дали {fmt(scores.at['mean1','auc'])}, фиксированное экспертное правило — {fmt(scores.at['expert','auc'])}, а LightGBM с размеченной историей — {fmt(scores.at['boosting_full','auc'])}.

Верхние 100 карт по двойному среднему включили **{int(top.at['mean4','TP'])} из {events} дефолтов**, верхние 100 по экспертному правилу — {int(top.at['expert','TP'])}. Разница ROC-AUC «16 ответов минус 4» составила {span(repeat)}. {take} В сравнении с экспертным правилом разница составила {span(expert)}. {decision} [Парные сравнения](tables/paired.csv) · [Интервалы AP и capture@10%](tables/utility_paired.csv)

![ROC-AUC по числу повторов](figures/prefix_auc.png)

## Устройство эксперимента

Единица наблюдения — действующая карта одного тайваньского эмитента в конце сентября 2005 года. Событие — дефолт по оплате в следующем месяце. В запрос попадали системная инструкция и сведения одной карты. Это 23 исходных поля, включая лимит, шесть статусов, счетов и платежей, и 61 производный показатель. Рыночные исходы, примеры других клиентов и значения портфельных частот не передавались. У карты есть собственная шестимесячная история. Информация о публичном датасете могла присутствовать в предобучении модели.

DeepSeek V4.1 Flash, закреплённый снимок 1017, получал четыре идентичных запроса внутри каждого формата при температуре 0,7. Форматы — вероятность, класс 0/1, категории 1–5 и 1–10. Категории линейно переводились в 0…1. Усреднялись валидные повторы каждого формата, затем четыре средних получали одинаковый вес. При полном отсутствии ответа формата применялось фиксированное экспертное правило на карте. На {int(flow.at[4,'cards_all_repeats'])} картах с полными 16 ответами изменение ROC-AUC от повторов составило {span(complete)}. Основной анализ всех 1 000 карт учитывает также изменение покрытия. Интервалы рассчитаны по 2 000 парным групповым перевыборкам. [Протокол](protocol.md) · [Системные сообщения и схема ответа](prompts.json) · [Покрытие](tables/coverage.csv)

| Метод | ROC-AUC | Average precision | Дефолтов в верхних 100 |
|---|---:|---:|---:|
{rowtable}

При четырёх обращениях к модели средняя прямая вероятность дала ROC-AUC {fmt(scores.at['probability_k4','auc'])}. Для 16-ответного ансамбля относительно этого варианта разница составила {span(contrast.loc['all','mean4','probability_k4'])}. Дополнительные попытки дали полное покрытие четырёх форматов на всех картах. Преимущество 16 вызовов по качеству ранжирования не установлено.

## Что это говорит о новом рынке

Результат позволяет оценить поведенческий скоринг действующих карт по одной заявке за раз, когда во время вывода у LLM отсутствует размеченная история портфеля. Исследователям были известны результаты предыдущих когорт того же эмитента при выборе дизайна повторов. Ветвь с историей исходного сегмента отдельно проверяла перенос между диапазонами кредитного лимита у одного эмитента. Логрег и бустинг использовали 24 045 размеченных наблюдений локальной разработки с 5 336 событиями. Тест другого эмитента, нового календарного периода или первичной выдачи ещё предстоит. Среднее класса, категорий и вероятности следует использовать как порядковую оценку. [Проверка калибровки прямой вероятности](tables/probability_quality.csv) · [Указания к данным UCI](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients)

## Следующие проверки качества

На прежней когорте среди 784 карт без текущей положительной просрочки AUC четырёхформатного среднего был 0,578, LightGBM — 0,705. Следующий предложенный парный тест сохраняет один вызов на карту и меняет представление на помесячную таблицу с инструкцией различать ухудшение и восстановление платежей и вернуть порядковый балл 0…1000. Устойчивый прирост такого промпта предстоит проверить на независимом потоке.

Экспертный разбор равных баллов уже проверен разведочно на 1 000 прежних картах. Он прибавил 0,00208 ROC-AUC с парным 95% интервалом от −0,00005 до +0,00431 и выявил 55 дефолтов в верхних 100 вместо 54. Дополнительные варианты — фиксированные вымышленные ориентиры платёжных траекторий и перенос весов из отдельно размеченного рынка при наличии сопоставимого источника. [Результаты разрешения равных баллов](tables/tiebreak_historical.csv) · [Чувствительность к выбору одного повтора](tables/one_draw_choices.csv)

## Графики, расходы и повторный расчёт

Выполнено 16 000 отдельных попыток без повторной отправки ошибок. Получено {ops['scored']} валидных ответов. Потолок пула — 256, измеренный максимум одновременных HTTP POST — {ops['max_active_posts']}. После ответов 429 подача была замедлена. Расход серии по подтверждённым списаниям составил {fmt(ops['confirmed_rub'],2)} ₽, верхняя оценка с резервами — {fmt(ops['branch_upper_rub'],2)} ₽. Верхняя оценка всего проекта — {fmt(ops['project_upper_rub'],2)} ₽ при лимите 1 500 ₽. [Разбивка операций](tables/operations_by_period.csv) · [Пороговые метрики](tables/thresholds.csv) · [Матрицы ошибок](tables/matrices.csv)

![Precision–recall двойного среднего](figures/reader_pr_mean4.png)

Публичный архив содержит офлайн-графики с таблицами, обезличенные данные для пересчёта итоговых сравнений и скрипт воспроизведения. Архив закреплён за версией исследования. [Скачать архив]({REPO}/releases/download/{TAG}/uci350-public.zip) · [Версии библиотек](environment.txt)

После распаковки перейдите в корень архива и выполните команды в Python 3.11 или новее. Скрипт проверяет контрольные суммы всех файлов и повторяет парный бутстрэп без ключа API или сетевых запросов.

```sh
python -m pip install numpy pandas scipy
python public/replay.py
```

Изначальные данные предоставил I-Cheng Yeh. Авторы исследования сформировали разбиения, признаки, прогнозы и производные визуализации. [UCI, DOI 10.24432/C55S3H](https://doi.org/10.24432/C55S3H) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
"""
    (target/"README.md").write_text(note,encoding="utf-8")
    for rel in ("figures/","tables/","protocol.md","prompts.json","environment.txt"):
        note=note.replace("]("+rel,"](public/"+rel)
    note+="\n[Схема исходных данных](schema/taiwan/README.md) · [Код эксперимента](research/taiwan_multi) · [Бустинг и Optuna](research/taiwan/ml_train.py) · [Публичный пересчёт](public/replay.py)\n"
    (root/"README.md").write_text(note,encoding="utf-8")


if __name__=="__main__":
    build()
