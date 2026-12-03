# Проверка доказательств в EpistemeOS

Пакет `credit_scoring_v1` пересчитывает основное парное сравнение learning curve по сохранённым прогнозам для `n=1000`, `seed=0`. Каждый метод должен покрыть один и тот же набор ID ровно один раз. В EpistemeOS попадают метки и две колонки вероятностей после сверки ID, а также SHA-256 обоих файлов-источников. Контраст определён как `prior_linear − logistic` для log loss и ROC-AUC. Для log loss вероятности ограничиваются интервалом `[10⁻⁶, 1−10⁻⁶]`, в ROC-AUC равным баллам присваивается половина веса пары.

- [evidence.json](evidence.json) содержит метрики, хеши исходных файлов, идентификаторы событий и внешний checkpoint Store.
- [receipts.jsonl](receipts.jsonl) содержит receipts, экспортированные самим EpistemeOS.
- [store.zip](store.zip) содержит восстановимый backup Store с событиями и адресуемыми по содержимому артефактами.
- [Код интеграции](../../../research/episteme_credit/run.py) и [domain pack](../../../research/episteme_credit/credit_scoring_v1) находятся в этом репозитории.

Python 3.11+ и Git достаточны. Ключи API и дополнительные зависимости не требуются. Из корня репозитория в PowerShell:

```powershell
git clone https://github.com/AdamCage/EpistemeOS ../EpistemeOS
$epArgs = @(
  "--episteme", "../EpistemeOS",
  "--output", "public/cold-start/episteme",
  "--predictions", "public/cold-start/learning/predictions.csv.gz",
  "--outcomes", "public/cold-start/learning/outcomes.csv"
)
python research/episteme_credit/run.py verify @epArgs
```

Для создания нового Store замените `verify` на `run` и укажите отдельную выходную папку. Новый Store может отличаться идентификаторами и временем событий. Проверка опубликованного Store сравнивает его checkpoint, receipts и выводы hooks с сохранёнными артефактами и сверяет байты восстановленного входа по обеим таблицам. Без аргументов `--predictions` и `--outcomes` доступна проверка самого backup.

Скрипт берёт из Git архив `src` на закреплённом коммите и добавляет пакет в явный реестр временной копии. Исходный checkout пользователя остаётся нетронутым. Первичная программа считает ROC-AUC ранговым методом, повторный расчёт сверяет число пар двоичным поиском и усредняет разность log loss по наблюдениям. EpistemeOS фиксирует протокол до этих двух вычислений и допускает анализ после проверки артефактов. [Закреплённый исходный код EpistemeOS](https://github.com/AdamCage/EpistemeOS/tree/98bfdde732a2122796313b62c6d8ecbeb532a92d).

Исходы этой когорты ранее анализировались, так что claim имеет режим `exploratory` и `scientific_validity=not_assessed`. EpistemeOS назначает ревью, а выводы проверяющего оформляются отдельно. Пакет пересчитывает точечные оценки на тех же строках. Интервалы и анализ всей learning curve находятся в [ветке learning](../learning/). Используется доверенный локальный профиль `trusted_local_python_v1`, который запускает код от имени того же пользователя ОС.
