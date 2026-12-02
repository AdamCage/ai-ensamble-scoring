"""Build an offline atlas from released Taiwan aggregate tables."""

import argparse
import csv
import html
import itertools
import json
import math
import shutil
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TAIWAN = ROOT / "results/taiwan"
PUBLIC = ROOT / "public"
SITE = PUBLIC / "decision-atlas"
GALLERY = TAIWAN / "atlas"
GALLERY_LINK = '<a href="../../../public/decision-atlas/index.html">Атлас выбора модели</a>'
MULTI_TABLES = {
    "metrics", "thresholds", "paired", "utility_paired", "pay_0_slices", "coverage", "cost_by_prefix",
    "cost_by_delivery_order", "probability_quality", "calibration_bins", "quota_ties", "overlap",
    "pairs_exploratory", "probability_common", "bins_common",
}
DECISION_TABLES = {
    "metrics_ranking", "utility_ranking", "utility_overlap", "paired_ranking", "metrics_calibration",
    "bins_calibration", "paired_calibration", "metrics_operations",
}
STUDY_FILES = {
    "REPORT.md": "Отчёт Decision Models", "protocol.md": "Протокол Decision Models",
    "replay.py": "Скрипт повторного расчёта", "predictions.csv": "Прогнозы",
    "coefficients.csv": "Коэффициенты калибровки", "tariffs.json": "Тарифы",
    "reliability.png": "График надёжности", "reliability.csv": "Данные графика надёжности",
    "paired_auc.png": "График парных разниц ROC-AUC", "paired_auc.csv": "Данные графика парных разниц",
    "evidence.json": "Версии моделей и итоги сверки",
}
NAMES = {
    "expert": "Экспертный балл", "boosting": "Бустинг", "logistic": "Логрег",
    "boosting_full": "Бустинг · все поля", "logistic_full": "Логрег · все поля",
    "strict_16": "DeepSeek · строго 16", "tdecision": "TDecision", "drex": "Drex",
    "liquid": "Liquid", "bison": "Bison", "deepseek": "DeepSeek",
    "ensemble": "Ансамбль", "event_rate": "Частота события",
}
HIGHLIGHTS = ("boosting_full", "logistic_full", "mean1", "mean4", "probability_k4", "expert")
FORMATS = {"probability": "вероятность", "binary": "бинарный", "ordinal5": "шкала 5", "ordinal10": "шкала 10"}
SLICES = {"all": "Вся когорта", "common_valid": "Общие валидные ответы", "all16_valid": "Все 16 ответов валидны",
          "pay_nonpositive": "PAY_0 ≤ 0", "pay_nonpositive_common_valid": "PAY_0 ≤ 0 · общие валидные",
          "own_valid": "Собственные валидные ответы", "pay_nonpositive_own_valid": "PAY_0 ≤ 0 · собственные валидные",
          "primary_pair_valid": "Валидны T‑Decision и DeepSeek"}
METHODS = {"raw": "Исходный", "intercept": "Сдвиг интерсепта", "monotone": "Монотонная калибровка",
           "event_rate": "Частота события"}
METRICS = {"roc_auc": "ROC-AUC", "ap": "AP", "brier": "Brier", "log_loss": "Log loss",
           "capture@5": "Полнота топ-5 %", "capture@10": "Полнота топ-10 %", "capture@20": "Полнота топ-20 %"}
HISTORY = {"expert": "Без обучения", "boosting": "Обучение на истории", "logistic": "Обучение на истории",
           "boosting_full": "Обучение на истории", "logistic_full": "Обучение на истории",
           "event_rate": "Оценка на истории"}


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def name(model):
    if model.startswith("mean"):
        return f"DeepSeek · 4 формы × {model[4:]}"
    form, _, repeat = model.partition("_")
    if form in FORMATS:
        setting = "до" if repeat.startswith("k") else "повтор"
        return f"DeepSeek · {FORMATS[form]} · {setting} {repeat[1:]}"
    return NAMES.get(model, model)


def number(value, digits=3, scale=1):
    if value is None or value == "":
        return "—"
    return f"{float(value) * scale:.{digits}f}".replace(".", ",").replace("-", "−")


def percent(value):
    formatted = number(value, 1, 100)
    return formatted + " %" if formatted != "—" else formatted


def interval(low, high, scale=1, digits=3):
    if low in ("", None) or high in ("", None):
        return "—"
    return f"[{number(low, digits, scale)}; {number(high, digits, scale)}]"


def table(title, headings, rows):
    if not rows:
        return ""
    head = "".join(f'<th scope="col">{html.escape(col)}</th>' for col in headings)
    body = []
    for first, *rest in rows:
        cells = "".join(f"<td>{html.escape(str(value))}</td>" for value in rest)
        body.append(f'<tr><th scope="row">{html.escape(str(first))}</th>{cells}</tr>')
    return (f'<div class="table" tabindex="0" role="region" aria-label="{html.escape(title)}">'
            f'<table><caption>{html.escape(title)}</caption><thead><tr>{head}</tr></thead>'
            f'<tbody>{"".join(body)}</tbody></table></div>')


def details(title, content, opened=False):
    state = " open" if opened else ""
    return f'<details{state}><summary>{html.escape(title)}</summary>{content}</details>' if content else ""


def wilson(events, n):
    if not n:
        return None, None
    z = 1.959963984540054
    center = (events + z*z/2) / (n + z*z)
    radius = z * math.sqrt(events*(n-events)/n + z*z/4) / (n + z*z)
    return max(0, center-radius), min(1, center+radius)


def source_files(source, folder, names):
    target = SITE / "tables" / folder
    tables = {}
    for key in names:
        path = source / f"{key}.csv"
        if path.is_file():
            target.mkdir(parents=True, exist_ok=True)
            tables[key] = read(path)
            shutil.copyfile(path, target / path.name)
    return target, tables


def historical_pairs():
    import numpy as np
    from research.evaluate import N_BOOTSTRAP, SEED

    scores = read(TAIWAN / "multi/paired_scores.csv")
    models = list(dict.fromkeys(r["model"] for r in read(PUBLIC / "tables/metrics.csv")))
    overlap, paired = [], []
    for scope, cohort_rows in {"all": scores, "all16_valid": [r for r in scores if r["all16_valid"] == "True"]}.items():
        size = len(cohort_rows)
        group_index = {key: i for i, key in enumerate(sorted({r["group"] for r in cohort_rows}))}
        codes = [group_index[r["group"]] for r in cohort_rows]
        groups = len(group_index)
        rng = np.random.default_rng(SEED)
        weights = np.vstack([np.bincount(rng.integers(groups, size=groups), minlength=groups)
                             for _ in range(N_BOOTSTRAP)]).astype(np.int32)[:, codes]
        weights = np.vstack([np.ones(size, dtype=np.int32), weights])
        outcomes = np.array([int(r["y"]) for r in cohort_rows], dtype=np.int32)
        positives = weights @ outcomes
        negatives = weights.sum(axis=1) - positives
        keep = (positives > 0) & (negatives > 0)
        weights, positives, negatives = weights[keep], positives[keep], negatives[keep]
        ranks = {}
        positions = {}
        capacities = {}
        for model in models:
            order = sorted(range(size), key=lambda i: (-float(cohort_rows[i][model]), cohort_rows[i]["id"]))
            positions[model] = order
            ordered_score = np.array([float(cohort_rows[i][model]) for i in order])
            ordered_weights = weights[:, order]
            event = outcomes[order]
            starts = np.r_[0, np.flatnonzero(np.diff(ordered_score)) + 1]
            tp = np.add.reduceat(ordered_weights * event, starts, axis=1)
            fp = np.add.reduceat(ordered_weights * (1-event), starts, axis=1)
            below = negatives[:, None] - np.cumsum(fp, axis=1)
            ranks[model] = (tp * (below + fp/2)).sum(axis=1) / (positives * negatives)
            prior = np.cumsum(ordered_weights, axis=1) - ordered_weights
            capacities[model] = {}
            for q in (5, 10, 20):
                k = ((positives + negatives)*q + 99) // 100
                taken = np.minimum(ordered_weights, np.maximum(0, k[:, None] - prior))
                capacities[model][q] = (taken @ event) / positives
        for quota in (5, 10, 20):
            k = math.ceil(quota * size / 100)
            selected = {model: set(order[:k]) for model, order in positions.items()}
            for left, right in itertools.combinations(models, 2):
                a, b = selected[left], selected[right]
                common = a & b
                overlap.append(dict(scope=scope, quota=quota, left=left, right=right, selected=k,
                                    overlap=len(common), jaccard=len(common)/len(a | b),
                                    overlapping_events=sum(int(outcomes[x]) for x in common)))
        for left, right in itertools.combinations(models, 2):
            measures = {"roc_auc": ranks[left] - ranks[right],
                        **{f"capture@{q}": capacities[left][q] - capacities[right][q] for q in (5, 10, 20)}}
            for metric, values in measures.items():
                lower, upper = np.quantile(values[1:], (.025, .975))
                paired.append(dict(slice=scope, model=left, reference=right, metric=metric, n=size,
                                   estimate=values[0], lower=lower, upper=upper))
    return overlap, paired


def historical_probability_common():
    """Describe raw probabilities on the common complete-response historical cohort."""
    cohort = [r for r in read(TAIWAN / "multi/paired_scores.csv") if r["all16_valid"] == "True"]
    models = [r["model"] for r in read(PUBLIC / "tables/probability_quality.csv")]
    quality, bins = [], []
    for model in models:
        predictions = [(float(r[model]), int(r["y"])) for r in cohort]
        n = len(predictions)
        events = sum(y for _, y in predictions)
        brier = sum((p-y)**2 for p, y in predictions) / n
        log_loss = -sum(math.log(max(1e-15, p if y else 1-p)) for p, y in predictions) / n
        quality.append(dict(slice="common_valid", model=model, method="raw", n_requested=0, n=n, events=events,
                            brier=brier, log_loss=log_loss))
        for decile in range(10):
            points = [(p, y) for p, y in predictions if min(9, int(p*10)) == decile]
            if not points:
                continue
            count = len(points)
            event = sum(y for _, y in points)
            lo, hi = wilson(event, count)
            bins.append(dict(slice="common_valid", model=model, method="raw", n_requested=0, n=count, events=event,
                             mean_pd=sum(p for p, _ in points)/count, event_rate=event/count,
                             left=decile/10, right=(decile+1)/10, lower=lo, upper=hi))
    return quality, bins


def historical():
    target, data = source_files(PUBLIC / "tables", "multi", [
        "metrics", "thresholds", "paired", "utility_paired", "pay_0_slices", "coverage",
        "cost_by_prefix", "cost_by_delivery_order", "probability_quality", "calibration_bins", "quota_ties",
    ])
    overall = {r["model"]: r for r in data["coverage"]}
    quality = {r["model"]: r for r in data["probability_quality"]}
    costs = {r["k"]: r["confirmed_rub"] for r in data["cost_by_prefix"]}
    format_costs = {form: sum(float(r["confirmed_rub"]) for r in data["cost_by_delivery_order"] if r["format"] == form)
                    for form in FORMATS}
    overlap, paired_exploratory = historical_pairs()
    write(target / "overlap.csv", overlap)
    write(target / "pairs_exploratory.csv", paired_exploratory)
    quality_common, bins_common = historical_probability_common()
    write(target / "probability_common.csv", quality_common)
    write(target / "bins_common.csv", bins_common)
    panels = dict(choice="", find="", calibration="")
    for scope in ("all", "all16_valid"):
        metrics = [r for r in data["metrics"] if r["scope"] == scope]
        metrics.sort(key=lambda r: float(r["auc"]), reverse=True)
        quotas = {(r["model"], int(r["policy"][-2:])): r for r in data["thresholds"]
                  if r["scope"] == scope and r["policy"].startswith("top")}
        choice, choices_other, found, found_other = [], [], [], []
        for r in metrics:
            model = r["model"]
            ll = quality.get(model, {})
            ll_value = ll.get("log_loss") if scope == "all" and ll.get("n") == r["n"] else None
            fee = None
            form, _, repeat = model.partition("_")
            if model.startswith("mean"):
                fee = costs[model[4:]]
            elif model == "strict_16":
                fee = costs["4"]
            elif repeat == "k4":
                fee = format_costs[form]
            coverage = overall[model]["coverage"] if scope == "all" else "1"
            choice_row = (name(model), HISTORY.get(model, "Без обучения"), r["n"], r["events"], number(r["auc"]),
                          quotas[(model, 10)]["TP"], number(ll_value), percent(coverage),
                          number(fee if scope == "all" else None, 2))
            finding = (name(model), *((f'{quotas[(model, q)]["TP"]} / {quotas[(model, q)]["flagged"]}'
                                       f' · {percent(quotas[(model, q)]["capture"])}') for q in (5, 10, 20)))
            if model in HIGHLIGHTS:
                choice.append(choice_row)
                found.append(finding)
            else:
                choices_other.append(choice_row)
                found_other.append(finding)
        heads = ("Модель", "История", "N", "Дефолты", "ROC-AUC", "Дефолты в топ-10 %", "Log loss", "Покрытие", "₽ / 1000")
        paired = [(name(r["candidate"]), name(r["control"]), r["n"], r["events"], number(r["delta_auc"]),
                   interval(r["ci_low"], r["ci_high"]), number(r["effect_boundary"]),
                   "Да" if r["primary"] == "True" else "—") for r in data["paired"] if r["scope"] == scope]
        utility = [(name(r["candidate"]), name(r["control"]), r["n"], r["events"], number(r["delta"], 1, 100),
                    interval(r["ci_low"], r["ci_high"], 100, 1)) for r in data["utility_paired"]
                   if r["scope"] == scope and r["metric"] == "capture_at_10"]
        choice_text = (table("Основные модели", heads, choice)
                       + details("Остальные модели", table("Остальные модели", heads, choices_other))
                       + details("Парные разницы и 95 % ДИ",
                                 table("Разница ROC-AUC", ("Модель", "Сравнение", "N", "Дефолты", "Δ ROC-AUC",
                                                          "95 % ДИ", "Граница эффекта", "Первичное"), paired)
                                 + table("Разница полноты топ-10 %", ("Модель", "Сравнение", "N", "Дефолты",
                                                                     "Δ полноты, п.п.", "95 % ДИ, п.п."), utility), True))
        panels["choice"] += details(SLICES[scope], choice_text, scope == "all")
        overlaps = ""
        for quota in (5, 10, 20):
            different = [(name(r["left"]), name(r["right"]), r["selected"], r["overlap"], percent(r["jaccard"]),
                          r["overlapping_events"]) for r in overlap
                         if r["scope"] == scope and r["quota"] == quota and r["left"] in HIGHLIGHTS and r["right"] in HIGHLIGHTS]
            overlap_text = table(f"Пересечение топ-{quota} %", ("Модель", "Сравнение", "Отобрано каждой", "Пересечение",
                                                                 "Жаккар", "Дефолты в пересечении"), different)
            overlaps += details(f"Пересечение топ-{quota} %", overlap_text, quota == 10)
        finding_heads = ("Модель", "Топ-5 %", "Топ-10 %", "Топ-20 %")
        finding_text = (table("Дефолты / отобранные карты · полнота", finding_heads, found)
                        + details("Остальные модели", table("Дефолты / отобранные карты · полнота", finding_heads, found_other))
                        + overlaps)
        panels["find"] += details(SLICES[scope], finding_text, scope == "all")
    pay_rows = [(name(r["model"]), r["slice"], r["n"], r["events"], number(r["auc"]), number(r["ap"]))
                for r in data["pay_0_slices"] if r["model"] in HIGHLIGHTS]
    panels["find"] += details("Срезы PAY_0", table("Просрочка по последней выписке", ("Модель", "Срез", "N", "Дефолты",
                                                                                    "ROC-AUC", "AP"), pay_rows), True)
    raw_rows = [(name(r["model"]), r["n"], r["events"], percent(r["mean_forecast"]), percent(r["observed_rate"]),
                 number(r["brier"]), number(r["log_loss"])) for r in quality.values()]
    panels["calibration"] = table("Исходные вероятности · валидные ответы", ("Модель", "N", "Дефолты", "Средний прогноз",
                                                                           "Частота дефолта", "Brier", "Log loss"), raw_rows)
    for model in quality:
        bins = []
        for r in data["calibration_bins"]:
            if r["model"] != model or not r["n"] or int(r["n"]) == 0:
                continue
            bounds = f'{percent(r["left"])} – {percent(r["right"])}'
            lo, hi = wilson(int(r["events"]), int(r["n"]))
            bins.append((bounds, r["n"], r["events"], percent(r["mean_forecast"]), percent(r["observed_rate"]),
                         interval(lo, hi, 100, 1)))
        panels["calibration"] += details(name(model), table("Надёжность по интервалам вероятности",
                                                           ("Интервал", "N", "Дефолты", "Средний прогноз",
                                                            "Частота дефолта", "95 % ДИ Уилсона, %"), bins), model == "probability_k4")
    return panels


def decision():
    expected = sorted(DECISION_TABLES)
    source = TAIWAN / "decision"
    missing = [key for key in expected if not (source / f"{key}.csv").is_file()]
    if missing:
        raise FileNotFoundError(f"Decision aggregate CSVs missing: {', '.join(missing)}")
    _, data = source_files(source, "decision", expected)
    panels = dict(choice="", find="", calibration="")
    metrics = data.get("metrics_ranking", [])
    if not metrics:
        return panels
    quality = data.get("metrics_calibration", [])
    utilities = data.get("utility_ranking", [])
    operations = {r["model"]: r for r in data.get("metrics_operations", []) if r.get("split") == "test"}
    for scope in dict.fromkeys(r["slice"] for r in metrics):
        same_scope = [r for r in metrics if r["slice"] == scope]
        quota = {(r["model"], round(float(r["quota"])*100)): r for r in utilities if r["slice"] == scope}
        raw = {r["model"]: r for r in quality if r["method"] == "raw" and r["slice"] == scope}
        rows, found = [], []
        for r in sorted(same_scope, key=lambda item: float(item["roc_auc"] or "-inf"), reverse=True):
            model = r["model"]
            op = operations.get(model, {})
            billed = op.get("confirmed_rub") or op.get("cost_rub") or op.get("billed_rub")
            cost = float(billed)*1000/int(r["n"]) if billed and scope == "all" and int(r["n"]) else None
            test_ll = raw.get(model, {})
            ll = test_ll.get("log_loss") if test_ll.get("n") == r["n"] else None
            rows.append((name(model), HISTORY.get(model, "Без обучения"), r["n"], r["events"],
                         number(r["roc_auc"]), quota.get((model, 10), {}).get("defects", "—"),
                         number(ll), percent(r["coverage"]), number(cost, 2)))
            values = [quota.get((model, q)) for q in (5, 10, 20)]
            found.append((name(model), *((f'{v["defects"]} / {v["selected"]} · {percent(v["capture"])}' if v else "—")
                                          for v in values)))
        choice_text = table("Качество ранжирования, покрытие и расходы", ("Модель", "История", "N", "Дефолты",
                            "ROC-AUC", "Дефолты в топ-10 %", "Log loss", "Покрытие", "₽ / 1000"), rows)
        paired = [(name(r["model"]), name(r["reference"]), METRICS.get(r["metric"], r["metric"]), r["n"],
                   number(r["estimate"]), interval(r["lower"], r["upper"]))
                  for r in data.get("paired_ranking", []) if r["slice"] == scope and r["metric"] in {"roc_auc", "capture@10"}]
        choice_text += details("Парные разницы и 95 % ДИ", table("Модель минус контроль",
                               ("Модель", "Контроль", "Метрика", "N", "Разница", "95 % ДИ"), paired), scope == "all")
        panels["choice"] += details(SLICES.get(scope, scope), choice_text, scope == "all")
        finding_text = table("Дефолты / отобранные карты · полнота", ("Модель", "Топ-5 %", "Топ-10 %", "Топ-20 %"), found)
        for q in (5, 10, 20):
            rows_overlap = [(name(r["model"]), name(r["reference"]), r["overlap"], percent(r["jaccard"]))
                            for r in data.get("utility_overlap", [])
                            if r["slice"] == scope and round(float(r["quota"])*100) == q and "tdecision" in (r["model"], r["reference"])]
            finding_text += details(f"Пересечение топ-{q} %", table(f"Пересечение топ-{q} %",
                                    ("Модель", "Сравнение", "Пересечение", "Жаккар"), rows_overlap), q == 10)
        panels["find"] += details(SLICES.get(scope, scope), finding_text, scope == "all")
    for scope in dict.fromkeys(r["slice"] for r in quality):
        result = ""
        sub = [r for r in quality if r["slice"] == scope]
        bins = [r for r in data.get("bins_calibration", []) if r["slice"] == scope]
        paired = [r for r in data.get("paired_calibration", []) if r["slice"] == scope]
        for model in dict.fromkeys(r["model"] for r in sub):
            model_quality = [r for r in sub if r["model"] == model]
            rows = [(METHODS.get(r["method"], r["method"]), r["n_requested"] if r["method"] != "raw" else "—",
                     r["n_used"] if r["method"] != "raw" else "—", r["n"], r["events"], percent(r["mean_pd"]),
                     percent(r["event_rate"]), number(r["brier"]), number(r["log_loss"]),
                     number(r.get("calibration_intercept")), number(r.get("calibration_slope"))) for r in model_quality]
            run = table("Исходные и калиброванные вероятности", ("Метод", "Запрошено меток", "Использовано меток",
                        "N теста", "Дефолты", "Средний прогноз", "Частота дефолта", "Brier", "Log loss",
                        "Интерсепт", "Наклон"), rows)
            for r in model_quality:
                method, size = r["method"], r["n_requested"]
                bin_rows = []
                for b in bins:
                    if (b["model"], b["method"], b["n_requested"]) != (model, method, size) or not int(b["n"]):
                        continue
                    decile = int(b["bin"]) * 10
                    bin_rows.append((f"{decile}–{decile+10} %", b["n"], b["events"], percent(b["mean_pd"]),
                                     percent(b["event_rate"]), interval(b["lower"], b["upper"], 100, 1)))
                qualifier = METHODS.get(method, method)
                if method != "raw":
                    qualifier += f" · {size} меток"
                run += details(qualifier, table("Надёжность по интервалам вероятности", ("Интервал", "N", "Дефолты",
                               "Средний прогноз", "Частота дефолта", "95 % ДИ Уилсона, %"), bin_rows))
            deltas = [(METHODS.get(r["method"], r["method"]), r["n_requested"], METHODS.get(r["reference"], r["reference"]),
                       METRICS.get(r["metric"], r["metric"]), r["n"], number(r["estimate"]), interval(r["lower"], r["upper"]))
                      for r in paired if r["model"] == model and r.get("uncertainty") == "train_refit_test"]
            run += details("Парные разницы и 95 % ДИ", table("Калиброванный минус контроль",
                           ("Метод", "Метки", "Контроль", "Метрика", "N", "Разница", "95 % ДИ"), deltas))
            result += details(name(model), run, model == "tdecision")
        panels["calibration"] += details(SLICES.get(scope, scope), result, scope == "common_valid")
    return panels


def evidence():
    captions = {
        "metrics": "Ранжирование", "thresholds": "Метрики порогов и квот", "paired": "Парные разницы ROC-AUC",
        "utility_paired": "Парные разницы полноты и AP", "pay_0_slices": "Срезы просрочки PAY_0",
        "coverage": "Покрытие", "cost_by_prefix": "Подтверждённые расходы", "cost_by_delivery_order": "Расходы по формату",
        "probability_quality": "Качество вероятностей",
        "calibration_bins": "Интервалы вероятности", "quota_ties": "Равные баллы на границе квоты",
        "overlap": "Пересечение отборов", "pairs_exploratory": "Диагностические парные интервалы",
        "probability_common": "Качество на картах с 16 ответами", "bins_common": "Интервалы у карт с 16 ответами",
        "metrics_ranking": "Ранжирование", "utility_ranking": "Отборы по квотам",
        "utility_overlap": "Пересечение отборов", "paired_ranking": "Парные разницы ранжирования",
        "metrics_calibration": "Качество вероятностей", "bins_calibration": "Интервалы вероятности",
        "paired_calibration": "Парные разницы калибровки", "metrics_operations": "Операционные метрики",
    }
    output = ""
    for folder, title in (("decision", "Decision Models"), ("multi", "DeepSeek 4×4")):
        links = []
        for path in sorted((SITE / "tables" / folder).glob("*.csv")):
            href = path.relative_to(SITE).as_posix()
            links.append(f'<li><a href="{href}" download>{captions[path.stem]} <span>CSV</span></a></li>')
        if links:
            output += f'<div class="files"><h3>{title}</h3><ul>{"".join(links)}</ul></div>'
    return output


def interactive_data(folder):
    sources = SITE / "tables" / folder
    def rows(file):
        return read(sources / f"{file}.csv")

    if folder == "decision":
        ranking = rows("metrics_ranking")
        utility = [{**r, "quota": round(float(r["quota"]) * 100)} for r in rows("utility_ranking")]
        overlap = [{**r, "quota": round(float(r["quota"]) * 100)} for r in rows("utility_overlap")]
        paired = rows("paired_ranking")
        quality = rows("metrics_calibration")
        bins = [{**r, "left": int(r["bin"])/10, "right": (int(r["bin"])+1)/10} for r in rows("bins_calibration")]
        ops = [r for r in rows("metrics_operations") if r["split"] == "test"]
        for r in ranking:
            op = next((o for o in ops if o["model"] == r["model"]), {})
            fee = op.get("confirmed_rub") or op.get("cost_rub") or op.get("billed_rub")
            r["cost"] = float(fee)*1000/int(r["n"]) if fee and r["slice"] == "all" and int(r["n"]) else None
    else:
        coverage = {r["model"]: r["coverage"] for r in rows("coverage")}
        cost = {f'mean{r["k"]}': r["confirmed_rub"] for r in rows("cost_by_prefix")}
        cost["strict_16"] = cost["mean4"]
        for r in rows("cost_by_delivery_order"):
            key = f'{r["format"]}_k4'
            cost[key] = cost.get(key, 0) + float(r["confirmed_rub"])
        ranking = [dict(slice=r["scope"], model=r["model"], n=r["n"], events=r["events"], roc_auc=r["auc"],
                        coverage=coverage[r["model"]] if r["scope"] == "all" else 1,
                        cost=cost.get(r["model"]) if r["scope"] == "all" else None) for r in rows("metrics")]
        utility = [dict(slice=r["scope"], model=r["model"], quota=int(r["policy"][-2:]), selected=r["flagged"],
                        defects=r["TP"], capture=r["capture"]) for r in rows("thresholds") if r["policy"].startswith("top")]
        overlap = [dict(slice=r["scope"], model=r["left"], reference=r["right"], quota=int(r["quota"]),
                        overlap=r["overlap"], jaccard=r["jaccard"], overlapping_events=r["overlapping_events"])
                   for r in rows("overlap")]
        paired = rows("pairs_exploratory")
        paired += [dict(slice=r["scope"], model=r["candidate"], reference=r["control"], metric="roc_auc", n=r["n"],
                        estimate=r["delta_auc"], lower=r["ci_low"], upper=r["ci_high"], status=r["status"])
                   for r in rows("paired")]
        quality = [dict(slice="own_valid", method="raw", n_requested=0, **r) for r in rows("probability_quality")]
        quality += rows("probability_common")
        bins = []
        for r in rows("calibration_bins"):
            if not int(r["n"]):
                continue
            lo, hi = wilson(int(r["events"]), int(r["n"]))
            bins.append(dict(slice="own_valid", method="raw", n_requested=0,
                             mean_pd=r["mean_forecast"], event_rate=r["observed_rate"], lower=lo, upper=hi, **r))
        bins += rows("bins_common")
    return dict(ranking=ranking, utility=utility, overlap=overlap, paired=paired, quality=quality, bins=bins,
                defaults=["tdecision", "deepseek"] if folder == "decision" else ["mean4", "mean1"])


def study_links():
    files = study_files()
    if not files:
        return ""
    links = "".join(f'<li><a href="{html.escape(p.relative_to(SITE).as_posix())}">'
                    f'{html.escape(STUDY_FILES[p.name])} <span>{p.suffix[1:].upper()}</span></a></li>' for p in files)
    return f'<div class="files"><h3>Воспроизведение Decision Models</h3><ul>{links}</ul></div>'


def study_files():
    study = SITE / "study"
    candidates = [study / name for name in STUDY_FILES]
    return [p for p in candidates if p.is_file() and not p.is_symlink() and p.resolve().is_relative_to(study.resolve())]


def link_gallery():
    entry = GALLERY / "index.html"
    catalog = GALLERY / "catalog.html"
    page = entry.read_bytes()
    if b'<div class="grid">' in page:
        catalog.write_bytes(gallery_with_backlink(page))
    if not catalog.is_file() or b'<div class="grid">' not in catalog.read_bytes():
        raise ValueError(f"Gallery content missing: {catalog}")
    entry.write_text(redirect("../../../public/decision-atlas/index.html"), encoding="utf-8")


def gallery_with_backlink(page):
    if b'<div class="grid">' not in page or b"<h1>" not in page:
        raise ValueError("Historical gallery has no figure grid or heading")
    return page if GALLERY_LINK.encode() in page else page.replace(b"<h1>", f" · {GALLERY_LINK}<h1>".encode(), 1)


def redirect(url):
    return ('<!doctype html><html lang="ru"><meta charset="utf-8">'
            f'<meta http-equiv="refresh" content="0;url={url}">'
            '<title>Атлас выбора модели</title>'
            f'<a href="{url}">Открыть атлас выбора модели</a></html>')


def build(include_decision=False):
    multi = historical()
    latest = decision() if include_decision else {}
    if include_decision and not latest["choice"]:
        raise ValueError("Decision ranking aggregates are missing")
    if not include_decision and (SITE / "tables/decision").is_dir():
        raise ValueError("Decision tables already exist. Rebuild with --include-decision once aggregates are released.")
    old = f'<div class="series" data-series="multi"{" hidden" if latest else ""}>'
    new = '<div class="series" data-series="decision">'
    selector = ('<fieldset><legend>Серия</legend><label><input type="radio" name="series" value="decision" checked> Decision Models</label>'
                '<label><input type="radio" name="series" value="multi"> DeepSeek 4×4</label></fieldset>' if latest else "")
    series_name = "Decision Models и DeepSeek 4×4" if latest else "DeepSeek 4×4"
    context = f"<p>{series_name} · Тайвань, сентябрь 2005 · дефолт в следующем месяце.</p>"
    notes = {
        "choice": "<p>Расходы по чекам относятся к выполненной серии. Покрытие показывает долю карт со своим баллом до экспертной подстановки. Прочерк обозначает отсутствие сопоставимой оценки.</p>",
        "find": "<p>Полнота — доля всех дефолтов среза среди отобранных карт. При равных баллах карты упорядочены по псевдо-ID.</p>",
        "calibration": "<p>В исторической серии проверены исходные вероятности. ДИ Уилсона относятся к частоте дефолта в интервале.</p>",
    }
    latest_notes = {
        "choice": "<p>При отсутствии собственного балла для ранжирования применяется экспертный. Log loss берётся из сравнения на общих валидных ответах, когда состав среза совпадает. Прочерк обозначает отсутствие сопоставимой оценки.</p>",
        "find": notes["find"],
        "calibration": "<p>Размеры 100, 250, 500 и 1 000 относятся к истории калибровки. Оценки сравниваются на общих валидных тестовых картах. ДИ Уилсона относятся к частоте дефолта в интервале.</p>",
    }
    section_names = {"choice": "Выбор модели", "find": "Кого находит", "calibration": "Калибровка"}
    sections = []
    for key, title in section_names.items():
        new_panel = new + latest_notes[key] + latest[key] + "</div>" if latest else ""
        panel = (SITE / f"{key}.html").read_text(encoding="utf-8")
        sections.append(f'<section id="{key}" aria-labelledby="{key}-title"><h2 id="{key}-title">{title}</h2>{panel}'
                        + details("Полные таблицы", f'{new_panel}{old}{notes[key]}{multi[key]}</div>') + "</section>")
    template = (SITE / "layout.html").read_text(encoding="utf-8")
    figures = len(read(GALLERY / "all_figures.csv"))
    contract = {"multi": interactive_data("multi")}
    if include_decision:
        contract["decision"] = interactive_data("decision")
    models = {r["model"] for data in contract.values() for key in ("ranking", "quality") for r in data[key]}
    contract["names"] = {model: name(model) for model in sorted(models)}
    contract["history"] = HISTORY
    contract["slices"] = SLICES
    data = json.dumps(contract, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
    page = (template.replace("{{CONTEXT}}", context).replace("{{SERIES}}", selector)
            .replace("{{SECTIONS}}", "".join(sections)).replace("{{FILES}}", study_links() + evidence())
            .replace("{{DATA}}", data)
            .replace("{{FIGURES}}", str(figures)))
    (SITE / "index.html").write_text(page, encoding="utf-8")
    link_gallery()
    return figures


def package():
    import hashlib

    base = ROOT / "results/uci350-public.zip"
    target = ROOT / "results/decision-atlas-offline.zip"
    working = target.with_suffix(".tmp")
    paths = [SITE / name for name in ("index.html", "atlas.css", "atlas.js", "README.md")]
    paths.extend(study_files())
    for folder, names in (("multi", MULTI_TABLES), ("decision", DECISION_TABLES)):
        paths.extend(SITE / "tables" / folder / f"{name}.csv" for name in names)
    additions = {p.relative_to(ROOT).as_posix(): p.read_bytes() for p in sorted(paths)
                 if p.is_file() and not p.is_symlink() and p.resolve().is_relative_to(SITE.resolve())}
    legacy = GALLERY.relative_to(ROOT).as_posix()
    with zipfile.ZipFile(base) as prior:
        inventory = json.loads(prior.read("CONTENTS.json"))
        if len(prior.infolist()) != len(inventory) + 1 or set(prior.namelist()) != set(inventory) | {"CONTENTS.json"}:
            raise ValueError("Source public archive and inventory differ")
        additions[f"{legacy}/catalog.html"] = gallery_with_backlink(prior.read(f"{legacy}/index.html"))
        additions[f"{legacy}/index.html"] = redirect("../../../public/decision-atlas/index.html").encode()
        additions["index.html"] = redirect("public/decision-atlas/index.html").encode()
        with zipfile.ZipFile(working, "w", zipfile.ZIP_DEFLATED, compresslevel=4) as archive:
            for name_ in sorted(inventory.keys() - additions.keys()):
                with prior.open(name_) as source, archive.open(name_, "w", force_zip64=True) as dest:
                    shutil.copyfileobj(source, dest)
            for name_, contents in sorted(additions.items()):
                archive.writestr(name_, contents)
                inventory[name_] = {"bytes": len(contents), "sha256": hashlib.sha256(contents).hexdigest()}
            archive.writestr("CONTENTS.json", json.dumps(inventory, ensure_ascii=False, indent=2))
    with zipfile.ZipFile(working) as archive:
        if len(archive.infolist()) != len(inventory) + 1 or set(archive.namelist()) != set(inventory) | {"CONTENTS.json"}:
            raise ValueError("Offline ZIP inventory differs")
        for name_, expected in inventory.items():
            with archive.open(name_) as stream:
                sha256 = hashlib.file_digest(stream, "sha256").hexdigest()
            if archive.getinfo(name_).file_size != expected["bytes"] or sha256 != expected["sha256"]:
                raise ValueError(f"Offline ZIP verification failed: {name_}")
    working.replace(target)
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--include-decision", action="store_true", help="Use published decision aggregate CSVs")
    parser.add_argument("--zip", action="store_true", help="Also build a separate local offline ZIP")
    args = parser.parse_args()
    print(f"Atlas built. Archived figures: {build(args.include_decision)}.")
    if args.zip:
        print(package())
