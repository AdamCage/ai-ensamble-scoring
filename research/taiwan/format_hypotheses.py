"""Four directly elicited, system-only DeepSeek formats with one request each."""

import argparse
import hashlib
import json
import time
import urllib.error
from decimal import Decimal
from urllib.parse import quote

from research.taiwan import system_only as baseline


ROOT = baseline.ROOT
OUT = ROOT / "results/taiwan/format_hypotheses"
CAP = 52_000_000
FORMATS = {
    "probability": ("Estimate the probability of payment default over the next month.", "probability",
                    "a JSON number from 0 to 1 inclusive", None),
    "binary": ("Predict whether payment default will occur over the next month.", "predicted_class",
               "the integer 1 if default is predicted or 0 otherwise", 1),
    "ordinal5": ("Assess relative risk of payment default over the next month.", "risk_level",
                 "an integer level from 1 to 5, with greater values indicating higher risk", 5),
    "ordinal10": ("Assess relative risk of payment default over the next month.", "risk_level",
                  "an integer level from 1 to 10, with greater values indicating higher risk", 10),
}


def _payload(name):
    task, key, format_text, _ = FORMATS[name]
    instruction = (
        f"{task} Return a single JSON object with the keys status and {key}. "
        f"If you can make the requested assessment, use status scored and set {key} to {format_text}. "
        f"If an assessment cannot be made, use status abstain and set {key} to null."
    )
    body = baseline.payload("deepseek_v4_1_flash")
    body["messages"] = [{"role": "system", "content": instruction}]
    return body


def contract():
    OUT.mkdir(parents=True, exist_ok=True)
    paths = {}
    for name in FORMATS:
        body = baseline.canonical(_payload(name)).encode()
        path = OUT / f"{name}.payload.json"
        if path.exists() and path.read_bytes() != body:
            raise ValueError(f"{name}: payload already frozen with a different value")
        if not path.exists():
            baseline._create(path, body)
        paths[name] = {"payload_sha256": hashlib.sha256(body).hexdigest(),
                       "value_key": FORMATS[name][1], "required_type_and_domain": FORMATS[name][2]}
    record = {
        "snapshot": baseline.PINNED, "provider": baseline.REMOTE["deepseek_v4_1_flash"][1],
        "coordinated_cap_rub": CAP / 1e6, "formats": paths,
        "max_calls_per_format": 1, "per_applicant_calls": 0, "client_message_roles": ["system"],
        "scored": "Exact two keys, correct type and inclusive domain",
        "abstain": "Exact two keys, status abstain and null value",
        "tie_policies": ["stable ID at fixed quota", "uniform tie expectation with hypergeometric bounds"],
        "ranking_scope": "Whole-cohort broadcast of a single valid score, no label-based conversion",
    }
    stamp = OUT / "contract.json"
    if not stamp.exists():
        baseline._create(stamp, baseline._raw(record))
    elif baseline._read(stamp) != record:
        raise ValueError("Format contract differs from the frozen record")
    return record


def _decode(name, content):
    _, key, _, levels = FORMATS[name]
    try:
        obj = json.loads(content)
        if not isinstance(obj, dict) or set(obj) != {"status", key}:
            raise ValueError("Shape")
        value = obj[key]
        if obj["status"] == "abstain" and value is None:
            return "abstain", None
        if obj["status"] == "scored":
            if levels is None and type(value) in (float, int) and 0 <= value <= 1:
                return "scored", value
            if levels is not None and type(value) is int and int(levels > 1) <= value <= levels:
                return "scored", value
    except (TypeError, ValueError):
        pass
    return "invalid_response", None


def _events():
    path = OUT / "events.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []


def _append(event):
    with (OUT / "events.jsonl").open("ab") as file:
        file.write(baseline._raw(event) + b"\n")


def send():
    manifest = contract()
    token = baseline.router.read_api_key(ROOT / ".env")
    for name in FORMATS:
        stem = OUT / name
        result_path = stem.with_suffix(".result.json")
        if result_path.exists():
            continue
        marker = stem.with_suffix(".reservation.json")
        if marker.exists():
            raise ValueError(f"{name}: an existing reservation forbids another request")
        reserve, tariff = baseline._route("deepseek_v4_1_flash", token)
        held = sum(r["reserved_micro_rub"] for r in _events() if r["counted"])
        if held + reserve > CAP:
            raise ValueError(f"{name}: insufficient coordinated global format reserve")
        body = baseline._read(stem.with_suffix(".payload.json"))
        exact = hashlib.sha256(baseline.canonical(body).encode()).hexdigest()
        if exact != manifest["formats"][name]["payload_sha256"] or body["messages"] != _payload(name)["messages"]:
            raise ValueError(f"{name}: body differs from frozen system-only request")
        event = {
            "variant": name, "model": baseline.ALIAS, "provider": manifest["provider"],
            "external": True, "attempt_number": 1, "per_applicant_calls": 0, "utc": baseline._utc(),
            "payload_sha256": exact, "reserved_micro_rub": reserve,
        }
        reservation = {**event, "counted": True, "status": "reserved"}
        baseline._create(marker, baseline._raw(reservation))
        _append(reservation)
        baseline._create(stem.with_suffix(".tariff.json"), baseline._raw(tariff))
        begun = time.monotonic()
        result = {**event, "counted": False, "status": "invalid_response", "http_status": None,
                  "value": None, "cost_rub": None, "billing_verified": False}
        try:
            reply = baseline.router.post(body, token, 90)
            result.update(http_status=200, returned_model=reply.get("model"),
                          inference_latency_ms=round((time.monotonic() - begun) * 1000))
            baseline._create(stem.with_suffix(".reply.json"), baseline._raw(baseline._visible_reply(reply)))
            gen = baseline.router.safe_identifier(reply.get("id") or reply.get("_header_generation_id"))
            result["request_id"] = gen
            if gen:
                try:
                    receipt = baseline.router.get_json("/generation?id=" + quote(gen), 20, token)["data"]
                    baseline._create(stem.with_suffix(".receipt.json"), baseline._raw(receipt))
                    cost = baseline.router.nonnegative_number(receipt["total_cost"])
                    if (receipt.get("id") == gen and receipt.get("model") == baseline.PINNED
                            and receipt.get("provider") == manifest["provider"]
                            and baseline.router.micro_rub(cost) <= reserve):
                        result.update(cost_rub=str(cost), billing_verified=True)
                except (KeyError, ValueError, TimeoutError, OSError):
                    pass
            first = (reply.get("choices") or [{}])[0]
            result["finish_reason"] = first.get("finish_reason")
            if result["returned_model"] == baseline.PINNED and result["finish_reason"] == "stop":
                result["status"], result["value"] = _decode(name, first["message"]["content"])
        except urllib.error.HTTPError as error:
            result.update(status="request_rejected", http_status=error.code)
            baseline._create(stem.with_suffix(".reply.json"), baseline._raw({
                "http_status": error.code, "error_body_sha256": hashlib.sha256(error.read(10000)).hexdigest(),
            }))
        except (TimeoutError, urllib.error.URLError, OSError) as error:
            result.update(status="transport_error", error_type=type(error).__name__)
        except (KeyError, TypeError, IndexError, AttributeError, ValueError):
            pass
        result["completed_utc"] = baseline._utc()
        baseline._create(result_path, baseline._raw(result))
        _append(result)
    return report()


def report():
    import pandas as pd

    record = contract()
    events = _events()
    rows = []
    for name in FORMATS:
        path = OUT / f"{name}.result.json"
        if not path.exists():
            continue
        result = baseline._read(path)
        history = [row for row in events if row["variant"] == name]
        if (len(history) != 2 or not history[0]["counted"] or result != history[1]
                or result["payload_sha256"] != record["formats"][name]["payload_sha256"]
                or result["per_applicant_calls"] != 0):
            raise ValueError(f"{name}: invalid global outcome history")
        proof = OUT / f"{name}.reply.json"
        reply = baseline._read(proof) if proof.exists() else {}
        rows.append({**result, **reply.get("usage", {}), "format": name, "global_calls": 1})
    pd.DataFrame(rows).to_csv(OUT / "summary.csv", index=False)
    audit = {
        "global_calls": len(rows), "per_applicant_calls": 0,
        "verified_cost_total_rub": str(sum((Decimal(r["cost_rub"]) for r in rows if r["billing_verified"]), Decimal(0))),
        "unresolved_reserve_rub": sum(r["reserved_micro_rub"] for r in rows if not r["billing_verified"]) / 1e6,
        "cumulative_reserve_rub": sum(r["reserved_micro_rub"] for r in rows) / 1e6,
    }
    (OUT / "audit.json").write_bytes(baseline._raw(audit))
    _atlas(pd.DataFrame(rows))
    return audit


def _atlas(summary, quotas=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from research.taiwan.eda_atlas import Atlas

    atlas = Atlas(ROOT / "results/taiwan/atlas/format_hypotheses")
    labels = {"probability": "Вероятность [0,1]", "binary": "Класс 0/1",
              "ordinal5": "Пять уровней", "ordinal10": "Десять уровней"}
    if len(summary):
        plot = summary.assign(scored=summary["status"].eq("scored").astype(int))
        fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
        for i, row in enumerate(plot.itertuples()):
            ax.scatter(row.scored, i, s=90, c="#286b84" if row.scored else "#b05030")
            text = f"Ответ: {row.value:g}" if row.scored else row.status
            ax.annotate(text, (row.scored, i), xytext=(10, 0), textcoords="offset points", va="center")
        y = np.arange(len(plot))
        ax.set(yticks=y, yticklabels=plot["format"].map(labels),
               xticks=[0, 1], xticklabels=["Без балла", "Есть балл"],
               xlim=(-.28, 1.5), title="DeepSeek · четыре прямых формата · без данных о заявках")
        atlas.save(fig, "direct_answers", "Прямые форматы ответа", "Четыре прямых ответа DeepSeek", plot,
                   "Один глобальный вызов на формат. Вероятность запрошена напрямую и не калибрована.")
    if quotas is not None and len(quotas):
        distinct = quotas.loc[quotas["format"].eq(quotas["format"].iloc[0])]
        for cohort, part in distinct.groupby("cohort"):
            fig, ax = plt.subplots(figsize=(8.5, 4.5), layout="constrained")
            pos = np.arange(len(part))
            ax.errorbar(pos, part["uniform_expected_events"],
                        yerr=[part["uniform_expected_events"] - part["uniform_events_p025"],
                              part["uniform_events_p975"] - part["uniform_expected_events"]],
                        fmt="o", capsize=4, color="#286b84", label="Случайный выбор из равных")
            ax.scatter(pos, part["id_order_events"], marker="D", color="#be522a", label="Разрыв по ID")
            ax.set(xticks=pos, xticklabels=[f"Топ {q:.0%}\nn={n:,}" for q, n in zip(part["quota"], part["selected_n"])],
                   ylabel="Число событий", title=f"{cohort} · сплошное равенство баллов")
            ax.legend()
            atlas.save(fig, f"{cohort}_ties", "Прямые форматы ответа", f"{cohort} · выбор из равных", part,
                       "Все валидные форматы дают те же квоты. Интервал — 2,5-й и 97,5-й процентили гипергеометрического закона.")
    atlas.catalog()


def evaluate():
    import math
    import numpy as np
    import pandas as pd
    from scipy.stats import hypergeom
    from sklearn.metrics import auc, average_precision_score, precision_recall_curve, roc_auc_score
    from research.taiwan.evaluation import COHORTS, checked_pairs
    from research.taiwan.seal import verify

    manifest = verify(require_release=True)
    if any(manifest["files"].get(path.relative_to(ROOT).as_posix()) != hashlib.sha256(path.read_bytes()).hexdigest()
           for path in freeze_paths()):
        raise ValueError("Format responses are absent or modified in the pre-release freeze")
    audit = report()
    if audit["global_calls"] != len(FORMATS):
        raise ValueError("Four format records are required")
    summary = pd.read_csv(OUT / "summary.csv")
    metrics, selections = [], []
    for cohort in COHORTS:
        outcome = checked_pairs(cohort)["y"].sort_index()
        n, events = len(outcome), int(outcome.sum())
        for obj in summary.itertuples():
            available = obj.status == "scored"
            row = {
                "cohort": cohort, "format": obj.format, "n": n, "events": events,
                "prevalence": events / n, "global_score": obj.value, "valid_coverage": float(available),
                "score_available": available, "response_status": obj.status, "distinct_valid_scores": int(available),
                "roc_auc": np.nan, "average_precision": np.nan, "pr_auc_trapezoid": np.nan,
                "brier": np.nan, "log_loss": np.nan,
            }
            if available:
                scores = np.full(n, obj.value)
                precision, recall, _ = precision_recall_curve(outcome, scores)
                row.update(roc_auc=roc_auc_score(outcome, scores),
                           average_precision=average_precision_score(outcome, scores),
                           pr_auc_trapezoid=auc(recall, precision))
                if obj.format == "probability":
                    target = outcome.to_numpy()
                    with np.errstate(divide="ignore"):
                        loss = -np.where(target == 1, np.log(obj.value), np.log1p(-obj.value))
                    row.update(brier=np.mean((target - obj.value) ** 2), log_loss=loss.mean())
                for quota in (.05, .10, .20):
                    k = math.ceil(n * quota)
                    observed = int(outcome.iloc[:k].sum())
                    lo, hi = hypergeom.ppf([.025, .975], n, events, k)
                    selections.append({
                        "cohort": cohort, "format": obj.format, "n": n, "events": events,
                        "quota": quota, "selected_n": k, "id_order_events": observed,
                        "id_order_precision": observed / k, "id_order_capture": observed / events,
                        "uniform_expected_events": k * events / n,
                        "uniform_expected_precision": events / n, "uniform_expected_capture": k / n,
                        "uniform_events_p025": int(lo), "uniform_events_p975": int(hi),
                    })
            metrics.append(row)
    pd.DataFrame(metrics).to_csv(OUT / "released_metrics.csv", index=False)
    quotas = pd.DataFrame(selections)
    quotas.to_csv(OUT / "released_quota_ties.csv", index=False)
    _atlas(summary, quotas=quotas)
    return {"cohorts": list(COHORTS), "metrics_n": len(metrics), "quota_rows": len(selections)}


def freeze_paths():
    return [OUT / "contract.json", OUT / "events.jsonl",
            *sorted(path for path in OUT.glob("*.json")
                    if path.name.endswith((".payload.json", ".reply.json", ".result.json",
                                           ".reservation.json", ".tariff.json", ".receipt.json")))]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["freeze", "send", "report", "evaluate"])
    args = parser.parse_args()
    actions = {"freeze": contract, "send": send, "report": report, "evaluate": evaluate}
    print(actions[args.command]())


if __name__ == "__main__":
    main()
