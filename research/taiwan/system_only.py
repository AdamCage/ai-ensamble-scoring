"""A single global system-only response per model, with no case-level inputs."""

import argparse
import hashlib
import json
import time
import urllib.error
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from urllib.parse import quote

from research import llm_routerai as router
from research.llm import EXTERNAL_MODELS, MODELS, canonical


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/taiwan/system_only"
ALIAS = "~deepseek/deepseek-v4-flash-latest"
PINNED = "deepseek/deepseek-v4.1-flash-1017"
LOCAL = {name.replace(":", "_"): name for name in MODELS}
REMOTE = {
    "gpt_4_1_mini": ("openai/gpt-4.1-mini", EXTERNAL_MODELS["openai/gpt-4.1-mini"]),
    "gemini_3_1_flash_lite": ("google/gemini-3.1-flash-lite", EXTERNAL_MODELS["google/gemini-3.1-flash-lite"]),
    "deepseek_v4_1_flash": (ALIAS, "deepinfra"),
}
SYSTEM = (
    "Assess the relative risk of payment default over the next month. "
    "Return a single JSON object with the keys status and risk_score. "
    "For an assessment use status scored and an integer risk_score from 0 to 100, "
    "where larger values mean higher risk. If an assessment cannot be made, use "
    "status abstain and a null risk_score."
)
MAX_TOKENS = 128
CAP_MICRO_RUB = 150_000_000


def _utc():
    return datetime.now(timezone.utc).isoformat()


def payload(name):
    base = {"messages": [{"role": "system", "content": SYSTEM}], "stream": False}
    if name in LOCAL:
        return {**base, "model": LOCAL[name], "format": "json",
                "options": {"temperature": 0, "num_ctx": 4096, "num_predict": MAX_TOKENS, "seed": 20261130}}
    model, provider = REMOTE[name]
    return {**base, "model": model, "temperature": 0, "max_tokens": MAX_TOKENS,
            "response_format": {"type": "json_object"},
            "provider": {"only": [provider], "allow_fallbacks": False, "require_parameters": True}}


def _create(path, raw):
    with path.open("xb") as file:
        file.write(raw)


def _raw(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, default=str).encode()


def _append(event):
    with (OUT / "events.jsonl").open("ab") as file:
        file.write(_raw(event) + b"\n")


def _prior_reserves():
    path = OUT / "events.jsonl"
    if not path.exists():
        return 0
    return sum(row["reserved_micro_rub"] for row in map(json.loads, path.read_text(encoding="utf-8").splitlines())
               if row["external"] and row["counted"])


def _route(name, token):
    model, provider = REMOTE[name]
    data = router.get_json(f"/models/{model}/endpoints", 20, token)["data"]
    if data["id"] != model or (model == ALIAS and "1017" not in data["name"]):
        raise ValueError("Unexpected provider catalogue model")
    endpoint, = [route for route in data["endpoints"] if route["tag"] == provider]
    if endpoint["status"] != 0 or endpoint["variable_pricings"]:
        raise ValueError("Unavailable or unbounded provider route")
    if not {"response_format", "max_tokens", "temperature"} <= set(endpoint["supported_parameters"]):
        raise ValueError("Provider route lacks the required parameters")
    rates, units = endpoint["pricing"], endpoint["pricing_units"]
    if rates.keys() != units.keys() or not {"prompt", "completion"} <= rates.keys():
        raise ValueError("Price without admissible units")
    # Reserve the full text context and any separate reasoning allowance.
    context = endpoint["context_length"]
    output = endpoint["max_completion_tokens"]
    if type(context) is not int or type(output) is not int or context < 32 or output < MAX_TOKENS:
        raise ValueError("Missing or unusable provider token ceilings")
    bound = Decimal(0)
    for kind, rate in rates.items():
        unit = units[kind]
        if unit == "request":
            quantity = 1
        elif unit == "token" and kind in {"audio", "image", "input_audio_cache"}:
            quantity = 0
        elif unit == "token" and kind == "completion":
            quantity = MAX_TOKENS
        elif unit == "token" and kind == "internal_reasoning":
            quantity = output
        elif unit == "token":
            quantity = context
        else:
            raise ValueError("Unrecognized pricing unit")
        bound += router.nonnegative_number(rate) * quantity
    reserved = router.micro_rub(bound)
    remaining, _ = router.key_remaining(token, 20)
    if _prior_reserves() + reserved > CAP_MICRO_RUB or (remaining is not None and router.micro_rub(remaining) < reserved):
        raise ValueError("Insufficient approved global reserve or key headroom")
    return reserved, endpoint


def _response(content):
    try:
        obj = json.loads(content)
        if not isinstance(obj, dict) or set(obj) != {"status", "risk_score"}:
            raise ValueError("Unexpected object keys")
        value = obj["risk_score"]
        if obj["status"] == "scored" and type(value) is int and 0 <= value <= 100:
            return "scored", value
        if obj["status"] == "abstain" and value is None:
            return "abstain", None
    except (ValueError, TypeError):
        pass
    return "invalid_response", None


def _visible_reply(reply):
    """Keep final visible content and transport metadata only."""
    data = {"sha256_decoded_reply": hashlib.sha256(_raw(reply)).hexdigest()}
    for key in ("id", "_header_generation_id", "_header_request_id", "model", "created", "created_at",
                "done", "done_reason", "prompt_eval_count", "eval_count", "total_duration", "load_duration"):
        if key in reply:
            data[key] = reply[key]
    if "usage" in reply and isinstance(reply["usage"], dict):
        data["usage"] = {k: v for k, v in reply["usage"].items()
                         if k in {"prompt_tokens", "completion_tokens", "total_tokens", "cost"}}
    for key, message in (("message", reply.get("message") or {}),
                         ("choice", (reply.get("choices") or [{}])[0])):
        if message:
            content = message.get("message", message)
            data[key] = {k: content[k] for k in ("content", "refusal") if k in content}
            if "finish_reason" in message:
                data[key]["finish_reason"] = message["finish_reason"]
    return data


def run(name, port):
    OUT.mkdir(parents=True, exist_ok=True)
    stem = OUT / name
    result_path = stem.with_suffix(".result.json")
    marker = stem.with_suffix(".reservation.json")
    if result_path.exists():
        return json.loads(result_path.read_text(encoding="utf-8"))
    if marker.exists():
        raise ValueError("An attempt is already reserved. A second request is forbidden.")
    body = payload(name)
    body_bytes = canonical(body).encode()
    external = name in REMOTE
    token = router.read_api_key(ROOT / ".env") if external else None
    reserved, tariff = _route(name, token) if external else (0, None)
    _create(stem.with_suffix(".payload.json"), body_bytes)
    event = {"variant": name, "model": body["model"],
             "provider": REMOTE[name][1] if external else "Ollama loopback",
             "payload_sha256": hashlib.sha256(body_bytes).hexdigest(),
             "external": external, "attempt_number": 1, "per_applicant_calls": 0,
             "reserved_micro_rub": reserved, "utc": _utc()}
    reservation = {**event, "counted": True, "status": "reserved"}
    _create(marker, _raw(reservation))
    _append(reservation)
    if tariff is not None:
        _create(stem.with_suffix(".tariff.json"), _raw(tariff))
    started = time.monotonic()
    result = {**event, "counted": False, "status": "invalid_response", "http_status": None,
              "transport_accepted": False, "score": None, "cost_rub": None if external else "0",
              "billing_verified": not external, "latency_ms": None}
    try:
        if external:
            reply = router.post(body, token, 90)
        else:
            from research.taiwan import llm_ollama
            llm_ollama.PORT = port
            reply = llm_ollama.request("/api/chat", 90, body)
        result.update(http_status=200, transport_accepted=True)
        _create(stem.with_suffix(".reply.json"), _raw(_visible_reply(reply)))
        observed_model = reply.get("model")
        result["returned_model"] = observed_model
        expected = PINNED if body["model"] == ALIAS else body["model"]
        permitted = {expected, expected.split("/", maxsplit=1)[-1]} if external else {expected}
        if external:
            generation_id = router.safe_identifier(
                reply.get("id") or reply.get("_header_generation_id") or reply.get("_header_request_id")
            )
            result["request_id"] = generation_id
            if generation_id:
                try:
                    receipt = router.get_json("/generation?id=" + quote(generation_id), 20, token)["data"]
                    _create(stem.with_suffix(".receipt.json"), _raw(receipt))
                    cost = router.nonnegative_number(receipt["total_cost"])
                    if receipt.get("model") in permitted and router.micro_rub(cost) <= reserved:
                        result.update(cost_rub=str(cost), billing_verified=True)
                except (KeyError, ValueError, TimeoutError, OSError):
                    pass
            choice = reply["choices"][0]
            result["finish_reason"] = choice.get("finish_reason")
            if observed_model in permitted and choice.get("finish_reason") == "stop":
                result["status"], result["score"] = _response(choice["message"]["content"])
        elif observed_model in permitted and reply.get("done") is True and reply.get("done_reason") == "stop":
            result["status"], result["score"] = _response(reply["message"]["content"])
    except urllib.error.HTTPError as error:
        result.update(status="request_rejected", http_status=error.code)
        content = error.read(10000)
        _create(stem.with_suffix(".reply.json"), _raw({
            "http_status": error.code, "error_body_sha256": hashlib.sha256(content).hexdigest(),
            "http_reason": str(error.reason),
        }))
    except (TimeoutError, urllib.error.URLError, OSError) as error:
        result.update(status="transport_error", error_type=type(error).__name__)
    except (AttributeError, IndexError, KeyError, TypeError, ValueError):
        pass
    result["latency_ms"] = round((time.monotonic() - started) * 1000)
    result["completed_utc"] = _utc()
    _create(result_path, _raw(result))
    _append(result)
    return result


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def validated_rows(require_complete=False):
    """Audit the original terminal record and visible reply without posting."""
    rows = []
    events_path = OUT / "events.jsonl"
    events = [json.loads(line) for line in events_path.read_text(encoding="utf-8").splitlines()]
    for name in (*LOCAL, *REMOTE):
        prefix = OUT / name
        path = prefix.with_suffix(".result.json")
        if not path.exists():
            if require_complete:
                raise ValueError(f"Missing terminal record for {name}")
            continue
        result = _read(path)
        history = [event for event in events if event["variant"] == name]
        if len(history) != 2 or not history[0]["counted"] or result != history[-1]:
            raise ValueError(f"Unexpected global event history for {name}")
        exact_payload = prefix.with_suffix(".payload.json").read_bytes()
        messages = json.loads(exact_payload)["messages"]
        if (messages != [{"role": "system", "content": SYSTEM}]
                or hashlib.sha256(exact_payload).hexdigest() != result["payload_sha256"]
                or result["per_applicant_calls"] != 0):
            raise ValueError(f"Payload contract or digest changed for {name}")
        reply_path = prefix.with_suffix(".reply.json")
        reply = _read(reply_path) if reply_path.exists() else {}
        visible = reply.get("choice", reply.get("message", {}))
        end = visible.get("finish_reason", reply.get("done_reason"))
        raw_status = result["status"]
        final_status, score = raw_status, result["score"]
        reason = "validated_terminal_record"
        if (name == "gpt_4_1_mini" and raw_status == "invalid_response"
                and result.get("returned_model") == "gpt-4.1-mini-2025-04-14"
                and result.get("billing_verified") and end == "stop"):
            receipt = _read(prefix.with_suffix(".receipt.json"))
            if (receipt.get("id") != result.get("request_id") or receipt.get("model") != REMOTE[name][0]
                    or receipt.get("provider") != REMOTE[name][1] or receipt.get("has_web_search") is not False):
                raise ValueError("GPT snapshot alias receipt mismatch")
            final_status, score = _response(visible.get("content"))
            reason = "provider_snapshot_alias_reconciled_offline"
        elif raw_status == "invalid_response":
            reason = "incomplete_visible_output" if end == "length" else "no_valid_visible_message"
        rows.append({
            "variant": name, "model": result["model"], "returned_model": result.get("returned_model"),
            "provider": result["provider"], "external": result["external"],
            "original_status": raw_status, "final_status": final_status, "status_basis": reason,
            "score_0_100": score, "http_status": result["http_status"], "finish_reason": end,
            "transport_accepted": result["transport_accepted"],
            "visible_content": visible.get("content"), "global_calls": 1,
            "per_applicant_calls": result["per_applicant_calls"], "latency_ms_including_receipt": result["latency_ms"],
            "billing_verified": result["billing_verified"], "cost_rub": result["cost_rub"],
            "reserved_rub": result["reserved_micro_rub"] / 1e6,
            "unresolved_reserve_rub": 0.0 if result["billing_verified"] else result["reserved_micro_rub"] / 1e6,
            "payload_sha256": result["payload_sha256"],
        })
    return rows


def _atlas(rows, cohort_rows=None, matrices=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    from research.taiwan.eda_atlas import Atlas

    atlas = Atlas(ROOT / "results/taiwan/atlas/system_only")
    raw = pd.DataFrame(rows)
    sample = raw.assign(valid=raw["final_status"].eq("scored").astype(int))
    fig, ax = plt.subplots(figsize=(9, 4.5), layout="constrained")
    y = np.arange(len(sample))
    ax.scatter(sample["valid"], y, c=np.where(sample["valid"].eq(1), "#287747", "#cc5d44"), s=95)
    for i, row in enumerate(sample.itertuples()):
        note = f"балл {row.score_0_100:.0f}" if row.valid else row.final_status
        ax.annotate(note, (row.valid, i), xytext=(10, 0), textcoords="offset points", va="center")
    ax.set(yticks=y, yticklabels=sample["variant"], xticks=[0, 1],
           xticklabels=["Нет валидного балла", "Есть глобальный балл"], xlim=(-.28, 1.43),
           title="Один глобальный вызов на модель · ровно одно сообщение system")
    atlas.save(fig, "global_status", "System-only", "Результат глобальных запросов", sample,
               "Валидность относится к одному системному сообщению. Отправок на заявку было ноль.")
    if cohort_rows is not None:
        table = pd.DataFrame(cohort_rows)
        subset = table.loc[table["model"].eq("neutral_constant_reference")].copy()
        fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
        xy = np.arange(len(subset))
        ax.scatter(xy, subset["roc_auc"], label="ROC-AUC", color="#285d92", s=72)
        ax.scatter(xy, subset["ap"], label="AP = доля событий", color="#d05e21", s=72)
        ax.set(ylim=(0, 1), xticks=xy,
               xticklabels=[f"{name}\nn={n:,}, событий {e:,}"
                            for name, n, e in zip(subset["cohort"], subset["n"], subset["events"])],
               title="Нейтральный одинаковый ранг для каждого наблюдения", ylabel="Значение")
        ax.legend()
        atlas.save(fig, "constant_rank", "System-only", "Дискриминация постоянного ранга", subset,
                   "Числовой глобальный ответ имеет те же метрики. При отсутствии валидного ответа метрики модели не определены.")
    if matrices is not None:
        import seaborn as sns
        from research.taiwan.classification_atlas import POLICIES

        measured = matrices.loc[matrices["score_available"] & matrices["kind"].eq("actual_model")]
        for cohort, part in measured.groupby("cohort"):
            models = part["variant"].unique()
            fig, axes = plt.subplots(len(models), len(POLICIES), squeeze=False, figsize=(12, 2.8 * len(models)),
                                     layout="constrained")
            for i, variant in enumerate(models):
                for j, (policy, label) in enumerate(POLICIES.items()):
                    source = part.loc[part["variant"].eq(variant) & part["policy"].eq(policy)]
                    counts = source.pivot(index="actual", columns="predicted", values="count").astype(int)
                    shares = source.pivot(index="actual", columns="predicted", values="share_actual")
                    ax = axes[i, j]
                    sns.heatmap(shares, annot=counts, fmt="d", vmin=0, vmax=1, cmap="Blues", cbar=False,
                                square=True, ax=ax)
                    ax.set(title=("Балл ≥ 50" if policy == "p50" else label) if i == 0 else "", xlabel="Прогноз",
                           ylabel=f"{variant}\nФакт" if j == 0 else "Факт")
            title = f"{cohort} · матрицы числовых глобальных ответов"
            fig.suptitle(title)
            atlas.save(fig, f"{cohort}_classification", "System-only", title, part,
                       "Число записей в ячейке, цвет — доля среди фактического класса. Квоты разрывают все ничьи по ID.")
    atlas.catalog()


def report(require_complete=False):
    import pandas as pd

    rows = validated_rows(require_complete=require_complete)
    pd.DataFrame(rows).drop(columns="visible_content").to_csv(OUT / "summary.csv", index=False)
    external = [row for row in rows if row["external"]]
    audit = {
        "global_calls": len(rows), "per_applicant_calls": 0,
        "remote_calls": len(external), "local_calls": len(rows) - len(external),
        "verified_cost_total_rub": str(sum((Decimal(row["cost_rub"]) for row in external if row["billing_verified"]),
                                           start=Decimal(0))),
        "unresolved_reserve_rub": str(sum((Decimal(str(row["unresolved_reserve_rub"])) for row in external),
                                          start=Decimal(0))),
        "prompt_sha256": hashlib.sha256(SYSTEM.encode()).hexdigest(),
    }
    (OUT / "audit.json").write_bytes(_raw(audit))
    _atlas(rows)
    return audit


def _classify(cohort, cohort_frame, responses):
    import numpy as np
    import pandas as pd
    from research.taiwan.classification_atlas import METRICS, POLICIES, RANKING, plan, rate

    labels = cohort_frame[["y"]].copy()
    n = len(labels)
    events = int(labels.y.sum())
    metrics, matrices = [], []
    for response in responses:
        variant = response["variant"]
        valid = response["final_status"] == "scored"
        core = {
            "cohort": cohort, "variant": variant,
            "kind": "mathematical_reference" if variant == "neutral_constant_reference" else "actual_model",
            "n": n, "events": events, "score_available": valid, "coverage": float(valid),
            "response_status": response["final_status"], "global_score_0_100": response["score_0_100"],
        }
        cm, ranking = {}, dict.fromkeys(RANKING, np.nan)
        if valid:
            data = labels.assign(constant=response["score_0_100"])
            result = plan(data, "constant", decision_point=50)(np.ones(n, dtype=int))
            if result is not None:
                cm, ranking = result
        empty = dict.fromkeys([*METRICS, "TP", "FP", "TN", "FN"], np.nan)
        for key in POLICIES:
            estimates = cm.get(key, empty)
            metrics.append({**core, "policy": key, **estimates, **ranking})
            tn, fp, fn, tp = [estimates[label] for label in ("TN", "FP", "FN", "TP")]
            for actual, predicted, count, actual_total, predicted_total in (
                (0, 0, tn, tn + fp, tn + fn), (0, 1, fp, tn + fp, fp + tp),
                (1, 0, fn, fn + tp, tn + fn), (1, 1, tp, fn + tp, fp + tp),
            ):
                matrices.append({
                    **core, "policy": key, "actual": actual, "predicted": predicted, "count": count,
                    "share_actual": rate(count, actual_total), "share_predicted": rate(count, predicted_total),
                    "share_all": rate(count, n),
                })
    return pd.DataFrame(metrics), pd.DataFrame(matrices)


def evaluate():
    import numpy as np
    import pandas as pd
    from sklearn.metrics import average_precision_score, roc_auc_score
    from research.taiwan.evaluation import COHORTS, checked_pairs
    from research.taiwan.seal import verify

    freeze = verify(require_release=True)
    for path in freeze_paths():
        key = path.relative_to(ROOT).as_posix()
        if freeze["files"].get(key) != hashlib.sha256(path.read_bytes()).hexdigest():
            raise ValueError(f"Global status source is absent or mismatched in release binding: {key}")
    response_rows = validated_rows(require_complete=True)
    rows, classifications, matrices = [], [], []
    for cohort in COHORTS:
        frame = checked_pairs(cohort)
        labels = frame["y"].to_numpy()
        reference = response_rows + [{"variant": "neutral_constant_reference", "final_status": "scored", "score_0_100": 50}]
        details, grids = _classify(cohort, frame, reference)
        classifications.append(details)
        matrices.append(grids)
        for result in reference:
            scored = result["final_status"] == "scored"
            scores = np.full(len(labels), result["score_0_100"], dtype=float) if scored else None
            rows.append({
                "cohort": cohort, "model": result["variant"], "n": len(labels), "events": int(labels.sum()),
                "kind": "mathematical_reference" if result["variant"] == "neutral_constant_reference" else "actual_model",
                "prevalence": labels.mean(), "response_status": result["final_status"],
                "valid_coverage": float(scored), "distinct_valid_scores": int(scored),
                "constant_score_0_100": result["score_0_100"],
                "roc_auc": roc_auc_score(labels, scores) if scored else np.nan,
                "ap": average_precision_score(labels, scores) if scored else np.nan,
            })
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "released_cohort_metrics.csv", index=False)
    pd.concat(classifications, ignore_index=True).to_csv(OUT / "classification_metrics.csv", index=False)
    grids = pd.concat(matrices, ignore_index=True)
    grids.to_csv(OUT / "classification_matrices.csv", index=False)
    _atlas(response_rows, cohort_rows=rows, matrices=grids)


def freeze_paths():
    """System-only files required by the evaluation's release binding."""
    return [
        OUT / "events.jsonl",
        *sorted(path for path in OUT.glob("*.json")
                if path.name.endswith((".payload.json", ".reply.json", ".result.json",
                                       ".reservation.json", ".tariff.json", ".receipt.json"))),
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    send = commands.add_parser("run")
    send.add_argument("model", choices=(*LOCAL, *REMOTE))
    send.add_argument("--port", type=int, default=11435)
    commands.add_parser("report")
    commands.add_parser("evaluate")
    args = parser.parse_args()
    if args.command == "run":
        print(json.dumps(run(args.model, args.port), ensure_ascii=False))
    elif args.command == "report":
        print(report())
    else:
        evaluate()


if __name__ == "__main__":
    main()
