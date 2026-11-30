"""Score the frozen Home Credit variants through a local Ollama daemon only."""

import argparse
import json
import sqlite3
import time
import urllib.error
import urllib.request
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

if __package__:
    from .llm import MODELS, OPTIONS, VARIANTS, VERSION, canonical, read_events, read_jsonl, render, validate
else:
    from llm import MODELS, OPTIONS, VARIANTS, VERSION, canonical, read_events, read_jsonl, render, validate

BASE = "http://127.0.0.1:11434"
JOURNAL = Path(__file__).resolve().parents[1] / "results" / "llm" / "attempts.sqlite3"


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())


def request(path, timeout, payload=None):
    data = canonical(payload).encode() if payload is not None else None
    outgoing = urllib.request.Request(BASE + path, data=data, headers={"Content-Type": "application/json"})
    with OPENER.open(outgoing, timeout=timeout) as response:
        return json.load(response)


def append(journal, event):
    with closing(sqlite3.connect(journal)) as connection, connection:
        connection.execute("INSERT INTO events(payload) VALUES (?)", (canonical(event),))


def collect(payload, features, timeout):
    start = time.monotonic()
    result = {
        "status": "invalid_response", "response": None, "http_status": None,
        "prompt_tokens": None, "output_tokens": None, "cost_rub": 0,
    }
    try:
        returned = request("/api/chat", timeout, payload)
        result.update(
            http_status=200, prompt_tokens=returned.get("prompt_eval_count"),
            output_tokens=returned.get("eval_count"), returned_model=returned.get("model"),
            done_reason=returned.get("done_reason"),
        )
        if returned.get("done") is True and returned.get("done_reason") == "stop" and returned.get("model") == payload["model"]:
            value = validate(json.loads(returned["message"]["content"]), features)
            result.update(status=value["status"], response=value)
    except urllib.error.HTTPError as error:
        result.update(status="transport_error", http_status=error.code)
    except TimeoutError:
        result["status"] = "timeout"
    except urllib.error.URLError as error:
        result["status"] = "timeout" if isinstance(error.reason, TimeoutError) else "transport_error"
    except OSError:
        result["status"] = "transport_error"
    except (ValueError, KeyError, TypeError, AttributeError):
        pass
    result["latency_ms"] = round((time.monotonic() - start) * 1000)
    return result


def run(records, journal, timeout, retry):
    runtime = request("/api/version", 10)["version"]
    installed = {entry["name"]: entry["digest"] for entry in request("/api/tags", 10)["models"]}
    if any(installed.get(name) != digest for name, digest in MODELS.items()):
        raise ValueError("Installed model digests differ from the frozen catalog")
    prior = list(read_events(journal))
    input_ids = {record["observation_id"] for record in records}
    expected = {
        (record["observation_id"], variant): render(record, variant)[1]
        for record in records for variant in VARIANTS
    }
    counts, existing, completed = {}, set(), {}
    for event in prior:
        identifier = event["observation_id"]
        key = (identifier, event["variant"])
        if identifier in input_ids and event["external"]:
            raise ValueError("An observation already belongs to the RouterAI cohort")
        if key in expected and event["input_hash"] != expected[key]:
            raise ValueError("A journaled variant has a different frozen input")
        counts[identifier] = counts.get(identifier, 0) + int(event.get("counted", True))
        existing.add(key)
        if event["status"] != "reserved":
            completed[key] = event["status"]

    def send(record, variant):
        payload, digest = render(record, variant)
        identifier = record["observation_id"]
        model = payload["model"]
        metadata = {
            "observation_id": identifier, "variant": variant, "external": False,
            "input_hash": digest, "template_version": VERSION, "model": model,
            "model_digest": MODELS[model], "options": OPTIONS, "runtime": runtime,
            "utc": datetime.now(timezone.utc).isoformat(),
        }
        if all(value is None for value in record["features"].values()):
            append(journal, dict(metadata, status="input_missing", counted=False))
            return
        used = counts.get(identifier, 0)
        if used >= 5:
            append(journal, dict(metadata, status="budget_exhausted", counted=False))
            return
        metadata["attempt_number"] = used + 1
        append(journal, dict(metadata, status="reserved", counted=True))
        counts[identifier] = used + 1
        result = collect(payload, record["features"], timeout)
        append(journal, dict(metadata, counted=False, **result))
        completed[(identifier, variant)] = result["status"]

    for model in MODELS:
        for record in records:
            for form in ("json", "text"):
                variant = f"{model}/{form}"
                if (record["observation_id"], variant) not in existing:
                    send(record, variant)
    if retry:
        for record in records:
            identifier = record["observation_id"]
            if counts.get(identifier, 0) >= 5:
                continue
            for variant in VARIANTS:
                if completed.get((identifier, variant)) in {"timeout", "transport_error"}:
                    send(record, variant)
                    break


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("observations", type=Path)
    parser.add_argument("--timeout", type=float, default=120)
    parser.add_argument("--retry-transient", action="store_true")
    args = parser.parse_args()
    if args.timeout <= 0:
        parser.error("--timeout must be positive")
    rows = list(read_jsonl(args.observations))
    ids = {row["observation_id"] for row in rows}
    if len(ids) != len(rows):
        parser.error("Observation IDs must be unique")
    for row in rows:
        render(row, next(iter(VARIANTS)))
    with closing(sqlite3.connect(JOURNAL)) as connection, connection:
        connection.execute("CREATE TABLE IF NOT EXISTS events(seq INTEGER PRIMARY KEY, payload TEXT NOT NULL)")
    lock = JOURNAL.with_suffix(".lock")
    lock.touch(exist_ok=False)
    try:
        run(rows, JOURNAL, args.timeout, args.retry_transient)
    finally:
        lock.unlink()


if __name__ == "__main__":
    main()
