"""Score the frozen Taiwan models through loopback Ollama and a durable ledger."""

import argparse
import json
import sqlite3
import time
import urllib.error
import urllib.request
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

from research.llm import MODELS, canonical, read_events

from .llm import OPTIONS, VERSION, has_minimum_evidence, loads, observations, render, validate

LEDGER = Path(__file__).resolve().parents[2] / "results" / "taiwan" / "llm" / "attempts.sqlite3"
PORT = 11434


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())


def request(path, timeout, payload=None):
    data = canonical(payload).encode() if payload is not None else None
    outgoing = urllib.request.Request(
        f"http://127.0.0.1:{PORT}" + path, data=data,
        headers={"Content-Type": "application/json"},
    )
    with OPENER.open(outgoing, timeout=timeout) as response:
        return json.load(response)


def collect(payload, fields, timeout):
    start = time.monotonic()
    result = {
        "status": "invalid_response", "http_status": None, "response": None,
        "prompt_tokens": None, "output_tokens": None, "cost_rub": 0,
    }
    try:
        returned = request("/api/chat", timeout, payload)
        result.update(
            http_status=200, prompt_tokens=returned.get("prompt_eval_count"),
            output_tokens=returned.get("eval_count"), returned_model=returned.get("model"),
            done_reason=returned.get("done_reason"),
            prompt_ns=returned.get("prompt_eval_duration"), output_ns=returned.get("eval_duration"),
            load_ns=returned.get("load_duration"),
        )
        if returned.get("done") is True and returned.get("done_reason") == "stop" and returned.get("model") == payload["model"]:
            value = validate(loads(returned["message"]["content"]), fields)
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


def append(connection, event):
    payload = canonical(event)
    for delay in (0, 0.1, 0.25, 0.5):
        if delay:
            time.sleep(delay)
        try:
            with connection:
                connection.execute("INSERT INTO events(payload) VALUES (?)", (payload,))
            return
        except sqlite3.OperationalError as error:
            if "locked" not in str(error).lower() or delay == 0.5:
                raise


def run(records, ledger, workers, timeout):
    runtime = request("/api/version", 10)["version"]
    installed = {row["name"]: row["digest"] for row in request("/api/tags", 10)["models"]}
    if any(installed.get(name) != digest for name, digest in MODELS.items()):
        raise ValueError("Installed model digests differ from frozen catalog")
    connection = sqlite3.connect(ledger, timeout=60)
    with closing(connection):
        connection.execute("PRAGMA journal_mode=WAL")
        connection.execute("CREATE TABLE IF NOT EXISTS events(seq INTEGER PRIMARY KEY, payload TEXT NOT NULL)")
        prior = list(read_events(ledger))
        current_ids = {record["id"] for record in records}
        existing, counts, unresolved = {}, {}, {}
        for event in prior:
            identifier, variant = event["observation_id"], event["variant"]
            if identifier in current_ids and event["external"]:
                raise ValueError("Observation already belongs to an external-scoring cohort")
            existing[(identifier, variant)] = event["input_hash"]
            counts[identifier] = counts.get(identifier, 0) + int(event["counted"])
            if identifier in current_ids:
                if event["counted"]:
                    unresolved[(identifier, event["attempt_number"])] = event
                elif "attempt_number" in event:
                    unresolved.pop((identifier, event["attempt_number"]), None)
        if any(used > 5 for used in counts.values()):
            raise ValueError("Existing ledger exceeds five attempts for an observation")
        for event in unresolved.values():
            append(connection, dict(event, counted=False, status="unavailable_after_interruption", response=None, cost_rub=0,
                                    reason="terminal_result_unavailable_after_restart"))

        with ThreadPoolExecutor(max_workers=workers) as executor:
            for model in MODELS:
                pending = {}
                completed = 0

                def flush(done):
                    nonlocal completed
                    for future in done:
                        metadata = pending[future]
                        append(connection, dict(metadata, counted=False, **future.result()))
                        del pending[future]
                        completed += 1
                        if completed % 100 == 0:
                            print(f"{model}: {completed} completed", flush=True)

                try:
                    for record in records:
                        for form in ("json", "text"):
                            identifier = record["id"]
                            variant = f"{model}/{form}"
                            payload, digest = render(record, variant)
                            key = (identifier, variant)
                            if key in existing:
                                if existing[key] != digest:
                                    raise ValueError("Existing attempt belongs to a different frozen input")
                                continue
                            metadata = {
                                "observation_id": identifier, "variant": variant, "external": False,
                                "input_hash": digest, "model": model, "model_digest": MODELS[model],
                                "runtime": runtime, "template_version": VERSION, "options": OPTIONS,
                                "utc": datetime.now(timezone.utc).isoformat(),
                            }
                            used = counts.get(identifier, 0)
                            if not has_minimum_evidence(record["fields"]) or used >= 5:
                                status = "budget_exhausted" if used >= 5 else "input_missing"
                                reason = "five_attempt_cap" if used >= 5 else "insufficient_feature_blocks"
                                append(connection, dict(metadata, status=status, reason=reason, counted=False))
                                continue
                            if len(pending) >= workers:
                                done, _ = wait(pending, return_when=FIRST_COMPLETED)
                                flush(done)
                            metadata["attempt_number"] = used + 1
                            append(connection, dict(metadata, status="reserved", counted=True))
                            counts[identifier] = used + 1
                            pending[executor.submit(collect, payload, record["fields"], timeout)] = metadata
                finally:
                    flush(wait(pending).done)
                print(f"{model}: {completed} completed for this invocation", flush=True)


def main():
    global PORT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("observations", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--timeout", type=float, default=120)
    parser.add_argument("--port", type=int, choices=(11434, 11435), default=11434)
    args = parser.parse_args()
    if not 1 <= args.workers <= 8 or not 1 <= args.timeout <= 600:
        parser.error("Expected 1–8 workers and 1–600 seconds timeout")
    PORT = args.port
    rows = list(observations(args.observations))
    LEDGER.parent.mkdir(parents=True, exist_ok=True)
    lock = LEDGER.with_suffix(".lock")
    lock.touch(exist_ok=False)
    try:
        run(rows, LEDGER, args.workers, args.timeout)
    finally:
        lock.unlink()


if __name__ == "__main__":
    main()
