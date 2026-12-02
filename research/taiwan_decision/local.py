"""Run the official T-Decision adapter against a loopback llama.cpp server."""

import argparse
import csv
import hashlib
from importlib.metadata import version
from importlib.util import module_from_spec, spec_from_file_location
import json
import math
import os
from pathlib import Path
from time import perf_counter

import httpx

from research.taiwan_decision.contract import INSTRUCTION, QUESTION


OUT = Path("results/taiwan/decision")
FIELDS = ("id", "model", "score", "status", "latency_ms", "external_cost_rub")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def request(state, instruction=INSTRUCTION, question=QUESTION):
    return {
        "state": instruction + "\n" + state,
        "questions": {"default_next_month": {"type": "noul", "instructions": question}},
    }


def score(client, payload):
    start = perf_counter()
    response = None
    score = None
    status = "ok"
    try:
        response = client.decide(payload)
        value = response["answers"]["default_next_month"]["noul"]
        if type(value) not in (float, int) or not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError("invalid probability")
        score = value
    except (KeyError, TypeError, ValueError):
        status = "invalid_response"
        response = None
    except httpx.TimeoutException:
        status = "timeout"
    except (httpx.HTTPError, RuntimeError) as error:
        status = "backend_error"
        response = {"error_type": type(error).__name__}
    return {"model": "tdecision", "score": score, "status": status,
            "latency_ms": round(1000 * (perf_counter() - start), 3),
            "external_cost_rub": 0, "response": response}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--port", type=int, default=30000)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--runtime", required=True, help="Verified llama.cpp build and settings identifier")
    args = parser.parse_args()
    spec = spec_from_file_location("tdecision_adapter", args.cache / "tdecision_adapter.py")
    adapter = module_from_spec(spec)
    spec.loader.exec_module(adapter)
    fingerprint = {
        "runtime": args.runtime,
        "adapter_sha256": digest(args.cache / "tdecision_adapter.py"),
        "prompt_sha256": hashlib.sha256((INSTRUCTION + "\n" + QUESTION).encode()).hexdigest(),
        "transformers": version("transformers"),
        "httpx": version("httpx"),
    }
    if args.smoke:
        polarity = {
            "instruction": "Answer using the statement below.",
            "question": "Is the light switched on?",
        }
        cards = [
            {"id": "synthetic-yes", "state": "The light is switched on.", **polarity},
            {"id": "synthetic-no", "state": "The light is switched off.", **polarity},
            {"id": "synthetic-current", "state": '{"LIMIT_BAL":100000,"BILL_AMT1":1000,"PAY_AMT1":1000,"PAY_0":-1}'},
            {"id": "synthetic-late", "state": '{"LIMIT_BAL":100000,"BILL_AMT1":99000,"PAY_AMT1":0,"PAY_0":5}'},
        ]
        fingerprint["synthetic_cases"] = cards
        journal = OUT / "local_smoke.jsonl"
    else:
        registration = json.loads((OUT / "registration.json").read_text(encoding="utf-8"))
        relative_path = OUT / "cards.jsonl"
        fingerprint["cards_sha256"] = digest(relative_path)
        if fingerprint["cards_sha256"] != registration["files"][relative_path.as_posix()]:
            raise ValueError("card file differs from the registered cohort")
        cards = [json.loads(line) for line in relative_path.read_text(encoding="utf-8").splitlines()]
        journal = OUT / "local_responses.jsonl"

    completed = {}
    card_ids = {card["id"] for card in cards}
    if len(card_ids) != len(cards):
        raise ValueError("duplicate card ID")
    if journal.exists():
        for line in journal.read_text(encoding="utf-8").splitlines():
            result = json.loads(line)
            if result.pop("run") != fingerprint:
                raise ValueError("journal belongs to a different run")
            row_id = result["id"]
            if row_id in completed or row_id not in card_ids:
                raise ValueError("journal contains a duplicate or unregistered card ID")
            completed[row_id] = result
    client = adapter.TDecisionClient(f"http://127.0.0.1:{args.port}", str(args.cache / "tokenizer"),
                                     backend="llama", concurrency=1, timeout=90)
    try:
        scoring_order = cards
        if not args.smoke:
            lengths = []
            for card in cards:
                payload, _ = client._plan(request(card["state"]))
                lengths.append(len(payload["input_ids"][0]))
            max_tokens = max(lengths)
            if max_tokens >= 4096:
                raise ValueError("a registered prompt exceeds the single-microbatch token limit")
            longest_index = lengths.index(max_tokens)
            longest = cards[longest_index]
            print("Longest registered prompt tokens:", max_tokens, flush=True)
            scoring_order = [longest, *cards[:longest_index], *cards[longest_index + 1:]]
        with journal.open("a", encoding="utf-8") as output:
            for card in scoring_order:
                row_id = card["id"]
                if row_id in completed:
                    continue
                payload = request(card["state"], card.get("instruction", INSTRUCTION), card.get("question", QUESTION))
                result = {"id": row_id, **score(client, payload)}
                output.write(json.dumps({**result, "run": fingerprint}, allow_nan=False) + "\n")
                output.flush()
                completed[row_id] = result
                if args.smoke or len(completed) == 1 or len(completed) % 100 == 0:
                    print(len(completed), result["status"], result["latency_ms"], flush=True)
                if result["status"] == "backend_error":
                    raise RuntimeError("local inference backend failed; inspect llama.cpp log")
    finally:
        client.close()
    if args.smoke:
        if any(result["status"] != "ok" for result in completed.values()):
            raise RuntimeError("synthetic validation failed")
        if not completed["synthetic-yes"]["score"] > 0.5 > completed["synthetic-no"]["score"]:
            raise RuntimeError("synthetic yes/no polarity failed")
        return
    temporary_path = OUT / "local.csv.tmp"
    with temporary_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(completed[card["id"]] for card in cards)
    os.replace(temporary_path, OUT / "local.csv")


if __name__ == "__main__":
    main()
