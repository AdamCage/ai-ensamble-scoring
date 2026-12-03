"""Reconcile only this film's RouterAI generation IDs with provider charges."""
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
import json
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from speech_router import API, RECORD, read, secret, write


def reconcile(record, key):
    result = {field: record[field] for field in ("id", "stage", "generation_id", "catalog_estimate_rub")}
    if not record["generation_id"]:
        return {**result, "status": "generation_id_absent"}
    url = API + "/generation?" + urlencode({"id": record["generation_id"]})
    try:
        with urlopen(Request(url, headers={"Authorization": f"Bearer {key}"}), timeout=25) as response:
            document = json.load(response, parse_float=Decimal)
    except (HTTPError, URLError, TimeoutError) as exc:
        return {**result, "status": "unresolved", "http": getattr(exc, "code", None)}
    data = document.get("data", document)
    if data.get("id", record["generation_id"]) != record["generation_id"]:
        return {**result, "status": "generation_id_mismatch"}
    billed = data.get("total_cost")
    if billed is None:
        return {**result, "status": "generation_cost_absent"}
    return {**result, "status": "reconciled", "provider_total_cost_rub": str(billed)}


def main():
    key = secret()
    receipts = sorted(path for stage in ("tts", "asr") for path in (RECORD / stage).glob("*.json"))
    records = [read(path) for path in receipts]
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(lambda record: reconcile(record, key), records))
    actual = sum((Decimal(row["provider_total_cost_rub"]) for row in results if row["status"] == "reconciled"),
                 Decimal(0))
    write(RECORD / "billing_reconciliation.json", {
        "source": API + "/generation", "reconciled_count": sum(row["status"] == "reconciled" for row in results),
        "attempt_count": len(results), "reconciled_charge_rub": str(actual), "attempts": results,
    })
    print(f"Provider cost known for {sum(row['status'] == 'reconciled' for row in results)}/{len(results)} requests: {actual} RUB")


if __name__ == "__main__":
    main()
