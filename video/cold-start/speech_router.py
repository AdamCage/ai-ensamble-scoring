"""Route approved editorial speech and timestamps through RouterAI."""
import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
from threading import Lock
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen


ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[1]
PRIOR_PROJECT = Path("C:/projects/gravitational-decision-maps")
RECORD = ROOT / "record" / "speech"
API = "https://routerai.ru/api/v1"
TTS = "elevenlabs/eleven-v4"
VOICE = "daniel"
ASR = "assemblyai/universal-3-6-pro"
LIMITS = {"tts": Decimal("0.009"), "asr": Decimal("0.010")}
SAMPLE = (
    "Сможет ли модель оценить кредитный риск без истории на новом рынке? "
    "На Тайване мы сравнили ранжирование, калибровку и эффект локальных меток."
)
LEDGER_LOCK = Lock()


def sha(data):
    return hashlib.sha256(data).hexdigest()


def clean_json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    scratch = path.with_name(path.name + ".tmp")
    scratch.write_bytes(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True).encode() + b"\n")
    scratch.replace(path)


def secret():
    name = "ROUTERAI_API_KEY"
    if os.environ.get(name):
        return os.environ[name]
    for path in (PRIOR_PROJECT / ".env", REPO / ".env"):
        if path.is_file():
            for line in path.read_text(encoding="utf-8-sig").splitlines():
                tag, sep, value = line.partition("=")
                if sep and tag.strip().removeprefix("export ").strip() == name:
                    value = value.strip().strip("\"'")
                    if value:
                        return value
    raise RuntimeError("No authorised RouterAI key was found")


def cap():
    previous = read(REPO / "public/decision-atlas/study/evidence.json")
    upper = Decimal(str(previous["project_upper_including_reserves_rub"]))
    return min(Decimal(300), Decimal(1500) - upper)


def get_catalog(stage):
    model = TTS if stage == "tts" else ASR
    now = time.time()
    with urlopen(f"{API}/models/{model}/endpoints", timeout=20) as response:
        endpoints = json.load(response)["data"]["endpoints"]
    rates = []
    field = "prompt" if stage == "tts" else "seconds"
    for endpoint in endpoints:
        prices = {name: Decimal(str(value)) for name, value in endpoint["pricing"].items() if value is not None}
        rate = prices.pop(field)
        if stage == "asr" and prices.get("prompt") == rate:
            prices.pop("prompt")
        if any(prices.values()) or rate <= 0:
            raise ValueError("unexpected additional billable fields")
        rates.append(rate)
    rate = max(rates)
    if rate > LIMITS[stage]:
        raise ValueError(f"{stage} price exceeds authorised ceiling")
    return rate, {"reviewed_epoch": now, "model": model, "max_rub_per_unit": str(rate),
                  "unit": "character" if stage == "tts" else "second",
                  "endpoints": endpoints, "official_card": f"https://routerai.ru/models/{model}"}


def duration(path):
    cmd = ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)]
    seconds = float(subprocess.check_output(cmd))
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError(f"Invalid duration for {path.name}")
    return seconds


def reservation(stage, ident, safe, out, rate, units):
    req_sha = sha(clean_json(safe))
    booking = RECORD / stage / f"{ident}.json"
    with LEDGER_LOCK:
        if booking.exists():
            previous = read(booking)
            if (previous["state"] == "saved" and previous["request_sha256"] == req_sha and out.is_file()
                    and previous["response_sha256"] == sha(out.read_bytes())):
                return None, booking
            raise RuntimeError(f"Unresolved or stale attempt for {stage}/{ident}; do not retry automatically")
        ledger = RECORD / "ledger.jsonl"
        ledger.parent.mkdir(parents=True, exist_ok=True)
        already = sum((Decimal(json.loads(line)["booked_upper_rub"])
                       for line in ledger.read_text(encoding="utf-8").splitlines()), Decimal(0)) if ledger.exists() else Decimal(0)
        upper = LIMITS[stage] * units
        if already + upper > cap():
            raise RuntimeError("speech budget would be exceeded")
        record = {"state": "booked", "stage": stage, "id": ident, "epoch": time.time(),
                  "request": safe, "request_sha256": req_sha, "units": units,
                  "catalog_estimate_rub": str(rate * units), "booked_upper_rub": str(upper)}
        write(booking, record)
        with ledger.open("ab") as file:
            file.write(clean_json(record) + b"\n")
            file.flush()
            os.fsync(file.fileno())
        return record, booking


def send(stage, ident, safe, payload, out, key, rate, units):
    out.parent.mkdir(parents=True, exist_ok=True)
    record, booking = reservation(stage, ident, safe, out, rate, units)
    if record is None:
        return out
    route = "speech" if stage == "tts" else "transcriptions"
    request = Request(f"{API}/audio/{route}", data=clean_json(payload), method="POST",
                      headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
    try:
        with urlopen(request, timeout=160) as response:
            data = response.read()
            record.update({"status": response.status, "generation_id": response.headers.get("X-Generation-Id"),
                           "request_id": response.headers.get("X-Request-Id"),
                           "media_type": response.headers.get("Content-Type")})
    except HTTPError as error:
        write(booking, {**record, "state": "http_error", "status": error.code,
                        "generation_id": error.headers.get("X-Generation-Id")})
        raise RuntimeError(f"RouterAI {stage}/{ident} returned HTTP {error.code}") from None
    pending = out.with_name(out.stem + ".unvalidated" + out.suffix)
    pending.write_bytes(data)
    write(booking, record)
    if stage == "tts":
        record["provider_duration_sec"] = duration(pending)
    else:
        parsed = read(pending)
        if not parsed.get("words"):
            raise ValueError(f"no word timestamps in RouterAI {ident} response")
        record["provider_usage"] = parsed.get("usage")
    pending.replace(out)
    write(booking, {**record, "state": "saved", "response_sha256": sha(data)})
    print(f"{stage} {ident} estimate={record['catalog_estimate_rub']} RUB", flush=True)
    return out


def speak(ident, narration, key, rate):
    payload = {"model": TTS, "voice": VOICE, "input": narration, "response_format": "mp3"}
    if len(narration) > 10000:
        raise ValueError(f"chapter {ident} exceeds model limit")
    return send("tts", ident, payload, payload, ROOT / "audio" / "raw" / f"{ident}.mp3",
                key, rate, len(narration))


def recognise(ident, audio, key, rate):
    seconds = duration(audio)
    if seconds > 120:
        raise ValueError(f"{ident} exceeds the 120-second route limit; split only ASR input")
    binary = audio.read_bytes()
    safe = {"model": ASR, "language": "ru", "response_format": "verbose_json",
            "timestamp_granularities": ["word"], "input_audio": {"format": "mp3", "sha256": sha(binary)}}
    payload = {**safe, "input_audio": {"format": "mp3", "data": base64.b64encode(binary).decode("ascii")}}
    return send("asr", ident, safe, payload, RECORD / "transcripts" / f"{ident}.json",
                key, rate, math.ceil(seconds))


def chapters():
    script = read(ROOT / "script.json")
    rows = script["chapters"] if isinstance(script, dict) else script
    ids = [row["id"] for row in rows]
    if len(ids) != 8 or len(set(ids)) != 8 or any(not re.fullmatch(r"[A-Za-z0-9_-]+", key) for key in ids):
        raise ValueError("expected eight distinct chapter IDs")
    if any(not isinstance(row["lines"], list) or not row["lines"]
           or any(not isinstance(line, str) or not line.strip() for line in row["lines"]) for row in rows):
        raise ValueError("expected authored chapter lines")
    return rows


def spoken_lines(row):
    lines = list(row.get("speech_lines", row["lines"]))
    if row["id"] == "03_calibration":
        lines = [line.replace("семисот восьмидесяти четырёх тысячных до",
                              "семисот восьмидесяти четырёх тысячных, до") for line in lines]
    return lines


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", choices=("sample", "full"))
    args = parser.parse_args()
    tts_rate, tts_catalog = get_catalog("tts")
    asr_rate, asr_catalog = get_catalog("asr")
    write(RECORD / "catalog.json", {"tts": tts_catalog, "asr": asr_catalog, "authorised_cap_rub": str(cap())})
    key = secret()
    if args.target == "sample":
        audio = speak("sample", SAMPLE, key, tts_rate)
        transcript = recognise("sample", audio, key, asr_rate)
        print(read(transcript).get("text"), flush=True)
        return
    rows = chapters()
    projected = sum((Decimal(len("\n\n".join(spoken_lines(row)))) * LIMITS["tts"] +
                     120 * LIMITS["asr"] for row in rows), Decimal(0))
    write(RECORD / "production_estimate.json",
          {"script_sha256": sha((ROOT / "script.json").read_bytes()),
           "projected_upper_rub_before_sample": str(projected),
           "rounding": "reserve each TTS character and up to 120 seconds per ASR chapter"})
    def chapter(row):
        ident = row["id"]
        text = "\n\n".join(spoken_lines(row))
        return recognise(ident, speak(ident, text, key, tts_rate), key, asr_rate)
    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(chapter, rows))


if __name__ == "__main__":
    main()
