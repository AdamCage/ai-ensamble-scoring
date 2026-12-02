"""Launch and measure the pinned local T-Decision backend."""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request


OUT = Path("results/taiwan/decision")
MODEL_SHA256 = "ed5ec9400a2f3f1a9e67d9e9a24b775a3ced154523509cc7c700ec9ce7354129"
MODEL_REVISION = "f346b4fbeaa3ab73e7e0a25bdb15e0c79acceb4a"
LLAMA_SOURCE = "4c92c5bfb7cab395af9fc0fe0939e34ae5083345"


def measure(stop):
    with (OUT / "local_vram.csv").open("a", encoding="utf-8") as file:
        if file.tell() == 0:
            file.write("unix_s,device_index,used_mib,total_mib\n")
        while not stop.is_set():
            result = subprocess.run(
                ["nvidia-smi", "--query-gpu=index,memory.used,memory.total", "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=10, creationflags=subprocess.CREATE_NO_WINDOW,
            )
            if result.returncode == 0:
                timestamp = f"{time.time():.3f}"
                file.writelines(timestamp + "," + line.replace(" ", "") + "\n"
                                for line in result.stdout.splitlines())
                file.flush()
            stop.wait(2)


def wait_ready(process, port):
    for _ in range(240):
        if process.poll() is not None:
            raise RuntimeError(f"llama-server exited with code {process.returncode}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=1) as response:
                if json.load(response)["status"] == "ok":
                    return
        except (urllib.error.URLError, TimeoutError):
            time.sleep(1)
    raise TimeoutError("llama-server did not become ready")


def sha256(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def summarize(runtime, started, launched, healthy, status):
    gpu = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, timeout=10,
    )
    with (OUT / "local_vram.csv").open(encoding="utf-8", newline="") as file:
        samples = [row for row in csv.DictReader(file) if float(row["unix_s"]) >= started]
    baseline = [int(row["used_mib"]) for row in samples if float(row["unix_s"]) < launched]
    ready = [int(row["used_mib"]) for row in samples if healthy and float(row["unix_s"]) >= healthy]
    journal = OUT / "local_responses.jsonl"
    rows = [json.loads(line) for line in journal.read_text(encoding="utf-8").splitlines()] if journal.exists() else []
    valid = [row for row in rows if row["status"] == "ok"]
    longest = max(valid, key=lambda row: row["response"]["usage"]["input_tokens"], default=None)
    summary = {
        **runtime,
        "status": status,
        "gpu_driver": gpu.stdout.strip(),
        "device_vram_mib": max((int(row["total_mib"]) for row in samples), default=None),
        "baseline_device_used_mib_median": statistics.median(baseline) if baseline else None,
        "peak_device_used_mib_while_healthy": max(ready, default=None),
        "vram_samples": len(samples),
        "scored_rows": len(rows),
        "valid_rows": len(valid),
        "median_latency_ms": statistics.median(row["latency_ms"] for row in valid) if valid else None,
        "longest_valid_request": (
            {"id": longest["id"], "input_tokens": longest["response"]["usage"]["input_tokens"],
             "latency_ms": longest["latency_ms"]} if longest else None
        ),
        "external_cost_rub": 0,
    }
    (OUT / "local_runtime.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--server", type=Path, required=True)
    parser.add_argument("--port", type=int, default=30000)
    parser.add_argument("--gpu-layers", type=int, default=999)
    parser.add_argument("--smoke-only", action="store_true")
    args = parser.parse_args()
    cache = args.cache.resolve()
    model = cache / "T-Decision-1-9B-Q8_0.gguf"
    if sha256(model) != MODEL_SHA256:
        raise ValueError("GGUF checksum differs from the publisher's checksum")
    server = args.server.resolve()
    cli = [
        "--alias", "T-Decision-1-9B-Q8_0", "--host", "127.0.0.1", "--port", str(args.port),
        "--ctx-size", "4096", "--batch-size", "4096", "--ubatch-size", "4096", "--parallel", "1",
        "--no-cache-prompt", "--no-context-shift", "--n-gpu-layers", str(args.gpu_layers),
        "--flash-attn", "on",
    ]
    env = {
        **os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
        "NO_PROXY": "127.0.0.1,localhost",
    }
    build = subprocess.run([str(server), "--version"], env=env, check=True,
                           capture_output=True, text=True, timeout=30)
    runtime = {
        "executable_sha256": sha256(server), "model_sha256": MODEL_SHA256,
        "backend_dll_sha256": {path.name: sha256(path) for path in sorted(server.parent.glob("*.dll"))},
        "tokenizer_sha256": {path.name: sha256(path) for path in sorted((cache / "tokenizer").iterdir()) if path.is_file()},
        "model_revision": MODEL_REVISION, "args": cli,
        "llama_source_commit": LLAMA_SOURCE, "build_version": (build.stdout + build.stderr).strip(),
    }
    runtime_blob = json.dumps(runtime, sort_keys=True)
    stop = threading.Event()
    monitor = threading.Thread(target=measure, args=(stop,), daemon=True)
    started = time.time()
    monitor.start()
    time.sleep(3)
    launched = time.time()
    healthy = None
    status = "failed"
    try:
        with (OUT / "local_server.log").open("ab") as log:
            log.write(("\n" + runtime_blob + "\n").encode("utf-8"))
            log.flush()
            process = subprocess.Popen([str(server), "--model", str(model), *cli],
                                       stdout=log, stderr=log, env=env)
            try:
                wait_ready(process, args.port)
                healthy = time.time()
                cmd = [sys.executable, "-m", "research.taiwan_decision.local",
                       "--cache", str(cache), "--runtime", runtime_blob, "--port", str(args.port)]
                subprocess.run([*cmd, "--smoke"], env=env, check=True)
                if not args.smoke_only:
                    subprocess.run(cmd, env=env, check=True)
                status = "smoke_only" if args.smoke_only else "complete"
            finally:
                process.terminate()
                process.wait(timeout=30)
    finally:
        stop.set()
        monitor.join(timeout=12)
        summarize(runtime, started, launched, healthy, status)


if __name__ == "__main__":
    main()
