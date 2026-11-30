"""Verify client and server HTTP concurrency using only loopback fixture traffic."""
import argparse
import json
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

OUT = Path(__file__).resolve().parents[2] / "results/taiwan/multi/loopback.json"


class Active:
    def __init__(self):
        self.lock = threading.Lock()
        self.current = self.peak = 0

    def enter(self):
        with self.lock:
            self.current += 1
            self.peak = max(self.current, self.peak)

    def leave(self):
        with self.lock:
            self.current -= 1


class Server(ThreadingHTTPServer):
    request_queue_size = 512
    daemon_threads = True


def loopback(workers):
    client, server_active, jobs = Active(), Active(), Active()
    arrived = threading.Barrier(workers, timeout=30)
    body = b'{"transport_fixture":true}'
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, _message, *args):
            pass

        def do_POST(self):
            received = self.rfile.read(int(self.headers["Content-Length"]))
            if self.path != "/concurrency" or received != body:
                self.send_error(400)
                return
            server_active.enter()
            try:
                arrived.wait()
                self.send_response(204)
                self.end_headers()
            except threading.BrokenBarrierError:
                self.send_error(504)
            finally:
                server_active.leave()

    start = time.perf_counter()
    with Server(("127.0.0.1", 0), Handler) as server:
        listener = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05})
        listener.start()
        address = f"http://127.0.0.1:{server.server_port}/concurrency"

        def send():
            request = urllib.request.Request(address, data=body, headers={"Content-Type": "application/json"})
            client.enter()
            try:
                with opener.open(request, timeout=40) as response:
                    return response.status
            finally:
                client.leave()
                jobs.leave()

        try:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                submitted = []
                for _ in range(workers):
                    jobs.enter()
                    submitted.append(pool.submit(send))
                outcomes = [future.result() for future in submitted]
        finally:
            server.shutdown()
            listener.join()
    if outcomes != [204] * workers or client.peak != workers or server_active.peak != workers:
        raise ValueError("The requested simultaneous HTTP rank did not complete")
    return {
        "endpoint": "loopback-only", "requested_workers": workers,
        "peak_client_active_http_posts": client.peak,
        "peak_server_active_http_post_handlers": server_active.peak,
        "peak_outstanding_jobs": jobs.peak, "completed_http_204": len(outcomes),
        "external_posts": 0, "customer_payloads": 0, "elapsed_seconds": time.perf_counter() - start,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["loopback"])
    parser.add_argument("--workers", type=int, default=256)
    args = parser.parse_args()
    if not 1 <= args.workers <= 256:
        parser.error("--workers must be between 1 and 256")
    result = loopback(args.workers)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
