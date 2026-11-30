"""Resume unused slots after gateway rate limiting. Bodies, seeds and aggregation stay registered."""
import json
import sqlite3
import threading
import time
import urllib.error
from contextlib import closing
from unittest.mock import patch

from . import runner
from research.taiwan.prepare import digest


class Gate:
    def __init__(self):
        self.lock = threading.Lock()
        self.next = 0.
        self.rate = 11.
        self.last_change = time.monotonic()
        self.last_limit = -100.

    def admit(self):
        while True:
            with self.lock:
                now = time.monotonic()
                if now >= self.next:
                    if now-self.last_change > 120:
                        self.rate = min(12.,self.rate+.5)
                        self.last_change = now
                    self.next = now+1/self.rate
                    return
                delay = self.next-now
            time.sleep(min(delay,1.))

    def observe(self, response):
        if response.status_code != 429:
            return
        raw = response.headers.get("Retry-After")
        try:
            delay = max(3.,float(raw)) if raw else 5.
        except ValueError:
            from email.utils import parsedate_to_datetime
            try:
                delay = max(3.,parsedate_to_datetime(raw).timestamp()-time.time())
            except (TypeError, ValueError):
                delay = 5.
        with self.lock:
            now = time.monotonic()
            self.next = max(self.next,now+delay)
            if now-self.last_limit > 10:
                self.rate = max(3.,self.rate*.8)
                self.last_change = now
            self.last_limit = now


def main():
    gate = Gate()
    original_post = runner.Transport.post
    def paced(transport,payload,token,timeout):
        gate.admit()
        return original_post(transport,payload,token,timeout)

    client = runner.httpx.Client
    def observed_client(*args, **kwargs):
        kwargs["event_hooks"] = {"response":[gate.observe]}
        return client(*args,**kwargs)

    review=json.loads((runner.STORE/"pacing_review.json").read_bytes())
    if not review.get("dispatch_allowed") or review["adapter_sha256"]!=digest(runner.ROOT/"research/taiwan_multi/paced.py"):
        raise ValueError("Missing review of the rate-limiting adapter")
    with closing(sqlite3.connect(runner.DB.as_uri()+"?mode=ro",uri=True)) as db:
        if db.execute("SELECT COUNT(*) FROM attempts WHERE result IS NULL").fetchone()[0]:
            raise ValueError("Open reservations at restart")
    lock=runner.STORE/"run.lock"
    lock.touch(exist_ok=False)
    try:
        with patch.object(runner.Transport,"post",paced), patch.object(runner.httpx,"Client",observed_client):
            runner.run(256)
    finally:
        lock.unlink()


if __name__=="__main__":
    main()
