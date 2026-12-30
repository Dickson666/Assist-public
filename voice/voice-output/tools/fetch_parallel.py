"""Parallel chunked downloader for large wheels.

Downloads one URL with N concurrent HTTP Range requests, resumes across runs,
and verifies the final size. Written because the PyTorch CDN single-connection
throughput here is ~0.1 MB/s.

Usage:
    python fetch_parallel.py <url> <dest> [workers]
"""
from __future__ import annotations

import os
import socket
import sys
import threading
import time
import urllib.request
from urllib.error import HTTPError

socket.setdefaulttimeout(90)
CHUNK = 8 * 1024 * 1024
UA = {"User-Agent": "Mozilla/5.0 (download-helper)"}


def head_size(url: str) -> tuple[int, bool]:
    req = urllib.request.Request(url, headers=UA, method="HEAD")
    with urllib.request.urlopen(req) as r:
        length = int(r.headers.get("Content-Length") or 0)
        ranges = (r.headers.get("Accept-Ranges") or "").lower() == "bytes"
    return length, ranges


def fetch_range(url: str, start: int, end: int, path: str, counter: dict, lock: threading.Lock):
    """Download [start, end] into path at the right offset."""
    req = urllib.request.Request(url, headers={**UA, "Range": f"bytes={start}-{end}"})
    for attempt in range(5):
        try:
            with urllib.request.urlopen(req) as r, open(path, "r+b") as f:
                f.seek(start)
                while True:
                    buf = r.read(512 * 1024)
                    if not buf:
                        break
                    f.write(buf)
                    with lock:
                        counter["bytes"] += len(buf)
            return
        except Exception as exc:  # noqa: BLE001
            with lock:
                counter.setdefault("retries", 0)
                counter["retries"] += 1
            print(f"    retry {attempt + 1} on {start}-{end}: {type(exc).__name__}", flush=True)
            time.sleep(2 + attempt * 3)
    raise RuntimeError(f"giving up on range {start}-{end}")


def main() -> int:
    url = sys.argv[1]
    dest = sys.argv[2]
    workers = int(sys.argv[3]) if len(sys.argv) > 3 else 8

    total, ranges_ok = head_size(url)
    print(f"url     : {url}")
    print(f"dest    : {dest}")
    print(f"size    : {total / 1e6:.1f} MB   accept-ranges={ranges_ok}")
    if total == 0:
        return 2

    tmp = dest + ".part"
    if not os.path.exists(tmp):
        with open(tmp, "wb") as f:
            f.truncate(total)
    else:
        print("resuming existing .part file")

    jobs = [(s, min(s + CHUNK - 1, total - 1)) for s in range(0, total, CHUNK)]

    counter = {"bytes": 0}
    lock = threading.Lock()
    idx = {"i": 0}
    done = {"n": 0}

    def worker():
        while True:
            with lock:
                if idx["i"] >= len(jobs):
                    return
                s, e = jobs[idx["i"]]
                idx["i"] += 1
            fetch_range(url, s, e, tmp, counter, lock)
            with lock:
                done["n"] += 1

    t0 = time.time()
    threads = [threading.Thread(target=worker, daemon=True) for _ in range(workers)]
    for t in threads:
        t.start()

    while any(t.is_alive() for t in threads):
        time.sleep(10)
        el = time.time() - t0
        print(
            f"  {counter['bytes'] / 1e6:8.1f} MB  {el:6.0f}s  "
            f"{counter['bytes'] / 1e6 / el:5.2f} MB/s  chunks {done['n']}/{len(jobs)}",
            flush=True,
        )

    for t in threads:
        t.join()

    final = os.path.getsize(tmp)
    el = time.time() - t0
    print(f"downloaded {final / 1e6:.1f} MB in {el:.0f}s ({final / 1e6 / el:.2f} MB/s)")
    if final != total:
        print(f"SIZE MISMATCH: got {final}, expected {total}")
        return 3
    os.replace(tmp, dest)
    print(f"OK -> {dest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
