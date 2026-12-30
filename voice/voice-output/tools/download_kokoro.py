"""Download Kokoro-82M (hexgrad/Kokoro-82M, Apache 2.0) from ModelScope.

Why ModelScope: HF direct (huggingface.co) is refused on this box
(`WinError 10061`), and hf-mirror.com single-connection is 0.206 MB/s
(327 MB -> ~26 min). ModelScope mirrors the same repo completely
(master + voices/ tree) and measured 2.53 MB/s single-connection.

Everything lands under models/Kokoro-82M/ so inference needs no network.

    .venv\\Scripts\\python.exe tools\\download_kokoro.py [--only-configs]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DEST = os.path.join(ROOT, "models", "Kokoro-82M")
REPO = "hexgrad/Kokoro-82M"
API = f"https://www.modelscope.cn/api/v1/models/{REPO}/repo/files?Revision=master&Root={{root}}"


def file_url(path: str) -> str:
    return (
        f"https://www.modelscope.cn/api/v1/models/{REPO}/repo"
        f"?Revision=master&FilePath={urllib.parse.quote(path)}"
    )


def list_files(root: str = "") -> list[dict]:
    with urllib.request.urlopen(API.format(root=urllib.parse.quote(root)), timeout=30) as r:
        return json.load(r)["Data"]["Files"]


def want(root: str = "") -> list[tuple[str, int]]:
    """(path, size) for every blob we need under `root`."""
    out = []
    for f in list_files(root) or []:
        if f.get("Type") != "blob":
            continue
        out.append((f["Path"], int(f.get("Size") or 0)))
    return out


def download(path: str, size: int) -> tuple[str, str]:
    dst = os.path.join(DEST, path.replace("/", os.sep))
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if os.path.exists(dst) and os.path.getsize(dst) == size:
        return path, "cached"
    tmp = dst + ".part"
    req = urllib.request.Request(file_url(path), headers={"User-Agent": "kokoro-fetch/1.0"})
    for attempt in range(4):
        try:
            got = 0
            with urllib.request.urlopen(req, timeout=60) as r, open(tmp, "wb") as fh:
                while True:
                    buf = r.read(512 * 1024)
                    if not buf:
                        break
                    fh.write(buf)
                    got += len(buf)
            if got != size:
                raise RuntimeError(f"size mismatch {got} != {size}")
            os.replace(tmp, dst)
            return path, f"{got / 1e6:.2f} MB"
        except Exception as exc:  # noqa: BLE001
            if attempt == 3:
                return path, f"FAIL {type(exc).__name__}: {exc}"
            time.sleep(2 + attempt * 3)
    return path, "FAIL"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only-configs", action="store_true")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    os.makedirs(DEST, exist_ok=True)
    print(f"dest: {DEST}", flush=True)

    targets = want("") + want("voices")
    if args.only_configs:
        targets = [t for t in targets if not t[0].endswith(".pth")]
    total = sum(s for _, s in targets)
    print(f"{len(targets)} files, {total / 1e6:.1f} MB total", flush=True)

    t0 = time.time()
    lock = threading.Lock()
    done_bytes = {"n": 0}
    results: list[tuple[str, str]] = []

    def run(item: tuple[str, int]) -> None:
        res = download(*item)
        with lock:
            results.append(res)
            done_bytes["n"] += item[1]
            el = time.time() - t0
            print(
                f"  [{len(results):3d}/{len(targets)}] {res[0]:<34} {res[1]:<28} "
                f"{done_bytes['n'] / 1e6:7.1f} MB  {el:5.0f}s",
                flush=True,
            )

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(run, targets))

    bad = [r for r in results if r[1].startswith("FAIL")]
    el = time.time() - t0
    print(f"\ndone in {el:.0f}s ({total / 1e6 / max(el, 1e-6):.2f} MB/s)")
    if bad:
        print("FAILURES:")
        for p, m in bad:
            print(f"  {p}: {m}")
        return 1
    print("All Kokoro files downloaded.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
