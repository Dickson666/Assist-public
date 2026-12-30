"""Print the exact Aliyun mirror URLs for a given torch/torchaudio cu126 build."""
from __future__ import annotations

import re
import socket
import sys
import urllib.request

socket.setdefaulttimeout(60)
UA = {"User-Agent": "probe"}
WANT_VERSIONS = sys.argv[1:] or ["2.9.1"]

for pkg in ("torch", "torchaudio"):
    url = f"https://mirrors.aliyun.com/pytorch-wheels/cu126/{pkg}/"
    try:
        html = urllib.request.urlopen(urllib.request.Request(url, headers=UA)).read().decode(
            "utf-8", "replace"
        )
    except Exception as exc:  # noqa: BLE001
        print(f"{pkg}: index FAIL {type(exc).__name__}: {exc}")
        continue
    links = [l.replace("&#43;", "+") for l in re.findall(r'href="([^"]+)"', html)]
    for ver in WANT_VERSIONS:
        hits = [
            l
            for l in links
            if l.endswith(".whl")
            and f"{pkg}-{ver}+" in l
            and "cp312" in l
            and "win_amd64" in l
        ]
        print(f"{pkg} {ver}: {hits[:3] if hits else 'NOT FOUND'}")
