"""Probe ModelScope repo file listings (size / LFS) for Qwen3-TTS models."""
import json
import socket
import sys
import urllib.request

socket.setdefaulttimeout(60)


def files(repo, root=""):
    url = (
        f"https://www.modelscope.cn/api/v1/models/{repo}/repo/files"
        f"?Revision=master&Root={root}"
    )
    data = json.load(urllib.request.urlopen(url))
    return data["Data"]["Files"]


def main():
    repos = sys.argv[1:] or ["Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice"]
    for repo in repos:
        print("=" * 70)
        print(repo)
        total = 0
        for root in ["", "speech_tokenizer"]:
            print(f"  -- root: {root!r}")
            try:
                entries = files(repo, root)
            except Exception as exc:  # noqa: BLE001
                print(f"     FAIL {type(exc).__name__}: {exc}")
                continue
            for f in entries or []:
                if f.get("Type") != "blob":
                    continue
                size = f.get("Size") or 0
                total += size
                print(
                    "     {:<58} {:>10.2f} MB  lfs={}".format(
                        f["Path"], size / 1e6, f.get("IsLFS")
                    )
                )
        print("  approx total: {:.2f} MB".format(total / 1e6))


if __name__ == "__main__":
    main()
