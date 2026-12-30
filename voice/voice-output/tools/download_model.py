"""Download Qwen3-TTS 0.6B CustomVoice + Tokenizer-12Hz from ModelScope.

Usage:
  python download_model.py [--only-configs]

Files land in voice-output/models/<repo-name>/ so that qwen_tts can load them
from a local directory (no runtime network access needed).
"""
import argparse
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(os.path.dirname(HERE), "models")

REPOS = [
    "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice",
    "Qwen/Qwen3-TTS-Tokenizer-12Hz",
]

SMALL_GLOBS = [
    "*.json",
    "*.md",
    "*.txt",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--only-configs",
        action="store_true",
        help="fetch only small text/json metadata files (connectivity smoke test)",
    )
    args = ap.parse_args()

    # ModelScope defaults to ~/.modelscope which is outside the sandboxed
    # workspace; force every cache location inside voice-output.
    ms_home = os.path.join(MODELS_DIR, ".ms_home")
    os.environ["MODELSCOPE_HOME"] = ms_home
    os.environ["MODELSCOPE_CACHE"] = ms_home
    os.environ["MODELSCOPE_TEMP"] = os.path.join(ms_home, "temp")
    for var in ("MODELSCOPE_HOME", "MODELSCOPE_CACHE", "MODELSCOPE_TEMP"):
        os.makedirs(os.environ[var], exist_ok=True)
    from modelscope.hub.snapshot_download import snapshot_download

    failures = []
    for repo in REPOS:
        local_dir = os.path.join(MODELS_DIR, repo.split("/")[-1])
        print(f"\n==== {repo} -> {local_dir}", flush=True)
        kwargs = dict(repo_id=repo, local_dir=local_dir)
        if args.only_configs:
            kwargs["allow_patterns"] = SMALL_GLOBS
        t0 = time.time()
        try:
            path = snapshot_download(**kwargs)
            print(f"OK  {path}  ({time.time() - t0:.1f}s)", flush=True)
        except Exception as exc:  # noqa: BLE001
            print(f"FAIL {type(exc).__name__}: {exc}", flush=True)
            failures.append(repo)

    if failures:
        print("\nFAILED repos:", failures)
        return 1
    print("\nAll downloads complete.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
