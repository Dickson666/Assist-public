"""Pre-flight check for the local Qwen3-TTS deployment.

Reports: GPU / free VRAM, torch CUDA status, installed package versions, and
whether the model directories are fully present. Exits non-zero if the
deployment is not ready to run.

Run:
    .venv\\Scripts\\python.exe tools\\check_env.py
"""
from __future__ import annotations

import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

EXPECTED = {
    # torch/torchaudio carry a local version tag (e.g. 2.9.1+cu126); match on base.
    "torch": "2.9.1",
    "torchaudio": "2.9.1",
    "transformers": "4.57.3",
    "qwen_tts": None,  # any version
}

MODEL_DIRS = {
    "model": os.path.join(ROOT, "models", "Qwen3-TTS-12Hz-0.6B-CustomVoice"),
    "speech tokenizer (bundled)": os.path.join(
        ROOT, "models", "Qwen3-TTS-12Hz-0.6B-CustomVoice", "speech_tokenizer"
    ),
    "speech tokenizer (standalone copy)": os.path.join(
        ROOT, "models", "Qwen3-TTS-Tokenizer-12Hz"
    ),
}

REQUIRED_FILES = ["config.json", "generation_config.json", "model.safetensors"]


def section(title: str) -> None:
    print()
    print("=" * 72)
    print(title)
    print("=" * 72)


def gpu_info():
    try:
        out = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,driver_version,memory.total,memory.used,memory.free",
                "--format=csv,noheader,nounits",
                "-i",
                "0",
            ],
            capture_output=True,
            text=True,
            timeout=30,
            check=True,
        ).stdout.strip()
    except Exception as exc:  # noqa: BLE001
        print(f"  nvidia-smi unavailable: {type(exc).__name__}: {exc}")
        return None
    name, driver, total, used, free = [p.strip() for p in out.split(", ", 4)]
    print(f"  gpu      : {name}")
    print(f"  driver   : {driver}")
    print(f"  vram     : {free} MiB free / {total} MiB total ({used} MiB in use)")
    return int(free), int(total)


def main() -> int:
    failures = []

    section("python")
    print(f"  executable : {sys.executable}")
    print(f"  version    : {sys.version.split()[0]}")
    in_venv = sys.prefix != getattr(sys, "base_prefix", sys.prefix)
    print(f"  venv       : {in_venv} (prefix={sys.prefix})")
    if not in_venv:
        failures.append("not running inside voice-output/.venv")

    section("gpu")
    info = gpu_info()
    if info is None:
        failures.append("nvidia-smi unavailable")
    elif info[0] < 3500:
        failures.append(f"only {info[0]} MiB free VRAM (need >= 3500 MiB)")

    section("packages")
    import importlib.metadata as md

    for pkg, want in EXPECTED.items():
        try:
            got = md.version(pkg)
        except md.PackageNotFoundError:
            print(f"  {pkg:<14} MISSING")
            failures.append(f"{pkg} not installed")
            continue
        mark = ""
        # Compare on the base version so "+cu126" local tags still match.
        if want and got.split("+")[0] != want:
            mark = f"  <-- expected {want}"
            failures.append(f"{pkg}=={got}, expected {want}")
        print(f"  {pkg:<14} {got}{mark}")

    section("torch / cuda")
    try:
        import torch

        print(f"  torch          : {torch.__version__}")
        print(f"  cuda build     : {torch.version.cuda}")
        print(f"  cuda available : {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            print(f"  device         : {torch.cuda.get_device_name(0)}")
            print(f"  capability     : {torch.cuda.get_device_capability(0)}")
            print(f"  bf16 supported : {torch.cuda.is_bf16_supported()}")
        else:
            failures.append("torch.cuda.is_available() is False")
    except Exception as exc:  # noqa: BLE001
        print(f"  import torch failed: {type(exc).__name__}: {exc}")
        failures.append("torch import failed")

    section("model files")
    for label, path in MODEL_DIRS.items():
        if not os.path.isdir(path):
            print(f"  {label:<36} MISSING  {path}")
            failures.append(f"missing dir: {path}")
            continue
        size = sum(
            os.path.getsize(os.path.join(dp, f))
            for dp, _, fs in os.walk(path)
            for f in fs
        )
        print(f"  {label:<36} {size / 1e6:>9.1f} MB  {path}")
        if label == "model":
            for req in REQUIRED_FILES:
                if not os.path.exists(os.path.join(path, req)):
                    failures.append(f"missing file: {os.path.join(path, req)}")

    section("result")
    if failures:
        print("  NOT READY:")
        for f in failures:
            print(f"    - {f}")
        return 1
    print("  READY: environment and model files are in place.")
    print("  run: run_tts.bat   (or  .venv\\Scripts\\python.exe tools\\test_qwen3_tts.py)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
