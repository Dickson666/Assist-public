"""Minimal local deployment test for Qwen3-TTS-12Hz-0.6B-CustomVoice on GPU.

Checks free VRAM before loading anything, loads the model from the local
directory under voice-output/models (no runtime download), synthesizes one
Chinese sentence and writes a wav next to this script.

Run:
    .venv\\Scripts\\python.exe tools\\test_qwen3_tts.py
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
MODELS = os.path.join(ROOT, "models")

MODEL_DIR = os.path.join(MODELS, "Qwen3-TTS-12Hz-0.6B-CustomVoice")
SPEECH_TOKENIZER_DIR = os.path.join(MODELS, "Qwen3-TTS-Tokenizer-12Hz")

# 0.6B talker (bf16 ~1.81 GB on disk) + 12Hz speech tokenizer (~0.68 GB)
# + KV cache / activations headroom.
MIN_FREE_MIB = 3500


def free_vram_mib():
    """Return (free_mib, total_mib, name) for GPU 0, or None when unavailable."""
    try:
        out = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=memory.free,memory.total,name",
                "--format=csv,noheader,nounits",
                "-i",
                "0",
            ],
            capture_output=True,
            text=True,
            timeout=30,
            check=True,
        ).stdout.strip()
    except Exception:  # noqa: BLE001
        return None
    # name comes last and may contain commas, so split off only the 2 numbers
    free_s, total_s, name = out.split(", ", 2)
    return int(free_s), int(total_s), name


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--text",
        default="你好，我是本地部署的语音合成模型，现在正在用显卡生成这段语音。",
    )
    ap.add_argument("--language", default="Chinese")
    ap.add_argument("--speaker", default="Vivian")
    ap.add_argument("--instruct", default="")
    ap.add_argument("--out", default=os.path.join(ROOT, "outputs", "hello_qwen3_tts.wav"))
    ap.add_argument(
        "--dtype",
        default="bfloat16",
        choices=["bfloat16", "float16", "float32"],
    )
    ap.add_argument("--attn", default="sdpa", choices=["sdpa", "eager", "flash_attention_2"])
    ap.add_argument("--max-new-tokens", type=int, default=1024)
    ap.add_argument(
        "--skip-vram-check",
        action="store_true",
        help="bypass the pre-flight free-VRAM gate",
    )
    return ap.parse_args()


def main() -> int:
    args = parse_args()

    print("=" * 72)
    print("Qwen3-TTS-12Hz-0.6B-CustomVoice :: local deployment test")
    print("=" * 72)
    print(f"python     : {sys.executable}")
    print(f"model dir  : {MODEL_DIR}")
    print(f"tokenizer  : {SPEECH_TOKENIZER_DIR}")

    if not os.path.isdir(MODEL_DIR):
        print(f"ERROR: model directory missing: {MODEL_DIR}")
        return 2
    if not os.path.isdir(SPEECH_TOKENIZER_DIR):
        print(f"ERROR: speech tokenizer directory missing: {SPEECH_TOKENIZER_DIR}")
        return 2

    # ---------------------------------------------------------------- imports
    t0 = time.time()
    import torch
    import soundfile as sf
    from qwen_tts import Qwen3TTSModel

    print(f"torch      : {torch.__version__}  (cuda build: {torch.version.cuda})")
    print(f"imports ok : {time.time() - t0:.1f}s")

    # ------------------------------------------------------- VRAM pre-flight
    info = free_vram_mib()
    if info is None:
        print("WARNING: nvidia-smi unavailable, cannot verify free VRAM")
    else:
        free, total, name = info
        print(f"gpu        : {name}")
        print(f"vram       : {free} MiB free / {total} MiB total")
        if not args.skip_vram_check and free < MIN_FREE_MIB:
            print(f"ABORT: need at least {MIN_FREE_MIB} MiB free VRAM, only {free} MiB available.")
            print("       Close other GPU consumers or free memory, then re-run.")
            return 3

    if not torch.cuda.is_available():
        print("ERROR: torch cannot see CUDA. This test requires a GPU.")
        return 4

    dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}[
        args.dtype
    ]
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    # ------------------------------------------------------------ load model
    print("-" * 72)
    print(f"loading model (dtype={args.dtype}, attn={args.attn}) ...")
    t0 = time.time()
    # The 12Hz speech tokenizer is loaded by the model itself from the
    # bundled <model_dir>/speech_tokenizer/ subfolder, so a local model dir
    # needs no extra arguments and no network access.
    model = Qwen3TTSModel.from_pretrained(
        MODEL_DIR,
        device_map="cuda:0",
        dtype=dtype,
        attn_implementation=args.attn,
    )
    print(f"load ok    : {time.time() - t0:.1f}s")
    print(f"vram after load: {torch.cuda.memory_allocated() / 2**20:.0f} MiB allocated, "
          f"{torch.cuda.memory_reserved() / 2**20:.0f} MiB reserved")
    print("speakers   :", model.get_supported_speakers())
    print("languages  :", model.get_supported_languages())

    # ------------------------------------------------------------- synthesize
    print("-" * 72)
    print(f"text       : {args.text}")
    print(f"speaker    : {args.speaker} / language: {args.language}")
    kwargs = dict(
        text=args.text,
        language=args.language,
        speaker=args.speaker,
        max_new_tokens=args.max_new_tokens,
    )
    if args.instruct:
        kwargs["instruct"] = args.instruct

    t0 = time.time()
    wavs, sr = model.generate_custom_voice(**kwargs)
    gen_s = time.time() - t0
    peak = torch.cuda.max_memory_allocated() / 2**20
    print(f"generated  : {gen_s:.1f}s, peak VRAM {peak:.0f} MiB")

    # ------------------------------------------------------------------ write
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    sf.write(args.out, wavs[0], sr)
    dur = len(wavs[0]) / sr
    print("-" * 72)
    print(f"wav        : {args.out}")
    print(f"sample rate: {sr} Hz   duration: {dur:.2f}s   samples: {len(wavs[0])}")
    print(f"rtf        : {gen_s / dur:.2f} (generation time / audio duration)")
    print("RESULT     : OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
