"""Verify a generated wav: format, duration, and that it contains real audio."""
from __future__ import annotations

import os
import sys

import numpy as np
import soundfile as sf

path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "outputs", "hello_qwen3_tts.wav"
)

data, sr = sf.read(path, always_2d=True)
mono = data.mean(axis=1)
peak = float(np.max(np.abs(mono)))
rms = float(np.sqrt(np.mean(mono**2)))
# crude silence audit: fraction of 20 ms frames below -60 dBFS
frame = max(1, int(0.02 * sr))
frames = [mono[i : i + frame] for i in range(0, len(mono) - frame + 1, frame)]
quiet = sum(1 for f in frames if float(np.sqrt(np.mean(f**2))) < 1e-3)

print(f"file       : {path}")
print(f"size       : {os.path.getsize(path) / 1024:.1f} KiB")
print(f"sample rate: {sr} Hz")
print(f"channels   : {data.shape[1]}")
print(f"samples    : {len(mono)}")
print(f"duration   : {len(mono) / sr:.2f} s")
print(f"dtype      : {data.dtype}")
print(f"peak       : {peak:.4f}")
print(f"rms        : {rms:.4f}")
print(f"silent frames: {quiet}/{len(frames)} ({100 * quiet / max(len(frames), 1):.1f}%)")

ok = sr > 0 and len(mono) > sr * 0.5 and peak > 0.01 and rms > 0.001
print("VERDICT    :", "REAL AUDIO" if ok else "SUSPECT (too quiet / too short)")
sys.exit(0 if ok else 1)
