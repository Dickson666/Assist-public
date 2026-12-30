"""Kokoro 部署自检：本地权重能否加载、能否出声、有多少音色/语言。

    .venv\\Scripts\\python.exe tools\\kokoro_check.py
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402

import kokoro_lib as K  # noqa: E402


def main() -> int:
    print("=" * 74)
    print("Kokoro-82M 部署自检（本地权重，无 HF 网络）")
    print("=" * 74)
    print(f"模型目录 : {K.MODEL_DIR}")
    print(f"权重     : {(K.MODEL_DIR / 'kokoro-v1_0.pth').stat().st_size / 1e6:.1f} MB")
    voices = K.all_voices()
    print(f"音色文件 : {len(voices)} 个（ModelScope 镜像 hexgrad/Kokoro-82M）")

    eng = K.KokoroEngine(device="cuda")
    print(f"加载耗时 : {eng.load_seconds:.2f}s")
    print(f"显存     : {eng.vram_mib()}")

    print("\n-- 各语言可用音色 --")
    for code, (_, name) in K.LANG_CODES.items():
        vs = K.voices_for(code)
        print(f"  {code} {name:<18} {len(vs):2d} 个: {', '.join(vs) if vs else '(无)'}")

    cases = [
        ("你好，我是本地部署的语音合成模型。", "zf_xiaoxiao", "z"),
        ("Hello from a local text to speech model.", "af_heart", "a"),
    ]
    print("\n-- 逐条生成 --")
    ok = True
    for text, voice, lang in cases:
        try:
            t_wall = time.perf_counter()
            r = eng.synthesize(text, voice, lang)
            wall = time.perf_counter() - t_wall
            peak = float(np.max(np.abs(r["waveform"])))
            rms = float(np.sqrt(np.mean(r["waveform"] ** 2)))
            silent = float(np.mean(np.abs(r["waveform"]) < 1e-4))
            out = K.write_wav(ROOT / "outputs" / "kokoro" / f"check_{lang}_{voice}.wav", r["waveform"])
            print(f"  [{lang}/{voice}] {r['audio_seconds']:.2f}s 音频 / {r['generate_s']:.3f}s 生成 "
                  f"→ RTF {r['rtf']:.3f}   (wall {wall:.3f}s)")
            print(f"      peak={peak:.4f} rms={rms:.4f} 静音占比={silent:.1%}  -> {out}")
            if peak < 0.01 or np.allclose(r["waveform"], 0):
                print("      !! 疑似静音")
                ok = False
        except Exception as exc:  # noqa: BLE001
            print(f"  [{lang}/{voice}] FAIL {type(exc).__name__}: {exc}")
            ok = False

    print("\nRESULT:", "OK" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
