"""逐句合成的「接缝静音」代价（低延迟路线的音质成本）。

低延迟路线 = 每来一句就单独合成一块。代价是每句都自带一段首静音 + 尾静音，
拼起来就成了句间停顿。早期实测记录 对 Qwen3-TTS 量过同一件事
（4 句整段 vs 逐句，差 +0.64s），这里用同口径量 Kokoro。

只取前 6 句（72 字 / 283 音素，低于 510 音素上限），保证「整段一次」没被截断，
否则对比无效（截断见 tools/kokoro_probe_longtext.py）。

    .venv\\Scripts\\python.exe tools\\kokoro_probe_seams.py
"""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

import kokoro_lib as K  # noqa: E402
from verify_streaming_e2e import SENTENCES  # noqa: E402

VOICE = "zf_xiaoxiao"
LANG = "z"
N = 6                      # 前 6 句；再多就会撞上 510 音素截断
KEEP_MS = 60               # 裁剪后每端保留的静音


def lead_tail(wave: np.ndarray, sr: int, thresh: float = 1e-3) -> tuple[int, int]:
    loud = np.where(np.abs(wave) > thresh)[0]
    if len(loud) == 0:
        return len(wave), 0
    return int(loud[0]), int(len(wave) - 1 - loud[-1])


def trim(wave: np.ndarray, sr: int, keep_ms: int = KEEP_MS, thresh: float = 1e-3) -> np.ndarray:
    lead, tail = lead_tail(wave, sr, thresh)
    keep = int(sr * keep_ms / 1000)
    start = max(0, lead - keep)
    end = min(len(wave), len(wave) - tail + keep)
    return wave[start:end]


def main() -> int:
    print("=" * 80)
    print(f"Kokoro 逐句合成接缝静音（前 {N} 句，未触发截断）")
    print("=" * 80)
    eng = K.KokoroEngine(device="cuda")
    eng.synthesize("预热。", VOICE, LANG)

    texts = SENTENCES[:N]
    print(f"\n后 {N} 句，共 {sum(len(t) for t in texts)} 字")

    waves = []
    print(f"\n  {'#':>2} {'字数':>4} {'音频s':>6} {'首静音ms':>9} {'尾静音ms':>9}")
    for i, t in enumerate(texts):
        r = eng.synthesize(t, VOICE, LANG)
        waves.append(r["waveform"])
        lead, tail = lead_tail(r["waveform"], K.SAMPLE_RATE)
        print(f"  {i:>2} {len(t):>4} {r['audio_seconds']:>6.2f} "
              f"{lead / K.SAMPLE_RATE * 1000:>9.0f} {tail / K.SAMPLE_RATE * 1000:>9.0f}")

    joined = np.concatenate(waves)
    trimmed = np.concatenate([trim(w, K.SAMPLE_RATE) for w in waves])

    whole = eng.synthesize("".join(texts), VOICE, LANG)["waveform"]
    w_lead, w_tail = lead_tail(whole, K.SAMPLE_RATE)

    sr = K.SAMPLE_RATE
    d_join, d_trim, d_whole = len(joined) / sr, len(trimmed) / sr, len(whole) / sr
    print(f"\n  {'方案':<22} {'时长s':>7}  {'s/字':>6}  说明")
    print(f"  {'整段一次（参照）':<22} {d_whole:>7.2f}  {d_whole / sum(len(t) for t in texts):>6.3f}  "
          f"首静音 {w_lead / sr * 1000:.0f}ms 尾静音 {w_tail / sr * 1000:.0f}ms")
    print(f"  {'逐句拼接（低延迟）':<22} {d_join:>7.2f}  {d_join / sum(len(t) for t in texts):>6.3f}  "
          f"接缝多出 {d_join - d_whole:+.2f}s / {N - 1} 个接缝 = {(d_join - d_whole) / (N - 1):+.2f}s 每个")
    print(f"  {'逐句裁剪后拼接':<22} {d_trim:>7.2f}  {d_trim / sum(len(t) for t in texts):>6.3f}  "
          f"每端保留 {KEEP_MS}ms 静音；与整段差 {d_trim - d_whole:+.2f}s")

    print("\n  对照早期实测记录（Qwen3-TTS，4 句）：整段 18.16s vs 逐句 18.80s，"
          "差 +0.64s / 3 接缝 = +0.21s 每个")
    print(f"  Kokoro 同一口径 = {(d_join - d_whole) / (N - 1):+.2f}s 每个接缝")
    print("=" * 80)
    return 0


if __name__ == "__main__":
    sys.exit(main())
