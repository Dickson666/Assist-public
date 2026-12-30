"""测量 2/3：Kokoro-82M 的首音延迟（TTFA）。

口径（SERVICE.md §3.4）：**从第一句文本喂入，到第一块音频产出**。
不含模型加载、不含预热。

Kokoro 没有"边生成边出流"的能力——一次调用产出一整句的波形——所以它的
TTFA 就等于「第一句的合成耗时」。因此这里要回答的是：

  1. 暖机后第一句要多久（冷启动那次要多久，服务要为此付预热成本吗）
  2. TTFA 随第一句长度怎么变（Qwen 侧首句越长首音越晚）
  3. 若照搬 Qwen 侧"攒 8 句再发"的策略，TTFA 会变成多少（对照 35~38s）

    .venv\\Scripts\\python.exe tools\\kokoro_probe_ttfa.py
"""
from __future__ import annotations

import statistics
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

import kokoro_lib as K  # noqa: E402

VOICE = "zf_xiaoxiao"
LANG = "z"
SHORT = "好的。"
BY_LENGTH = {
    3: "好的。",
    8: "我先说一下结论。",
    21: "流式解决的是首音延迟，批处理解决的是吞吐。",
    32: "如果上游大模型本身就是流式输出，那切句几乎是零成本的，因为句子边界本来就已经存在了。",
}


def main() -> int:
    print("=" * 78)
    print("Kokoro-82M 首音延迟 TTFA（口径：第一句喂入 → 第一块音频产出）")
    print("=" * 78)
    eng = K.KokoroEngine(device="cuda")
    print(f"模型加载 {eng.load_seconds:.2f}s（不算进 TTFA）")

    # ---------------------------------------------------------- 冷 vs 暖
    print("\n[1] 冷启动第一句 vs 暖机后第一句")
    t0 = time.perf_counter()
    r = eng.synthesize(SHORT, VOICE, LANG)
    cold = time.perf_counter() - t0
    print(f"  冷启动（进程内第一次前向，含 CUDA kernel 首次编译/autotune）: {cold * 1000:8.1f} ms")
    print(f"    ↳ 其中音频 {r['audio_seconds']:.2f}s")

    eng.synthesize("预热一次。", VOICE, LANG)

    warm = []
    for _ in range(10):
        t0 = time.perf_counter()
        r = eng.synthesize(SHORT, VOICE, LANG)
        warm.append((time.perf_counter() - t0) * 1000)
    print(f"  暖机后（10 次，同一句）: 中位 {statistics.median(warm):.1f} ms  "
          f"最小 {min(warm):.1f} ms  最大 {max(warm):.1f} ms")
    print(f"  → 冷/暖 比值 {cold * 1000 / statistics.median(warm):.1f}×  "
          f"（服务若不做预热，第一条要等这个冷启动值）")

    # ---------------------------------------------------------- 首句长度
    print("\n[2] TTFA 随「第一句长度」变化（各测 5 次取中位）")
    print(f"  {'字数':>4}  {'TTFA 中位 ms':>12}  {'音频 s':>7}  {'RTF':>6}")
    for n, text in BY_LENGTH.items():
        ts, audio = [], 0.0
        for _ in range(5):
            t0 = time.perf_counter()
            r = eng.synthesize(text, VOICE, LANG)
            ts.append((time.perf_counter() - t0) * 1000)
            audio = r["audio_seconds"]
        med = statistics.median(ts)
        print(f"  {len(text):>4}  {med:>12.1f}  {audio:>7.2f}  {med / 1000 / audio:>6.3f}")

    # ------------------------------------------- 若照搬 Qwen 的攒批策略
    print("\n[3] 照搬 Qwen 侧「攒 max_batch=8 再发」会是什么 TTFA")
    from verify_streaming_e2e import SENTENCES  # noqa: PLC0415

    upstream_gap = 0.4   # verify_streaming_e2e 模拟的 LLM 每句间隔
    for first_delay in (0.0, 0.4):
        wait = first_delay + upstream_gap * 7          # 等第 8 句到手
        batch = SENTENCES[:8]
        t0 = time.perf_counter()
        audio = 0.0
        for s in batch:
            audio += eng.synthesize(s, VOICE, LANG)["audio_seconds"]
        gen = time.perf_counter() - t0
        print(f"  首句延迟 {first_delay:.1f}s: 等 8 句 {wait:.1f}s + 生成 8 句 {gen:.2f}s "
              f"= TTFA {wait + gen:.2f}s   （8 句共 {audio:.1f}s 音频）")
    print("  ↳ Qwen3-TTS 同策略实测 TTFA 35.4~38.6s（README §8 / SERVICE.md §3.4）")

    print("=" * 78)
    return 0


if __name__ == "__main__":
    sys.exit(main())
