"""测量 1/3：Kokoro-82M 的纯生成 RTF（吞吐口径）。

文本集直接 `import` 自 tools/verify_streaming_e2e.py，保证与 Qwen3-TTS 的
实测口径完全一致（同一个 SENTENCES 常量，不是抄一份）。

同时把单条耗时拆成 g2p（CPU 文本前端）与 model（GPU 前向）两段——
Kokoro 的中文 G2P 是 jieba + pypinyin + cn2an，若它占大头，那么"批处理"
这条路对 Kokoro 就没有意义，得先知道是哪一段慢。

口径（见早期实测记录 / SERVICE.md §3.4）：
  纯生成 RTF = Σ生成耗时 ÷ Σ音频时长（不含任何等上游的空闲）

    .venv\\Scripts\\python.exe tools\\kokoro_probe_rtf.py
"""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))

import kokoro_lib as K  # noqa: E402
from verify_streaming_e2e import SENTENCES  # noqa: E402  <- 与 Qwen 侧同一份文本集

VOICE = "zf_xiaoxiao"
LANG = "z"

# 长度扫描：对应早期实测记录「单条长句无法批处理」那个痛点
LENGTH_SWEEP = {
    3: "好的。",
    8: "我先说一下结论。",
    16: "流式解决的是首音延迟，批处理解决的是吞吐。",
    24: "两者必须一起用才有效果，如果只做其中一个，体验都不会好。",
    32: "如果上游大模型本身就是流式输出，那切句几乎是零成本的，因为句子边界本来就已经存在了。",
    36: "我们只要在标点处断开就能立刻开始合成，这样一来用户等待的时间就只剩下第一句，这是最关键的一步。",
}


def main() -> int:
    print("=" * 78)
    print("Kokoro-82M 纯生成 RTF（文本集 = tools/verify_streaming_e2e.py 的 SENTENCES）")
    print("=" * 78)
    eng = K.KokoroEngine(device="cuda")
    print(f"模型加载 {eng.load_seconds:.2f}s   显存 {eng.vram_mib()}")
    print(f"音色 {VOICE} / lang={LANG}   共 {len(SENTENCES)} 句")

    # 预热：第一次前向要编译/autotune CUDA kernel，不能算进正式测量
    eng.synthesize("预热。", VOICE, LANG)
    if eng.device.startswith("cuda"):
        import torch

        torch.cuda.reset_peak_memory_stats()

    # ---------------------------------------------------------------- 逐条
    print(f"\n[1] 逐条生成 {len(SENTENCES)} 句（与 verify_streaming_e2e 的逐条对照同口径）")
    print(f"  {'#':>2}  {'字数':>4}  {'音频s':>6}  {'g2p_s':>6}  {'model_s':>7}  {'总s':>6}  {'RTF':>6}")
    rows = []
    for i, s in enumerate(SENTENCES):
        r = eng.synthesize_split(s, VOICE, LANG)
        rows.append(r)
        print(f"  {i:>2}  {len(s):>4}  {r['audio_seconds']:>6.2f}  {r['g2p_s']:>6.3f}  "
              f"{r['model_s']:>7.3f}  {r['generate_s']:>6.2f}  {r['rtf']:>6.3f}")

    tot_gen = sum(r["generate_s"] for r in rows)
    tot_audio = sum(r["audio_seconds"] for r in rows)
    tot_g2p = sum(r["g2p_s"] for r in rows)
    tot_model = sum(r["model_s"] for r in rows)
    print(f"\n  合计: 生成 {tot_gen:.2f}s = g2p {tot_g2p:.2f}s ({tot_g2p / tot_gen:.0%}) "
          f"+ model {tot_model:.2f}s ({tot_model / tot_gen:.0%})")
    print(f"        音频 {tot_audio:.2f}s")
    print(f"        纯生成 RTF（端到端）   = {tot_gen / tot_audio:.3f}")
    print(f"        纯生成 RTF（仅 GPU 段） = {tot_model / tot_audio:.3f}")
    print(f"        单条最慢 RTF = {max(r['rtf'] for r in rows):.3f}   "
          f"单条最快 RTF = {min(r['rtf'] for r in rows):.3f}")

    # -------------------------------------------------- 与 Qwen 侧"批量 8 条"对齐
    first8 = rows[:8]
    g8 = sum(r["generate_s"] for r in first8)
    a8 = sum(r["audio_seconds"] for r in first8)
    print(f"\n[2] 对齐 verify_streaming_e2e [1] 的『批量 8 条』（SENTENCES[:8]）")
    print(f"    8 条: {g8:.2f}s 生成 {a8:.2f}s 音频 → RTF {g8 / a8:.3f}")

    # ---------------------------------------------------------------- 长度扫描
    print("\n[3] 长度扫描（单条长句是 Qwen 侧最大的痛点：单条 RTF ≈ 5）")
    print(f"  {'字数':>4}  {'音频s':>6}  {'g2p_s':>6}  {'model_s':>7}  {'RTF':>6}")
    for n, text in LENGTH_SWEEP.items():
        r = eng.synthesize_split(text, VOICE, LANG)
        print(f"  {len(text):>4}  {r['audio_seconds']:>6.2f}  {r['g2p_s']:>6.3f}  "
              f"{r['model_s']:>7.3f}  {r['rtf']:>6.3f}")

    print(f"\n显存: {eng.vram_mib()}")
    print("=" * 78)
    return 0


if __name__ == "__main__":
    sys.exit(main())
