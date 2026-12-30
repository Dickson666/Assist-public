"""测量批间 RTF 波动：验证"平均 RTF < 1"是否可靠。

问题（用户提出）：RTF 取决于批内最长那句。一长一短交替时，
长句批会把 RTF 拉高，缓冲被抽干；坏批连续出现就可能停顿。
平均 RTF < 1 并不能保证不中断。

本脚本量化三件事：
1. 同批内长度差异如何影响该批 RTF（全短 / 全中 / 全长）
2. 最坏情况：批内 1 长句 + N-1 短句（padding 最浪费）
3. 用实测值跑对抗性交替序列，看缓冲会掉多深

    .venv\\Scripts\\python.exe tools\\probe_rtf_variance.py
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

os.environ.setdefault("TMP", str(ROOT / "cache" / "tmp"))
os.environ.setdefault("TEMP", str(ROOT / "cache" / "tmp"))

import torch  # noqa: E402

from tts_service import load_config  # noqa: E402

SHORT = ["好的。", "是的。", "明白。", "可以。", "收到。", "没问题。", "继续。", "然后呢。"]
LONG = [
    "这个问题问得非常关键，我需要先确认一下你的具体使用场景是什么。",
    "如果上游大模型本身就是流式输出，那切句几乎是零成本的，因为边界本来就在。",
    "我们只要在标点处断开，就能立刻开始合成，而不需要等整段文本全部写完。",
    "所以架构上应该把语音合成当成流式下游，而不是等全部生成完再做批处理。",
    "当然这里有一个前提条件，就是生成速度必须能够追得上音频的播放速度。",
    "否则就会出现反复卡顿，用户会明显感觉到语音在等待模型继续生成。",
    "这是最关键的一步，也是最容易被忽略的一步，必须提前规划好缓冲策略。",
    "最后总结一下，低延迟和连续播放这两个目标之间存在真实的取舍关系。",
]


def run_batch(tts, texts: list[str]) -> tuple[float, float, float, float]:
    """返回 (生成耗时, 音频时长, RTF, 批内最长字符数)。"""
    n = len(texts)
    torch.cuda.synchronize()
    t0 = time.time()
    wavs, sr = tts.generate_custom_voice(
        text=texts, language=["Chinese"] * n, speaker=["vivian"] * n, max_new_tokens=512
    )
    torch.cuda.synchronize()
    gen = time.time() - t0
    audio = sum(len(w) for w in wavs) / sr
    return gen, audio, gen / audio, max(len(t) for t in texts)


def main() -> int:
    config, base = load_config(None, base_dir=ROOT)
    from qwen_tts import Qwen3TTSModel

    tts = Qwen3TTSModel.from_pretrained(
        str(config.model.resolved_path(base)),
        device_map=config.model.device,
        dtype=getattr(torch, config.model.dtype),
        attn_implementation=config.model.attn_implementation,
    )
    print("=" * 82)
    print("批间 RTF 波动测量（批内长度差异的影响）")
    print("=" * 82)
    print(f"短句 {len(SHORT[0])} 字 × {len(SHORT)}   长句 {len(LONG[0])} 字 × {len(LONG)}")
    print(f"\n  {'场景':<26} {'最长字':>6} {'生成s':>7} {'音频s':>7} {'RTF':>6}")
    print("-" * 82)

    results: dict[str, tuple[float, float]] = {}

    cases = [
        ("全短句 batch=8", SHORT),
        ("全长句 batch=8", LONG),
        ("1长+7短（最坏 padding）", [LONG[0]] + SHORT[:7]),
        ("4长+4短", LONG[:4] + SHORT[:4]),
    ]
    for label, texts in cases:
        gen, audio, rtf, longest = run_batch(tts, texts)
        results[label] = (audio, rtf)
        print(f"  {label:<26} {longest:>6} {gen:>7.2f} {audio:>7.2f} {rtf:>6.2f}")

    # 计算混合序列的预期 RTF（按批）
    print("-" * 82)
    worst = max(results.values(), key=lambda x: x[1])
    best = min(results.values(), key=lambda x: x[1])
    print(f"  最好批 RTF {best[1]:.2f}   最差批 RTF {worst[1]:.2f}   "
          f"波动 {worst[1] / best[1]:.1f} 倍")

    # ---- 对抗性序列模拟：用实测 RTF 而不是假设常数 ----
    #
    # 模型：时间流逝 T 期间，产出 audio 秒音频、同时播放 T 秒。
    # 缓冲变化 = audio - T。批 RTF = T/audio > 1 时缓冲下降。
    # 这里假设"生成期间也在播放"（最激进的省等待策略），因此缓冲若为负，
    # 就是真的会停下来等生成。
    print("\n" + "=" * 82)
    print("对抗性交替序列：长句批反复出现时缓冲如何变化")
    print("=" * 82)

    def batch_of(kind: str) -> tuple[float, float]:
        if kind == "L":
            return results["全长句 batch=8"]
        if kind == "S":
            return results["全短句 batch=8"]
        return results["1长+7短（最坏 padding）"]

    scenarios = [
        ("交替：长批/短批", ["L", "S"] * 6),
        ("坏批连发：长长短短", ["L", "L", "S", "S"] * 3),
        ("最坏：全是 1长+7短", ["BAD"] * 12),
        ("全短句（理想）", ["S"] * 12),
    ]

    print(f"  {'序列':<24} {'总音频s':>9} {'总生成s':>9} {'整体RTF':>8} {'缓冲最低s':>10}")
    print("  " + "-" * 64)
    for label, pattern in scenarios:
        buf = 0.0
        total_audio = 0.0
        total_gen = 0.0
        min_buf = None
        for kind in pattern:
            audio, rtf = batch_of(kind)
            gen = audio * rtf
            total_audio += audio
            total_gen += gen
            buf += audio - gen          # 产出补偿，生成耗时消耗
            min_buf = buf if min_buf is None else min(min_buf, buf)
        print(f"  {label:<24} {total_audio:>9.1f} {total_gen:>9.1f} "
              f"{total_gen / total_audio:>8.2f} {min_buf:>10.1f}")

    print("\n说明：**整体 RTF 只看总量，缓冲最低值才反映过程中会不会卡** ——")
    print("      两者可能给出相反结论：整体 RTF < 1 但中途缓冲依然可能为负。")
    print("      上面每行假设一开始缓冲为 0（即乐观地从第一块就开播），")
    print("      实际部署应保留正的安全缓冲，安全缓冲至少要有 -缓冲最低值 那么多。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
