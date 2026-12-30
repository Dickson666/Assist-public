"""流式场景模拟（缓冲区模型，判据可核对）。

核心量：缓冲区 buf(t) = 已产出音频 - 已播放音频。
播放要不中断，需要存在一个开始时刻 t_start 使 min_{t>t_start} buf(t) >= 0。

只用两个实测参数：RTF（生成耗时/音频时长）与每句音频时长。

    .venv\\Scripts\\python.exe tools\\sim_stream_timeline.py
"""
from __future__ import annotations

import sys

# 实测 RTF（RTF = 生成耗时 / 音频时长）
RTF = {
    1: 5.60,   # 混合长度单条实测基准
    2: 2.43,   # 同长度实测
    4: 1.29,   # 同长度实测
    6: 1.42,   # 混合长度（3~28 字）实测
    8: 0.66,   # 同长度实测
}
AUDIO_PER_SENTENCE = 3.84   # 混合长度 6 句实测 23.04s / 6
LLM_INTERVAL = 1.2          # LLM 吐一句的间隔（秒）
SENTENCES = 24


def rtf_for(n: int) -> float:
    keys = sorted(k for k in RTF if k <= n)
    return RTF[keys[-1]] if keys else RTF[1]


def simulate(max_batch: int, dwell_s: float) -> dict:
    """事件驱动：返回 batches 列表 [(start, finish, audio)] 与 LLM 完成时刻。"""
    batches = []
    pending = 0
    oldest_wait_start = None
    t = 0.0
    next_llm = 0.0
    gpu_free = 0.0
    llm_done = (SENTENCES - 1) * LLM_INTERVAL

    while next_llm <= llm_done or pending > 0:
        # 下一个可能发生动作的时刻
        t = max(t, min(next_llm, llm_done) if next_llm <= llm_done else gpu_free)

        if next_llm <= llm_done and next_llm <= t:
            while next_llm <= llm_done and next_llm <= t:
                pending += 1
                if oldest_wait_start is None:
                    oldest_wait_start = next_llm
                next_llm += LLM_INTERVAL

        if pending > 0 and gpu_free <= t:
            waited = t - (oldest_wait_start if oldest_wait_start is not None else t)
            if pending >= max_batch or next_llm > llm_done or waited >= dwell_s:
                n = min(pending, max_batch)
                pending -= n
                oldest_wait_start = None if pending == 0 else t
                audio = AUDIO_PER_SENTENCE * n
                gen = audio * rtf_for(n)
                batches.append((t, t + gen, audio))
                gpu_free = t + gen
                continue
        # 没动作可做就推进时间
        nxt = min([x for x in (next_llm, gpu_free) if x > t] or [t + 0.01])
        t = nxt

    return {"batches": batches, "llm_done": llm_done}


def analyze(res: dict) -> dict:
    """计算首音延迟、能否连续播放、以及连续播放的最早开始时刻。"""
    batches = res["batches"]
    if not batches:
        return {}
    # 产出曲线
    def produced_at(t: float) -> float:
        return sum(a for _, f, a in batches if f <= t)

    total_audio = sum(a for _, _, a in batches)
    finish = max(f for _, f, _ in batches)
    first_audio = batches[0][1]

    # 找最早的可连续播放时刻：播放从 t_start 开始，需要 buf(t) >= 0 对所有 t >= t_start
    # buf(t) = produced_at(t) + (t - t_start)(播放消耗)  → 等价于 produced_at(t) >= t - t_start
    best_start = None
    for cand in [f for _, f, _ in batches]:
        ok = True
        check_points = sorted({f for _, f, _ in batches} | {cand})
        for f in check_points:
            if f < cand:
                continue
            if produced_at(f) < f - cand - 1e-9:
                ok = False
                break
        if ok and produced_at(finish) >= finish - cand - 1e-9:
            best_start = cand
            break

    return {
        "first_audio": first_audio,
        "total_audio": total_audio,
        "finish": finish,
        "continuous_from": best_start,
        "n_batches": len(batches),
        "rtf_overall": finish / total_audio,
    }


def main() -> int:
    print("=" * 82)
    print(f"流式场景模拟（缓冲区模型）：LLM 每 {LLM_INTERVAL}s 吐一句，共 {SENTENCES} 句")
    print(f"每句音频约 {AUDIO_PER_SENTENCE}s → 总音频约 {AUDIO_PER_SENTENCE * SENTENCES:.0f}s")
    print("=" * 82)
    print(f"  {'批':>3} {'等待s':>6} {'批数':>5} {'首音s':>7} {'生成完s':>8} "
          f"{'连续播放最早s':>13} {'整体RTF':>8}")
    print("-" * 82)
    rows = []
    for batch in (1, 2, 4, 6, 8):
        for dwell in (0.0, 3.0):
            r = analyze(simulate(batch, dwell))
            if not r:
                continue
            r.update({"batch": batch, "dwell": dwell})
            rows.append(r)
            cont = f"{r['continuous_from']:.1f}" if r["continuous_from"] is not None else "无法连续"
            print(f"  {batch:>3} {dwell:>6.1f} {r['n_batches']:>5} {r['first_audio']:>7.1f} "
                  f"{r['finish']:>8.1f} {cont:>13} {r['rtf_overall']:>8.2f}")

    print("-" * 82)
    cont_ok = [r for r in rows if r["continuous_from"] is not None]
    if cont_ok:
        best = min(cont_ok, key=lambda r: r["continuous_from"])
        print(f"能做到连续播放的配置中，最早出声：batch={best['batch']} dwell={best['dwell']} "
              f"→ 从 {best['continuous_from']:.1f}s 起不中断")
        print(f"  （此时 TTS 已产出 {best['total_audio']:.1f}s 音频，足够播到 {best['finish']:.1f}s）")
    else:
        print("所有配置都无法连续播放（生成始终追不上播放）")
        worst = min(rows, key=lambda r: r["rtf_overall"])
        print(f"  整体 RTF 最低 {worst['rtf_overall']:.2f}（batch={worst['batch']}），"
              f"仍需 {worst['rtf_overall']:.2f} 倍加速才能连续播放")
    return 0


if __name__ == "__main__":
    sys.exit(main())
