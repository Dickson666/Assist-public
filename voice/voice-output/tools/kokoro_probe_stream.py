"""测量 3/3：能否「连续播放」——看缓冲区是否耗尽（唯一正确判据）。

口径严格照 tools/verify_streaming_e2e.py 与早期实测记录：
  1. 模拟上游 LLM 每 0.4s 吐一句（与 verify_streaming_e2e 相同节奏）
  2. 记录每块音频的**真实到达时刻**（不是累加生成耗时，那会算重时间）
  3. produced(t) = 到 t 为止已产出的音频秒数
  4. 「最早可连续播放时刻」= 最小 cand，使所有 t ≥ cand 都满足 produced(t) ≥ t − cand
  5. 缓冲最小余量 = 从该时刻起播，缓冲的最低剩余（≥0 即全程不中断）

跑两种策略，回答「低延迟」和「连续播放」能不能同时拿到：
  A 逐句即发（max_batch 等价于 1）—— 只有 RTF ≪ 1 才可行的打法
  B 攒满 8 句再发 —— Qwen 侧正在用的打法（其 TTFA 35~38s）

    .venv\\Scripts\\python.exe tools\\kokoro_probe_stream.py
"""
from __future__ import annotations

import queue
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))

import kokoro_lib as K  # noqa: E402
from verify_streaming_e2e import SENTENCES  # noqa: E402

VOICE = "zf_xiaoxiao"
LANG = "z"
GAP = 0.4          # 模拟 LLM 每句产出间隔，与 verify_streaming_e2e 一致


def run_strategy(eng, sentences, max_batch: int, gap: float = GAP) -> dict:
    """喂句线程 + 合成线程，模拟真实服务。返回实测时间线。"""
    q: queue.Queue = queue.Queue()
    done = threading.Event()
    arrivals: list[tuple[float, float, str]] = []   # (到达时刻, 音频秒, 文本)
    gen_times: list[float] = []
    groups: list[int] = []                          # 每批实际句数
    t_start = time.perf_counter()

    def feeder() -> None:
        for s in sentences:
            q.put((time.perf_counter() - t_start, s))
            time.sleep(gap)
        done.set()

    def worker() -> None:
        pending: list[tuple[float, str]] = []
        while True:
            # 只有「手上没有待发句」或「还没攒够一批且上游没结束」时才阻塞取句。
            # 注意：手上有货时也必须继续 get，否则会空转并永远收不到后续句子。
            need_more = (not pending) or (
                max_batch > 1 and len(pending) < max_batch and not done.is_set()
            )
            if need_more:
                try:
                    pending.append(q.get(timeout=0.05))
                except queue.Empty:
                    if done.is_set() and not pending:
                        return
                    continue
            while len(pending) < max_batch:
                try:
                    pending.append(q.get_nowait())
                except queue.Empty:
                    break
            if not done.is_set() and max_batch > 1 and len(pending) < max_batch:
                continue                                # 没攒够，继续等
            take, pending = pending, []
            groups.append(len(take))
            for _fed_t, text in take:
                t0 = time.perf_counter()
                r = eng.synthesize(text, VOICE, LANG)
                gen_times.append(time.perf_counter() - t0)
                arrivals.append((time.perf_counter() - t_start, r["audio_seconds"], text))

    th_feed = threading.Thread(target=feeder, daemon=True)
    th_work = threading.Thread(target=worker, daemon=True)
    th_feed.start()
    th_work.start()
    th_feed.join()
    th_work.join()
    arrivals.sort()

    total = sum(a for _, a, _ in arrivals)
    produced = lambda t: sum(a for at, a, _ in arrivals if at <= t)  # noqa: E731

    # 最早可连续播放时刻：与 verify_streaming_e2e 用同一个判定式
    best = None
    for cand in sorted({at for at, _, _ in arrivals}):
        if all(produced(at) >= at - cand - 1e-9 for at, _, _ in arrivals if at >= cand):
            best = cand
            break

    ts = [at for at, _, _ in arrivals]
    # 同口径（在各到达时刻取样）—— 用于和 Qwen 侧 +18.2s / +8.8s 直接对比
    same_formula = min(produced(at) - (at - best) for at in ts if at >= best) if best is not None else None
    # 真实最低点：缓冲在两次到达之间线性下降，谷底在「下一次到达的前一刻」
    true_min = None
    if best is not None:
        dips = [produced(ts[i]) - (ts[i + 1] - best) for i in range(len(ts) - 1)]
        if dips:
            true_min = min(dips)
    # 现实打法：拿到第一块就开播
    play_from_ttfa = min(produced(at) - (at - ts[0]) for at in ts) if ts else None

    return {
        "max_batch": max_batch,
        "arrivals": arrivals,
        "total_audio": total,
        "ttfa": ts[0] if ts else None,
        "pure_gen_rtf": sum(gen_times) / total if total else None,
        "gen_total": sum(gen_times),
        "best_start": best,
        "min_buf_same_formula": same_formula,
        "min_buf_true": true_min,
        "min_buf_from_ttfa": play_from_ttfa,
        "groups": groups,
        "last_arrival": ts[-1] if ts else None,
        "buf_at_last": (produced(ts[-1]) - (ts[-1] - best)) if best is not None else None,
    }


def report(tag: str, r: dict) -> None:
    print(f"\n[{tag}] max_batch={r['max_batch']}")
    print("    到达时间线: " + "  ".join(f"{at:.2f}s(+{a:.1f}s)" for at, a, _ in r["arrivals"]))
    print(f"    批大小    : {r['groups']}   （共 {len(r['arrivals'])} 块 = {len(SENTENCES)} 句）")
    print(f"    首音延迟  : {r['ttfa']:.2f}s")
    print(f"    总音频    : {r['total_audio']:.2f}s   纯生成 {r['gen_total']:.2f}s "
          f"→ 纯生成 RTF {r['pure_gen_rtf']:.3f}")
    if r["best_start"] is None:
        print("    !! 无法连续播放（产出速度追不上播放），缓冲会耗尽")
        return
    print(f"    可连续播放: 从 {r['best_start']:.2f}s 起，播到 {r['best_start'] + r['total_audio']:.2f}s")
    print(f"    缓冲最小余量（与 Qwen 侧同口径）: {r['min_buf_same_formula']:+.2f}s")
    print(f"    缓冲最小余量（真实谷底，下一次到达前）: {r['min_buf_true']:+.2f}s")
    print(f"    若一拿到首块就开播（{r['ttfa']:.2f}s），缓冲最低 {r['min_buf_from_ttfa']:+.2f}s")
    print(f"    最后一块到达于 {r['last_arrival']:.2f}s，此时缓冲已涨到 "
          f"{r['buf_at_last']:+.2f}s（此后只增不减，不会再耗尽）")


def main() -> int:
    print("=" * 78)
    print("Kokoro-82M 连续播放缓冲分析（文本集 = verify_streaming_e2e.SENTENCES，12 句）")
    print("=" * 78)
    eng = K.KokoroEngine(device="cuda")
    print(f"模型加载 {eng.load_seconds:.2f}s   显存 {eng.vram_mib()}")
    eng.synthesize("预热。", VOICE, LANG)      # 排除 kernel autotune

    results = []
    for tag, mb in (("A 逐句即发", 1), ("B 攒 8 句再发", 8)):
        r = run_strategy(eng, SENTENCES, max_batch=mb)
        results.append(r)
        report(tag, r)

    print("\n" + "-" * 78)
    print("对照 Qwen3-TTS（同一 12 句、同节奏，早期实测记录）:")
    print("  攒 8 句: 首音 38.6s，纯生成 RTF 1.35，缓冲最低 +18.2s")
    print("  限制长度差异: 首音 7.1s，纯生成 RTF 1.86，缓冲最低 +8.8s")
    print("-" * 78)
    print("=" * 78)
    return 0


if __name__ == "__main__":
    sys.exit(main())
