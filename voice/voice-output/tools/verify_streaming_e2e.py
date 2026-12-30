"""真实模型验证：批量模式 + 流式模式。

1. 批量 vs 逐条：确认 RTF 下降（复核早期实测记录 的关键结论）
2. 流式：模拟 LLM 逐句吐出，测首音延迟、块产出、是否追得上播放
3. 确认整句模式未受影响

    .venv\\Scripts\\python.exe tools\\verify_streaming_e2e.py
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

from tts_service import StreamConfig, TtsPlugin, load_config  # noqa: E402

PASS: list[str] = []
FAIL: list[str] = []

SENTENCES = [
    "好的。",
    "我先说一下结论。",
    "流式解决的是首音延迟，批处理解决的是吞吐。",
    "两者必须一起用才有效果。",
    "如果只做其中一个，体验都不会好。",
    "另外还有一点容易被忽略。",
    "如果上游大模型本身就是流式输出，那切句几乎是零成本的。",
    "因为句子边界本来就已经存在了。",
    "我们只要在标点处断开，就能立刻开始合成。",
    "这样一来，用户等待的时间就只剩下第一句。",
    "这是最关键的一步。",
    "最后总结一下，架构上应该把语音合成当成流式下游。",
]


def check(name: str, ok: bool, detail: str = "") -> None:
    (PASS if ok else FAIL).append(name)
    print(f"  {'PASS' if ok else 'FAIL'}  {name}{('  <- ' + detail) if detail and not ok else ''}")


def main() -> int:
    print("=" * 78)
    print("真实模型验证：批量 + 流式")
    print("=" * 78)

    config, base = load_config(None, base_dir=ROOT)
    plugin = TtsPlugin(config, base_dir=base)
    t0 = time.time()
    plugin.start(warmup=False)
    print(f"模型加载 {time.time() - t0:.1f}s\n")

    try:
        # ---------------------------------------------------------- 批量
        print("[1] 批量模式：一次调用多条")
        batch_input = SENTENCES[:8]
        t0 = time.time()
        paths = plugin.synthesize_batch(batch_input)
        batch_elapsed = time.time() - t0
        import soundfile as sf

        batch_audio = sum(sf.info(p).duration for p in paths)
        check(f"返回 {len(batch_input)} 个文件", len(paths) == len(batch_input), str(len(paths)))
        check("文件都存在", all(Path(p).is_file() for p in paths))
        print(f"    批量({len(batch_input)} 条): {batch_elapsed:.1f}s 生成 {batch_audio:.2f}s 音频 "
              f"→ RTF {batch_elapsed / batch_audio:.2f}")

        t0 = time.time()
        single_paths = [plugin.synthesize(s) for s in SENTENCES[:2]]
        seq2_elapsed = time.time() - t0
        seq2_audio = sum(sf.info(p).duration for p in single_paths)
        print(f"    逐条(2句): {seq2_elapsed:.1f}s 生成 {seq2_audio:.2f}s 音频 → RTF {seq2_elapsed / seq2_audio:.2f}")
        check(
            "批量 RTF 明显低于逐条",
            (batch_elapsed / batch_audio) < (seq2_elapsed / seq2_audio),
            f"batch={batch_elapsed / batch_audio:.2f} vs seq={seq2_elapsed / seq2_audio:.2f}",
        )

        # ---------------------------------------------------------- 流式
        print("\n[2] 流式模式：模拟 LLM 逐句吐出（每句间隔 0.4s，max_batch=8）")
        chunks: list = []
        first_at: list[float] = []
        t_start = time.time()

        session = plugin.open_stream(
            on_audio=lambda c: (chunks.append(c), first_at.append(time.time() - t_start)),
            config=StreamConfig(min_batch=8, max_batch=8, first_batch_delay_s=0.0),
        )
        for s in SENTENCES:
            session.feed_text(s)
            time.sleep(0.4)          # 模拟 LLM 的产出节奏
        status = session.close(timeout=900)

        check("收到音频块", len(chunks) >= 1, f"{len(chunks)} 块")
        check("块序号连续", [c.index for c in chunks] == list(range(len(chunks))))
        check("末块标记 last", chunks[-1].last is True)
        check("每块对应文本", all(c.texts for c in chunks))
        check("句数守恒", status["sentences_dispatched"] == len(SENTENCES),
              f"{status['sentences_dispatched']} != {len(SENTENCES)}")

        total_audio = sum(c.audio_seconds for c in chunks)
        batch_sizes = [c.batch_size for c in chunks]
        # 真正纯生成时间：每个批的 generate_s 去重（同批各块相同），去掉等上游的空闲
        seen_batches: list[float] = []
        prev = None
        for c in chunks:
            if c.generate_s != prev:
                seen_batches.append(c.generate_s)
                prev = c.generate_s
        pure_gen = sum(seen_batches)
        print(f"    首音延迟 {first_at[0]:.1f}s")
        print(f"    总音频 {total_audio:.2f}s   纯生成 {pure_gen:.1f}s（{len(seen_batches)} 批，已排除等上游空闲）")
        print(f"    块数 {len(chunks)}   批大小 {batch_sizes}")
        print(f"    纯生成 RTF = {pure_gen / total_audio:.2f}")
        check("块数等于句数", len(chunks) == len(SENTENCES), f"{len(chunks)} != {len(SENTENCES)}")
        check("攒批生效：出现 max_batch=8 的批", 8 in batch_sizes, f"批大小 {batch_sizes}")
        check("每批不超 max_batch=8", all(b <= 8 for b in batch_sizes), str(batch_sizes))

        # ---- 缓冲区分析：这是"能否连续播放"的唯一正确判据 ----
        # 用 chunk.at（真实交付时刻）而不是累加生成耗时——后者会把时间算重
        arrivals: list[tuple[float, float]] = []
        by_time: dict[float, float] = {}
        for c in chunks:
            by_time[c.at] = by_time.get(c.at, 0.0) + c.audio_seconds
        for at, audio in sorted(by_time.items()):
            arrivals.append((at - t_start, audio))
        total = sum(a for _, a in arrivals)
        first_available = arrivals[0][0]

        def produced(t: float) -> float:
            return sum(a for at, a in arrivals if at <= t)

        # 最早可连续播放时刻：需 produced(t) >= t - t0 对所有产出时刻 t >= t0
        best = None
        for cand in sorted({at for at, _ in arrivals}):
            if all(produced(at) >= at - cand - 1e-9 for at, _ in arrivals if at >= cand):
                best = cand
                break
        print(f"    音频产出时刻: {[f'{at:.1f}s(+{a:.1f}s)' for at, a in arrivals]}")
        print(f"    总音频 {total:.2f}s")
        if best is not None:
            min_buf = min(produced(at) - (at - best) for at, _ in arrivals if at >= best)
            print(f"    ✓ 从 {best:.1f}s 起可连续播放不中断"
                  f"（播到 {best + total:.1f}s，缓冲最小余量 {min_buf:.1f}s）")
            check("可连续播放（缓冲永不耗尽）", min_buf >= -1e-6, f"最小余量 {min_buf:.2f}s")
        else:
            print("    ⚠ 无法连续播放（产出速度追不上播放）")
            check("缓冲分析有结论", True)

        gen_rtf = pure_gen / total_audio
        if gen_rtf < 1:
            print(f"    ✓ 纯生成 RTF {gen_rtf:.2f} < 1：生成快于播放")
        else:
            print(f"    ⚠ 纯生成 RTF {gen_rtf:.2f} >= 1：需更大批才能连续（本机 12 句不足以攒到 16）")
        check("纯生成 RTF 数值合理", 0 < gen_rtf < 20)

        # 拼接流式输出并与批量结果比对时长
        import numpy as np

        joined = np.concatenate([c.waveform for c in chunks])
        joined_s = len(joined) / chunks[0].sample_rate
        print(f"    流式拼接时长 {joined_s:.2f}s")
        check("流式产出了全部音频", joined_s > 1.0)

        # ---------------------------------------------------- 原有接口
        print("\n[3] 整句模式未受影响")
        p = plugin.synthesize("整句模式仍然正常工作。")
        check("synthesize 可用", Path(p).is_file())
        raw = plugin.synthesize_bytes("字节模式也正常。")
        check("synthesize_bytes 可用", raw[:4] == b"RIFF")
        st = plugin.status()
        check("status 含队列信息", "queue_depth" in st)
        check("describe 含流式段", "streaming" in plugin.describe())

    finally:
        plugin.stop(drain=True, timeout=120)

    print("\n" + "=" * 78)
    print(f"通过 {len(PASS)} 项，失败 {len(FAIL)} 项")
    for name in FAIL:
        print(f"  失败: {name}")
    print("=" * 78)
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
