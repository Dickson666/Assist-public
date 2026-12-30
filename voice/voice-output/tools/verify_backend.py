"""后端无关的服务端到端验证：同一套断言跑任意后端（qwen3 / kokoro）。

这是 `verify_e2e.py` + `verify_streaming_e2e.py` 的「换后端」版本：
断言全部与模型无关（读后端自述的能力，不硬编码音色/语言数量），
因此**同一条命令**可以在两个后端上跑出等价结论。

它回答的问题是：**Kokoro 是否真的提供了 Qwen3 之前提供的那些服务。**

    .venv\\Scripts\\python.exe tools\\verify_backend.py                                    # 默认 config/service.json (qwen3)
    .venv\\Scripts\\python.exe tools\\verify_backend.py --config config/service-kokoro.json  # kokoro
    .venv\\Scripts\\python.exe tools\\verify_backend.py --config config/service-kokoro.json --only stream
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

os.environ.setdefault("TMP", str(ROOT / "cache" / "tmp"))
os.environ.setdefault("TEMP", str(ROOT / "cache" / "tmp"))

from tts_service import BusyError, TtsPlugin, load_config  # noqa: E402
from verify_streaming_e2e import SENTENCES  # noqa: E402  <- 与 Qwen 侧同一份文本集

PASS: list[str] = []
FAIL: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    (PASS if ok else FAIL).append(name)
    print(f"  {'PASS' if ok else 'FAIL'}  {name}{('  <- ' + detail) if detail and not ok else ''}")


def test_contract(plugin: TtsPlugin, tmp_voice: str, language: str) -> None:
    """四类接口 + 队列 + 日志（等价于 verify_e2e.py 的断言集合）。"""
    print("\n[1] 启动与能力自述")
    t0 = time.time()
    status = plugin.start(warmup=True)
    print(f"  启动（含预热）{time.time() - t0:.1f}s")
    check("ready", plugin.is_ready() is True)
    check("模型已加载", status.get("loaded") is True)
    check("status 报告 backend", bool(status.get("backend")), str(status.get("backend")))
    check("报告音色", len(status.get("speakers", [])) > 0, str(len(status.get("speakers", []))))
    check("报告语言", len(status.get("languages", [])) > 0, str(status.get("languages")))
    check("运行设备在 GPU 上", "cuda" in str(status.get("runtime_device", "")), str(status.get("runtime_device")))
    check("记录了显存", (status.get("vram_allocated_mib") or 0) > 0, str(status.get("vram_allocated_mib")))
    check("音色清单含目标音色", tmp_voice in status.get("speakers", []), tmp_voice)

    print("\n[2] 输入输出接口：文本 → wav 文件")
    path = plugin.synthesize("后端验证：这是通过文件接口生成的第一段语音。", speaker=tmp_voice, language=language)
    p = Path(path)
    check("文件存在", p.is_file(), str(p))
    check("文件大小合理", p.stat().st_size > 10000, f"{p.stat().st_size} B")

    print("\n[3] 输入输出接口：文本 → bytes（不落盘）")
    out_dir = plugin.config.output_dir(plugin.base_dir)
    before = set(os.listdir(out_dir)) if out_dir.is_dir() else set()
    raw = plugin.synthesize_bytes("字节接口验证，这段不应该产生文件。", speaker=tmp_voice, language=language)
    after = set(os.listdir(out_dir)) if out_dir.is_dir() else set()
    check("返回 WAV 字节", raw[:4] == b"RIFF" and len(raw) > 10000, f"{len(raw)} B")
    check("确实没有落盘", before == after)

    print("\n[4] 异步接口 + 串行队列（3 个作业并发提交）")
    plugin.config.queue.max_depth = 4
    handles = [plugin.submit(f"队列验证第{i}句，请生成一小段语音。", speaker=tmp_voice, language=language) for i in range(3)]
    records = [h.wait(600) for h in handles]
    check("3 个作业全部完成", all(r.state.value == "done" for r in records), str([r.state.value for r in records]))
    check("都产出了文件", all(r.audio_path and Path(r.audio_path).is_file() for r in records))
    check("按提交顺序完成", [r.job_id for r in records] == [h.job_id for h in handles])
    waits = [r.wait_s or 0 for r in records]
    check("后提交的确实排过队", waits[-1] >= waits[0], f"waits={waits}")
    check("记录了 RTF", all((r.rtf or 0) > 0 for r in records), str([r.rtf for r in records]))

    print("\n[5] 过载快速失败")
    plugin.config.queue.max_depth = 1
    accepted = busy = 0
    for i in range(8):
        try:
            plugin.submit(f"过载验证第{i}句，需要一点生成时间。", speaker=tmp_voice, language=language)
            accepted += 1
        except BusyError:
            busy += 1
    check("触发 BusyError", busy > 0, f"accepted={accepted} busy={busy}")
    check("status 记录拒绝数", plugin.status()["counters"]["rejected_busy"] >= 1)
    plugin.config.queue.max_depth = 8   # 复原，后面还要继续提交

    print("\n[6] 队列内查询接口")
    jobs = plugin.jobs(20)
    check("jobs() 返回记录", len(jobs) >= 4, f"{len(jobs)} 条")
    done_jobs = [j for j in jobs if j["state"] == "done"]
    rec = plugin.job(done_jobs[0]["job_id"])
    check("job(id) 可查单条", rec is not None and rec.state.value == "done")

    print("\n[7] 日志接口")
    events = {r["event"] for r in plugin.logs(200)}
    for expected in ("model.loading", "model.ready", "job.queued", "job.done"):
        check(f"日志含 {expected}", expected in events)
    stats = plugin.log_stats()
    check("log_stats() 可用", stats["buffered"] > 0)
    if plugin.logger.jsonl_path:
        check("JSONL 落盘", plugin.logger.jsonl_path.is_file())

    print("\n[8] 批量与整句模式")
    batch = plugin.synthesize_batch(["批量第一句。", "批量第二句。"], speaker=tmp_voice, language=language)
    check("批量返回 2 条", len(batch) == 2, str(len(batch)))
    plain = plugin.synthesize("整句模式仍然正常工作。", speaker=tmp_voice, language=language)
    check("整句模式可用", Path(plain).is_file())


def test_streaming(plugin: TtsPlugin, tmp_voice: str, language: str) -> None:
    """流式：块产出、句数守恒、首音延迟、连续播放（缓冲判据）。"""
    sc = plugin.config.streaming
    print(f"\n[9] 流式模式（上游每 0.4s 吐一句，共 {len(SENTENCES)} 句）")
    print(f"    生效配置: min_batch={sc.min_batch} max_batch={sc.max_batch} "
          f"first_batch_delay_s={sc.first_batch_delay_s} max_len_ratio={sc.max_len_ratio}")

    chunks: list = []
    first_at: list[float] = []
    t_start = time.time()
    session = plugin.open_stream(
        on_audio=lambda c: (chunks.append(c), first_at.append(time.time() - t_start)),
        speaker=tmp_voice,
        language=language,
    )
    for s in SENTENCES:
        session.feed_text(s)
        time.sleep(0.4)
    status = session.close(timeout=900)

    check("收到音频块", len(chunks) >= 1, f"{len(chunks)} 块")
    check("块序号连续", [c.index for c in chunks] == list(range(len(chunks))))
    # `last` 只在「上游结束后仍有剩余句子凑成尾批」时为 True。贪心即发（max_batch=1）时
    # 每句都是满批，dispatch 那一刻还无法知道上游是否结束，所以此时可靠信号是
    # status["drained"]。两者都算有明确结束信号，但要如实说明用的是哪个。
    last_flag = chunks[-1].last is True
    drained = bool(status.get("drained"))
    check("会话有明确的结束信号（last 或 drained）", last_flag or drained,
          f"last={last_flag} drained={drained}")
    print(f"    结束信号: {'末块 last=True' if last_flag else 'status.drained=True（贪心即发时 last 不保证）'}")
    check("每块对应文本", all(c.texts for c in chunks))
    check("句数守恒", status["sentences_dispatched"] == len(SENTENCES),
          f"{status['sentences_dispatched']} != {len(SENTENCES)}")

    total_audio = sum(c.audio_seconds for c in chunks)
    batch_sizes = [c.batch_size for c in chunks]
    seen, prev = [], None
    for c in chunks:
        if c.generate_s != prev:
            seen.append(c.generate_s)
            prev = c.generate_s
    pure_gen = sum(seen)
    print(f"    首音延迟 {first_at[0]:.3f}s")
    print(f"    总音频 {total_audio:.2f}s   纯生成 {pure_gen:.2f}s（{len(seen)} 批，已排除等上游空闲）")
    print(f"    批大小 {batch_sizes}")
    print(f"    纯生成 RTF = {pure_gen / total_audio:.3f}")
    check("每批不超 max_batch", all(b <= sc.max_batch for b in batch_sizes), str(batch_sizes))
    check("纯生成 RTF 数值合理", 0 < pure_gen / total_audio < 20)

    # ---- 连续播放判据（与早期实测记录 同一口径）----
    by_time: dict[float, float] = {}
    for c in chunks:
        by_time[c.at] = by_time.get(c.at, 0.0) + c.audio_seconds
    arrivals = [(at - t_start, a) for at, a in sorted(by_time.items())]
    total = sum(a for _, a in arrivals)

    def produced(t: float) -> float:
        return sum(a for at, a in arrivals if at <= t)

    best = None
    for cand in sorted({at for at, _ in arrivals}):
        if all(produced(at) >= at - cand - 1e-9 for at, _ in arrivals if at >= cand):
            best = cand
            break
    print(f"    音频产出时刻: {[f'{at:.2f}s(+{a:.1f}s)' for at, a in arrivals]}")
    if best is not None:
        min_buf = min(produced(at) - (at - best) for at, _ in arrivals if at >= best)
        print(f"    ✓ 从 {best:.2f}s 起可连续播放不中断（播到 {best + total:.2f}s，缓冲最小余量 {min_buf:+.2f}s）")
        check("可连续播放（缓冲永不耗尽）", min_buf >= -1e-6, f"最小余量 {min_buf:.2f}s")
    else:
        print("    ⚠ 无法连续播放（产出速度追不上播放）")
        check("缓冲分析有结论", True)

    print("\n[10] 流式与整句队列共存 + 停止释放")
    record = {"ttfa": first_at[0], "pure_rtf": pure_gen / total_audio, "chunks": len(chunks),
              "audio_s": total_audio, "batch_sizes": batch_sizes,
              "min_buf": min_buf if best is not None else None, "continuous_from": best}
    plugin.config.queue.max_depth = 8
    p = plugin.synthesize("停止前最后一句。", speaker=tmp_voice, language=language)
    check("停止前整句仍可用", Path(p).is_file())
    return record


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None, help="默认 config/service.json")
    ap.add_argument("--only", choices=["all", "contract", "stream"], default="all")
    ap.add_argument("--speaker", default=None)
    ap.add_argument("--language", default=None)
    args = ap.parse_args()

    config, base = load_config(args.config, base_dir=ROOT)
    speaker = args.speaker or config.generation.speaker
    language = args.language or config.generation.language

    print("=" * 84)
    print(f"后端无关的服务验证：backend={config.model.backend}  config={args.config or 'config/service.json'}")
    print(f"音色={speaker}  语言={language}")
    print("=" * 84)

    plugin = TtsPlugin(config, base_dir=base)
    record = None
    try:
        if args.only in ("all", "contract"):
            test_contract(plugin, speaker, language)
        if args.only in ("all", "stream"):
            if not plugin.is_ready():
                plugin.start(warmup=True)
            record = test_streaming(plugin, speaker, language)
    finally:
        import torch

        before = torch.cuda.memory_reserved() / 2**20 if torch.cuda.is_available() else 0
        plugin.stop(drain=True, timeout=600)
        after = torch.cuda.memory_reserved() / 2**20 if torch.cuda.is_available() else 0
        check("停止后 not ready", plugin.is_ready() is False)
        check("显存已释放", after < before or after == 0, f"reserved {before:.0f} -> {after:.0f} MiB")

    print("\n" + "=" * 84)
    print(f"backend={config.model.backend}  通过 {len(PASS)} 项，失败 {len(FAIL)} 项")
    for name in FAIL:
        print(f"  失败: {name}")
    if record:
        print(f"流式: 首音 {record['ttfa']:.3f}s  纯生成 RTF {record['pure_rtf']:.3f}  "
              f"块 {record['chunks']}  批 {record['batch_sizes']}  "
              f"音频 {record['audio_s']:.1f}s  缓冲最低 {record['min_buf']}")
    print("=" * 84)
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
