"""端到端验证：用真实模型跑两种交付形态。

1. 插件形态：宿主 import → 注入日志 → start → synthesize(文件) → synthesize_bytes → status → stop
2. 队列形态：并发提交多个作业，验证串行、顺序、以及过载 BusyError
3. CLI 形态：由 tools/verify_cli.py 通过子进程单独验证（交互模式）

    .venv\\Scripts\\python.exe tools\\verify_e2e.py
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

from tts_service import BusyError, TtsPlugin, load_config  # noqa: E402

PASS: list[str] = []
FAIL: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    (PASS if ok else FAIL).append(name)
    print(f"  {'PASS' if ok else 'FAIL'}  {name}{('  <- ' + detail) if detail and not ok else ''}")


def main() -> int:
    print("=" * 72)
    print("端到端验证：插件形态 + 队列（真实模型）")
    print("=" * 72)

    # 宿主的日志回调 —— 验证日志接口注入
    host_log: list[dict] = []
    jobs_done: list[str] = []

    config, base = load_config(None, base_dir=ROOT)
    plugin = TtsPlugin(
        config,
        base_dir=base,
        log_sink=lambda rec: host_log.append(rec.to_dict()),
        job_sink=lambda rec: jobs_done.append(f"{rec.job_id}:{rec.state.value}"),
    )

    print(f"\n[1] 启动（配置来源 {config.source_files}）")
    t0 = time.time()
    status = plugin.start(warmup=False)
    print(f"  启动耗时 {time.time() - t0:.1f}s")
    check("ready", plugin.is_ready() is True)
    check("模型已加载", status.get("loaded") is True)
    check("报告音色", len(status.get("speakers", [])) == 9, str(status.get("speakers")))
    check("报告语言", len(status.get("languages", [])) == 11, str(status.get("languages")))
    check("运行设备在 GPU 上", "cuda" in str(status.get("runtime_device", "")), str(status.get("runtime_device")))
    check("记录了显存", (status.get("vram_allocated_mib") or 0) > 0, str(status.get("vram_allocated_mib")))

    try:
        print("\n[2] 输入输出接口：文本 → wav 文件")
        t0 = time.time()
        path = plugin.synthesize("插件接口验证：这是通过文件接口生成的第一段语音。")
        print(f"  生成耗时 {time.time() - t0:.1f}s")
        p = Path(path)
        check("文件存在", p.is_file())
        check("文件大小合理", p.stat().st_size > 10000, f"{p.stat().st_size} bytes")
        print(f"  -> {p}")

        print("\n[3] 输入输出接口：文本 → bytes（不落盘）")
        out_dir = plugin.config.output_dir(plugin.base_dir)
        before = set(os.listdir(out_dir)) if out_dir.is_dir() else set()
        raw = plugin.synthesize_bytes("字节接口验证，这段不应该产生文件。")
        after = set(os.listdir(out_dir)) if out_dir.is_dir() else set()
        check("返回 WAV 字节", raw[:4] == b"RIFF" and len(raw) > 10000, f"{len(raw)} bytes")
        check("确实没有落盘", before == after)

        print("\n[4] 异步接口 + 串行队列（3 个作业并发提交）")
        plugin.config.queue.max_depth = 4
        handles = [
            plugin.submit(f"队列验证第{i}句，请生成一小段语音。", speaker="vivian")
            for i in range(3)
        ]
        for h in handles:
            check(f"作业 {h.job_id} 初始为排队/运行中", h.state.value in {"queued", "running"})
        records = [h.wait(600) for h in handles]
        check("3 个作业全部完成", all(r.state.value == "done" for r in records))
        check("都产出了文件", all(r.audio_path and Path(r.audio_path).is_file() for r in records))
        check("作业按提交顺序完成（wait 顺序一致）",
              [r.job_id for r in records] == [h.job_id for h in handles])
        waits = [r.wait_s or 0 for r in records]
        check("后提交的作业确实排过队", waits[-1] >= waits[0], f"waits={waits}")
        check("记录了 RTF", all((r.rtf or 0) > 0 for r in records), str([r.rtf for r in records]))

        print("\n[5] 过载快速失败")
        plugin.config.queue.max_depth = 1
        accepted = busy = 0
        for i in range(8):
            try:
                plugin.submit(f"过载验证第{i}句，需要一点生成时间。")
                accepted += 1
            except BusyError:
                busy += 1
        check("触发 BusyError", busy > 0, f"accepted={accepted} busy={busy}")
        st = plugin.status()
        check("status 记录拒绝数", st["counters"]["rejected_busy"] >= 1, str(st["counters"]))

        print("\n[6] 队列内查询接口")
        jobs = plugin.jobs(20)
        check("jobs() 返回记录", len(jobs) >= 4, f"{len(jobs)} 条")
        done_jobs = [j for j in jobs if j["state"] == "done"]
        check("已完成作业可查询", len(done_jobs) >= 4)
        rec = plugin.job(done_jobs[0]["job_id"])
        check("job(id) 可查单条", rec is not None and rec.state.value == "done")

        print("\n[7] 日志接口")
        check("sink 收到日志", len(host_log) > 0, f"{len(host_log)} 条")
        events = {r["event"] for r in host_log}
        for expected in ("model.loading", "model.ready", "job.queued", "job.done"):
            check(f"日志含 {expected}", expected in events)
        check("job_sink 收到完成回调", len(jobs_done) >= 4, str(jobs_done[:3]))
        logs = plugin.logs(100)
        check("logs() 可取回", len(logs) > 0)
        check("日志含 rtf 字段", any(e.get("rtf") for e in logs))
        stats = plugin.log_stats()
        check("log_stats() 可用", stats["buffered"] > 0)
        if plugin.logger.jsonl_path:
            check("JSONL 落盘", plugin.logger.jsonl_path.is_file())
            print(f"  JSONL: {plugin.logger.jsonl_path}")

    finally:
        print("\n[8] 停止与显存释放")
        import torch

        before_free = None
        try:
            before_free = torch.cuda.memory_reserved() / 2**20
        except Exception:  # noqa: BLE001
            pass
        plugin.stop(drain=True, timeout=600)
        check("停止后 not ready", plugin.is_ready() is False)
        after_free = torch.cuda.memory_reserved() / 2**20
        check("显存已释放", after_free < (before_free or 0) or after_free == 0,
              f"reserved {before_free:.0f} -> {after_free:.0f} MiB")

    print("\n" + "=" * 72)
    print(f"通过 {len(PASS)} 项，失败 {len(FAIL)} 项")
    for name in FAIL:
        print(f"  失败: {name}")
    print("=" * 72)
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
