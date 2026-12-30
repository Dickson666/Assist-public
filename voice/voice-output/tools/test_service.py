"""服务接口自测：不需要 GPU / 模型权重。

用一个假的生成器替换真实模型，专门验证服务层的行为：
配置文件 / 启动接口 / 输入输出接口 / 日志接口，以及串行队列与过载快速失败。

    .venv\\Scripts\\python.exe tools\\test_service.py
"""
from __future__ import annotations

import os
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

os.environ.setdefault("TMP", str(ROOT / "cache" / "tmp"))
os.environ.setdefault("TEMP", str(ROOT / "cache" / "tmp"))

from tts_service import (  # noqa: E402
    BusyError,
    NotReadyError,
    ServiceLogger,
    SynthesisError,
    TtsPlugin,
    load_config,
)
from tts_service.plugin import JobState  # noqa: E402

SAMPLE_RATE = 24000
SPEAKERS = ["vivian", "serena", "ryan"]
LANGUAGES = ["auto", "chinese", "english"]

PASS: list[str] = []
FAIL: list[str] = []


def check(name: str, condition: bool, detail: str = "") -> None:
    (PASS if condition else FAIL).append(name)
    print(f"  {'PASS' if condition else 'FAIL'}  {name}{('  <- ' + detail) if detail and not condition else ''}")


class FakeModel:
    """模拟 Qwen3TTSModel：记录调用时间用于验证串行性。"""

    def __init__(self, ratio: float = 0.02, fail_on: str | None = None) -> None:
        self.ratio = ratio
        self.fail_on = fail_on
        self.calls: list[tuple[float, float, str]] = []
        self.concurrent = 0
        self.max_concurrent = 0
        self._lock = threading.Lock()

    def get_supported_speakers(self) -> list[str]:
        return list(SPEAKERS)

    def get_supported_languages(self) -> list[str]:
        return list(LANGUAGES)

    def generate_custom_voice(self, text: str, **kwargs):
        with self._lock:
            self.concurrent += 1
            self.max_concurrent = max(self.max_concurrent, self.concurrent)
        start = time.time()
        try:
            if self.fail_on and self.fail_on in text:
                raise RuntimeError(f"模拟生成失败: {text[:10]}")
            # 文本越长，"音频"越长
            seconds = max(0.05, len(text) * 0.01)
            time.sleep(seconds * self.ratio * 50)
            samples = int(SAMPLE_RATE * seconds)
            waveform = [0.01] * samples
        finally:
            with self._lock:
                self.concurrent -= 1
        end = time.time()
        self.calls.append((start, end, text))
        return [waveform], SAMPLE_RATE


def make_plugin(tmp_dir: Path, **gen_overrides) -> tuple[TtsPlugin, FakeModel]:
    overrides = {
        "model": {"require_gpu": False, "min_free_vram_mib": 0},
        "audio": {"output_dir": str(tmp_dir / "out")},
        "logging": {"jsonl_path": str(tmp_dir / "svc.jsonl"), "echo_stderr": False},
        "generation": gen_overrides or {},
    }
    config, base = load_config(None, base_dir=ROOT, overrides=overrides)
    logger = ServiceLogger(
        level="DEBUG",
        jsonl_path=config.jsonl_path(base),
        ring_size=200,
        echo_stderr=False,
    )
    plugin = TtsPlugin(config, base_dir=base, logger=logger)
    fake = FakeModel()
    # 绕过真实模型加载，直接注入假模型（并让能力查询与真实启动一致）
    plugin.engine.start = lambda warmup=False: _install_fake(plugin, fake, warmup=warmup)  # type: ignore[method-assign]
    return plugin, fake


def _install_fake(plugin: TtsPlugin, fake: FakeModel, warmup: bool = False) -> dict:
    plugin.engine._model = fake
    plugin.engine._torch = None
    plugin.engine._speakers = fake.get_supported_speakers()
    plugin.engine._languages = fake.get_supported_languages()
    plugin.engine._runtime_device = "fake:0"
    plugin.engine._load_seconds = 0.01
    # 与真实 engine.start() 保持一致的日志事件
    plugin.logger.info("model.loading", "加载模型 fake (dtype=float32, device=fake:0)")
    plugin.logger.info("model.ready", "模型就绪，耗时 0.0s", duration_s=0.01)
    return plugin.engine.status()


# ---------------------------------------------------------------- 用例
def test_lifecycle(tmp: Path) -> None:
    print("\n[1] 启动接口 / 配置文件接口")
    plugin, _ = make_plugin(tmp)
    check("未启动时 is_ready() 为 False", plugin.is_ready() is False)
    try:
        plugin.synthesize("你好")
        check("未启动时合成应抛 NotReadyError", False)
    except NotReadyError:
        check("未启动时合成抛 NotReadyError", True)

    desc = plugin.describe()
    check(
        "describe() 含四类接口 + 流式",
        {"config", "lifecycle", "io", "logging", "streaming"} <= set(desc["interfaces"]),
        str(sorted(desc["interfaces"])),
    )
    check("describe() 声明流式能力", desc["streaming"]["enabled"] is True)
    check(
        "运行前能力为空（诚实反映未加载）",
        desc["capabilities"]["speakers"] == [] and desc["capabilities"]["languages"] == [],
    )
    check("describe() 声明能力边界", desc["capabilities"]["supports_instruct"] is False
          and desc["capabilities"]["supports_voice_clone"] is False)
    check("describe() 报告并发模型", desc["concurrency"]["model"] == "single-worker-serial-queue")

    plugin.start()
    check("start() 后 is_ready() 为 True", plugin.is_ready() is True)
    desc2 = plugin.describe()
    check(
        "运行后 describe() 报告音色与语言",
        desc2["capabilities"]["speakers"] == SPEAKERS
        and desc2["capabilities"]["languages"] == LANGUAGES,
        f"speakers={desc2['capabilities']['speakers']}",
    )
    st = plugin.status()
    check("status() 有队列信息", st["queue_depth"] == 0 and st["queue_capacity"] == 8)
    plugin.start()  # 幂等
    check("start() 幂等", plugin.is_ready() is True)
    plugin.stop()
    check("stop() 后 is_ready() 为 False", plugin.is_ready() is False)
    plugin.stop()  # 幂等
    check("stop() 幂等", True)


def test_io_file(tmp: Path) -> None:
    print("\n[2] 输入输出接口：文本 → wav 文件")
    plugin, fake = make_plugin(tmp)
    plugin.start()
    try:
        path = plugin.synthesize("你好，我是本地服务。")
        p = Path(path)
        check("返回绝对路径", p.is_absolute())
        check("文件已落盘", p.is_file())
        check("文件非空", p.stat().st_size > 100)
        check("扩展名为 .wav", p.suffix == ".wav")
        check("只调用了一次生成", len(fake.calls) == 1)

        path2 = plugin.synthesize("第二句。")
        check("两次输出路径不冲突", Path(path2) != p and Path(path2).is_file())
    finally:
        plugin.stop()


def test_io_bytes(tmp: Path) -> None:
    print("\n[3] 输入输出接口：文本 → bytes（不落盘）")
    plugin, _ = make_plugin(tmp)
    plugin.start()
    try:
        before = set(os.listdir(tmp / "out")) if (tmp / "out").is_dir() else set()
        raw = plugin.synthesize_bytes("直接拿字节。")
        after = set(os.listdir(tmp / "out")) if (tmp / "out").is_dir() else set()
        check("返回 bytes", isinstance(raw, bytes))
        check("是合法 WAV 头", raw[:4] == b"RIFF" and raw[8:12] == b"WAVE")
        check("没有落盘", before == after)
    finally:
        plugin.stop()


def test_validation(tmp: Path) -> None:
    print("\n[4] 输入校验")
    plugin, _ = make_plugin(tmp, max_text_chars=20)
    plugin.start()
    try:
        for text, label in (("", "空文本"), ("   ", "纯空白")):
            try:
                plugin.synthesize(text)
                check(f"{label} 应被拒绝", False)
            except SynthesisError:
                check(f"{label} 被拒绝", True)
        try:
            plugin.synthesize("x" * 50)
            check("超长文本应被拒绝", False)
        except SynthesisError as exc:
            check("超长文本被拒绝", "过长" in str(exc))
        try:
            plugin.synthesize("你好", speaker="nonexistent")
            check("未知音色应被拒绝", False)
        except SynthesisError as exc:
            check("未知音色被拒绝", "未知音色" in str(exc))
        check("大小写不敏感（VIVIAN 可用）", plugin.synthesize("嗨", speaker="VIVIAN").endswith(".wav"))
    finally:
        plugin.stop()


def test_serial_queue(tmp: Path) -> None:
    print("\n[5] 串行队列：不并发 + 顺序执行")
    plugin, fake = make_plugin(tmp)
    plugin.config.queue.job_timeout_s = 0.0
    plugin.start()
    try:
        handles = [plugin.submit(f"句子{i}，稍微长一点点。") for i in range(4)]
        records = [h.wait(120) for h in handles]
        check("4 个作业全部完成", all(r.state is JobState.DONE for r in records))
        check("同一时刻只有 1 个在跑", fake.max_concurrent == 1, f"max_concurrent={fake.max_concurrent}")
        order = [text for _, _, text in fake.calls]
        check("按提交顺序执行", order == sorted(order, key=lambda t: int(t[2])) or order == [f"句子{i}，稍微长一点点。" for i in range(4)], str(order))
        check("作业 id 唯一", len({r.job_id for r in records}) == 4)
    finally:
        plugin.stop()


def test_overload(tmp: Path) -> None:
    print("\n[6] 过载快速失败（BusyError）")
    plugin, _ = make_plugin(tmp)
    plugin.config.queue.max_depth = 2
    plugin.start()
    try:
        accepted = 0
        busy = 0
        for i in range(12):
            try:
                plugin.submit(f"排队测试第{i}句，需要一点时间。")
                accepted += 1
            except BusyError as exc:
                busy += 1
                if busy == 1:
                    check("BusyError 带队列信息", exc.queued > 0 and exc.max_depth == 2)
        check("有请求被快速拒绝", busy > 0, f"accepted={accepted} busy={busy}")
        check("接受数不超过队列上限", accepted <= 2 + 1, f"accepted={accepted}")
        st = plugin.status()
        check("status() 记录被拒次数", st["counters"]["rejected_busy"] >= 1)
    finally:
        plugin.stop(drain=True, timeout=120)


def test_failure(tmp: Path) -> None:
    print("\n[7] 生成失败路径")
    plugin, _ = make_plugin(tmp)
    plugin.engine.start = lambda warmup=False: _install_fake(plugin, FakeModel(fail_on="炸"))  # type: ignore[method-assign]
    plugin.start()
    try:
        handle = plugin.submit("这句话会炸掉。")
        try:
            handle.wait(60)
            check("失败作业应抛异常", False)
        except SynthesisError as exc:
            check("失败作业抛 SynthesisError", "模拟生成失败" in str(exc))
        rec = plugin.job(handle.job_id)
        check("作业状态为 failed", rec is not None and rec.state is JobState.FAILED)
        check(
            "错误类型为服务层 SynthesisError",
            rec is not None and rec.error_type == "SynthesisError",
            f"error_type={rec.error_type if rec else None}",
        )
        check(
            "错误消息保留底层异常类型（便于排查）",
            rec is not None and "RuntimeError" in (rec.error or ""),
            f"error={rec.error if rec else None}",
        )
        check("失败后服务仍可用", True)
        path = plugin.synthesize("正常句子。")
        check("失败不影响后续作业", Path(path).is_file())
        check("status() 统计失败数", plugin.status()["counters"]["failed"] >= 1)
    finally:
        plugin.stop()


def test_cancel(tmp: Path) -> None:
    print("\n[8] 取消排队作业")
    plugin, _ = make_plugin(tmp)
    plugin.start()
    try:
        first = plugin.submit("第一句，占住 worker，写得长一些。")
        second = plugin.submit("第二句，应该被取消。")
        check("取消排队中的作业返回 True", plugin.cancel(second.job_id) is True)
        rec2 = plugin.job(second.job_id)
        check("被取消作业状态正确", rec2 is not None and rec2.state is JobState.CANCELLED)
        check("取消不存在的作业返回 False", plugin.cancel("nope") is False)
        first.wait(120)
        check("前面的作业不受影响", plugin.job(first.job_id).state is JobState.DONE)
    finally:
        plugin.stop()


def test_logging(tmp: Path) -> None:
    print("\n[9] 日志接口")
    collected: list[str] = []
    plugin, _ = make_plugin(tmp)
    plugin.set_log_sink(lambda rec: collected.append(rec.event))
    plugin.start()
    try:
        plugin.synthesize("打日志用。")
    finally:
        plugin.stop()

    check("sink 收到回调", len(collected) > 0, str(collected[:3]))
    check("含 job.queued 事件", "job.queued" in collected)
    check("含 job.done 事件", "job.done" in collected)
    check("含 model.ready 事件", "model.ready" in collected)

    logs = plugin.logs(50)
    check("logs() 可取回记录", len(logs) > 0)
    check("日志含 job_id 字段", any(e.get("job_id") for e in logs))
    check("日志不含全文（只有长度与前缀）", all("text" not in e for e in logs))
    stats = plugin.log_stats()
    check("log_stats() 有计数", stats["buffered"] > 0 and stats["by_level"].get("INFO", 0) > 0)
    jsonl = tmp / "svc.jsonl"
    check("JSONL 已落盘", jsonl.is_file() and jsonl.stat().st_size > 0)
    first_line = jsonl.read_text(encoding="utf-8").splitlines()[0]
    check("JSONL 每行是合法 JSON", first_line.startswith("{") and first_line.endswith("}"))


def test_empty_text_and_stop_drain(tmp: Path) -> None:
    print("\n[10] 停止语义")
    plugin, _ = make_plugin(tmp)
    plugin.start()
    handles = [plugin.submit(f"停止测试第{i}句。") for i in range(3)]
    plugin.stop(drain=True, timeout=120)
    states = [plugin.job(h.job_id).state for h in handles]
    check("drain=True 让队列跑完", all(s is JobState.DONE for s in states), str(states))
    try:
        plugin.synthesize("停止后不应还能提交。")
        check("停止后拒绝新请求", False)
    except NotReadyError:
        check("停止后拒绝新请求", True)


def main() -> int:
    tmp = ROOT / "cache" / "selftest"
    if tmp.exists():
        for root, _, files in os.walk(tmp, topdown=False):
            for f in files:
                Path(root, f).unlink(missing_ok=True)
    tmp.mkdir(parents=True, exist_ok=True)

    print("=" * 72)
    print("TTS 服务接口自测（假模型，不占用显存）")
    print(f"ROOT = {ROOT}")
    print("=" * 72)

    for fn in (
        test_lifecycle,
        test_io_file,
        test_io_bytes,
        test_validation,
        test_serial_queue,
        test_overload,
        test_failure,
        test_cancel,
        test_logging,
        test_empty_text_and_stop_drain,
    ):
        try:
            fn(tmp)
        except Exception as exc:  # noqa: BLE001
            import traceback

            FAIL.append(fn.__name__)
            print(f"  FAIL  {fn.__name__} 异常: {type(exc).__name__}: {exc}")
            traceback.print_exc()

    print("\n" + "=" * 72)
    print(f"通过 {len(PASS)} 项，失败 {len(FAIL)} 项")
    if FAIL:
        print("失败项:")
        for name in FAIL:
            print(f"  - {name}")
    print("=" * 72)
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
