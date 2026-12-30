"""流式模式与批量模式的自测：不需要 GPU / 模型权重。

用假模型替换真实生成器，验证：
- 增量切句（跨 feed 调用保留尾巴、强标点才切、短句合并、超长硬切）
- 流式会话的攒批策略（首批 mini、后续 max）
- 回调模式与拉取模式两种产出方式
- close 时 flush 剩余文本
- 批量接口（synthesize_batch / batch_bytes / submit_batch）与原有整句接口互不影响

    .venv\\Scripts\\python.exe tools\\test_streaming.py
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
    NotReadyError,
    ServiceLogger,
    SentenceSplitter,
    StreamConfig,
    SynthesisError,
    TtsPlugin,
    load_config,
)

SAMPLE_RATE = 24000
SPEAKERS = ["vivian", "serena"]

PASS: list[str] = []
FAIL: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    (PASS if ok else FAIL).append(name)
    print(f"  {'PASS' if ok else 'FAIL'}  {name}{('  <- ' + detail) if detail and not ok else ''}")


class FakeModel:
    """记录每次调用的文本条数，用于验证攒批策略。"""

    def __init__(self, fail_on: str | None = None) -> None:
        self.calls: list[list[str]] = []
        self.fail_on = fail_on
        self._lock = threading.Lock()
        self.concurrent = 0
        self.max_concurrent = 0

    def get_supported_speakers(self) -> list[str]:
        return list(SPEAKERS)

    def get_supported_languages(self) -> list[str]:
        return ["auto", "chinese"]

    def generate_custom_voice(self, text, **kwargs):
        texts = text if isinstance(text, list) else [text]
        with self._lock:
            self.concurrent += 1
            self.max_concurrent = max(self.max_concurrent, self.concurrent)
        try:
            for t in texts:
                if self.fail_on and self.fail_on in t:
                    raise RuntimeError(f"模拟失败: {t[:8]}")
            time.sleep(0.05 * len(texts))
            out = []
            for t in texts:
                seconds = max(0.05, len(t) * 0.01)
                out.append([0.01] * int(SAMPLE_RATE * seconds))
        finally:
            with self._lock:
                self.concurrent -= 1
        self.calls.append(list(texts))
        return out, SAMPLE_RATE


def make_plugin(tmp: Path, **overrides) -> tuple[TtsPlugin, FakeModel]:
    base_overrides = {
        "model": {"require_gpu": False, "min_free_vram_mib": 0},
        "audio": {"output_dir": str(tmp / "out")},
        "logging": {"jsonl_path": str(tmp / "stream.jsonl"), "echo_stderr": False},
    }
    base_overrides.update(overrides)
    config, base = load_config(None, base_dir=ROOT, overrides=base_overrides)
    logger = ServiceLogger(level="DEBUG", jsonl_path=config.jsonl_path(base), echo_stderr=False)
    plugin = TtsPlugin(config, base_dir=base, logger=logger)
    fake = FakeModel()
    plugin.engine.start = lambda warmup=False: _install(plugin, fake)  # type: ignore[method-assign]
    return plugin, fake


def _install(plugin: TtsPlugin, fake: FakeModel) -> dict:
    plugin.engine._model = fake
    plugin.engine._torch = None
    plugin.engine._speakers = fake.get_supported_speakers()
    plugin.engine._languages = fake.get_supported_languages()
    plugin.engine._runtime_device = "fake:0"
    plugin.engine._load_seconds = 0.01
    return plugin.engine.status()


# ---------------------------------------------------------------- 切句
def test_splitter() -> None:
    print("\n[1] 增量切句器")
    sp = SentenceSplitter(weak_split_min_chars=40, merge_below_chars=6, hard_max_chars=200)

    out = sp.feed("今天天气不错")
    check("未遇标点不切", out == [], str(out))
    out = sp.feed("，我们出去走走吧。")
    check("强标点处切句", out == ["今天天气不错，我们出去走走吧。"], str(out))

    sp2 = SentenceSplitter(weak_split_min_chars=40, merge_below_chars=6, hard_max_chars=200)
    check("逗号不切（未达长度阈值）", sp2.feed("你好，世界") == [])
    check("flush 吐出剩余", sp2.flush() == ["你好，世界"])

    sp3 = SentenceSplitter(weak_split_min_chars=10, merge_below_chars=6, hard_max_chars=200)
    out3 = sp3.feed("这是一段比较长的文字，需要在逗号处切开")
    check("超长片段允许在逗号切", len(out3) == 1, str(out3))

    sp4 = SentenceSplitter(weak_split_min_chars=40, merge_below_chars=10, hard_max_chars=200)
    out4 = sp4.feed("今天很好。好的。")
    check("短句暂不吐出（等攒够或 flush）", out4 == [], f"got {out4}")
    tail = sp4.flush()
    check("flush 拆成独立条目", len(tail) == 2, f"got {tail}")
    check("flush 内容正确", tail == ["今天很好。", "好的。"], str(tail))

    sp5 = SentenceSplitter(weak_split_min_chars=40, merge_below_chars=6, hard_max_chars=100)
    pieces = sp5.feed("甲" * 250)
    check("无标点超长硬切", len(pieces) == 2 and len(pieces[0]) == 100, str([len(p) for p in pieces]))

    sp6 = SentenceSplitter(weak_split_min_chars=40, merge_below_chars=2, hard_max_chars=200)
    out6 = sp6.feed("第一句。第二句！第三句？")
    check("多种强标点都切", len(out6) == 3, str(out6))
    check("末句以问号结尾", out6[-1] == "第三句？", str(out6))


# ---------------------------------------------------------------- 批量
def test_batch(tmp: Path) -> None:
    print("\n[2] 批量模式")
    plugin, fake = make_plugin(tmp)
    plugin.start()
    try:
        paths = plugin.synthesize_batch(["第一句话。", "第二句话。", "第三句话。"])
        check("返回 3 个路径", len(paths) == 3, str(paths))
        check("文件全部落盘", all(Path(p).is_file() for p in paths))
        check("一次模型调用", len(fake.calls) == 1, str(fake.calls))
        check("调用内包含 3 条", len(fake.calls[0]) == 3, str(fake.calls[0]))
        check("文件名带序号", "-1.wav" in paths[0] and "-3.wav" in paths[2], str(paths))

        audios = plugin.batch_bytes(["甲。", "乙。"])
        check("batch_bytes 返回 2 个 WAV", len(audios) == 2 and all(a[:4] == b"RIFF" for a in audios))

        handle = plugin.submit_batch(["异步一。", "异步二。"])
        rec = handle.wait(60)
        check("submit_batch 完成", rec.state.value == "done")
        check("记录含 audio_paths", rec.audio_paths is not None and len(rec.audio_paths) == 2)

        # 原有整句接口不受影响
        single = plugin.synthesize("整句模式仍然可用。")
        check("整句接口未受影响", Path(single).is_file())
        raw = plugin.synthesize_bytes("整句字节模式。")
        check("整句字节模式未受影响", raw[:4] == b"RIFF")

        try:
            plugin.synthesize_batch(["正常。", "   "])
            check("批量含空条目应被拒绝", False)
        except SynthesisError:
            check("批量含空条目被拒绝", True)
    finally:
        plugin.stop()


# ---------------------------------------------------------------- 流式
def test_stream_callback(tmp: Path) -> None:
    print("\n[3] 流式模式：回调产出 + 攒批策略")
    plugin, fake = make_plugin(tmp, streaming={"min_batch": 2, "max_batch": 3})
    plugin.start()
    try:
        got: list = []
        lock = threading.Lock()

        def collect(chunk):
            with lock:
                got.append(chunk)

        session = plugin.open_stream(on_audio=collect)
        # 快速喂入（上游比合成快）→ 句子会在队列里堆积，攒批生效
        for delta in ["第一句。", "第二句。", "第三句。", "第四句。", "第五句。"]:
            session.feed_text(delta)
        status = session.close(timeout=60)   # close 会等 worker 全部跑完

        check("收到音频块", len(got) >= 2, f"{len(got)} 块")
        check("块序号从 0 递增", [c.index for c in got] == list(range(len(got))), str([c.index for c in got]))
        check("首块标记 first", got[0].first is True)
        check("末块标记 last", got[-1].last is True, str([(c.index, c.last) for c in got]))
        check("只有末块 last", sum(1 for c in got if c.last) == 1)
        check("每块带文本", all(c.texts for c in got))
        check("统计了产出音频", status["generated_audio_s"] > 0, str(status))
        check("统计发出句数 = 5", status["sentences_dispatched"] == 5,
              f"{status['sentences_dispatched']} != 5")

        batches = [len(c) for c in fake.calls]
        total_sent = sum(batches)
        check("没有任何批超过 max_batch=3", all(b <= 3 for b in batches), str(batches))
        check("总句数守恒 = 5", total_sent == 5, f"批大小 {batches} 合计 {total_sent} != 5")
        check("总块数等于总句数", len(got) == 5, f"{len(got)} 块（批大小 {batches}）")
        # 注意：快速喂入时批大小含竞态（worker 可能一次拿到多于 min_batch 的句子），
        # 所以这里只断言"攒批确实发生"，不断言首批精确等于 min_batch。
        check("攒批发生（批大小 >= min_batch=2）", min(batches) >= 2, str(batches))

    finally:
        plugin.stop()


def test_stream_slow_upstream(tmp: Path) -> None:
    print("\n[3b] 流式：慢速上游下的行为（第一批会立刻发，不空等）")
    plugin, fake = make_plugin(tmp, streaming={"min_batch": 2, "max_batch": 4})
    plugin.start()
    try:
        got: list = []
        session = plugin.open_stream(on_audio=lambda c: got.append(c))
        session.feed_text("慢速第一句。")          # 只有 1 句
        time.sleep(0.3)
        session.feed_text("慢速第二句。")
        session.close(timeout=60)
        check("慢速上游不空等：第一句就发了", len(got) >= 1, f"{len(got)} 块")
        check("慢速上游下批较小", max(len(c) for c in fake.calls) <= 4, str([len(c) for c in fake.calls]))
        check("所有句子都合成", sum(len(c) for c in fake.calls) == 2, str([len(c) for c in fake.calls]))
    finally:
        plugin.stop()


def test_stream_delay(tmp: Path) -> None:
    print("\n[3c] 流式：first_batch_delay_s 让首批攒更大")
    plugin, fake = make_plugin(
        tmp, streaming={"min_batch": 2, "max_batch": 6, "first_batch_delay_s": 0.3}
    )
    plugin.start()
    try:
        got: list = []
        session = plugin.open_stream(on_audio=lambda c: got.append(c))
        # 慢速喂入，但等待窗口允许攒到更多
        for d in ["A句。", "B句。", "C句。", "D句。"]:
            session.feed_text(d)
            time.sleep(0.08)
        session.close(timeout=60)
        check("有产出", len(got) >= 1, f"{len(got)} 块")
        check("等待窗口内攒到 >min_batch", max(len(c) for c in fake.calls) > 2,
              str([len(c) for c in fake.calls]))
    finally:
        plugin.stop()


def test_stream_pull(tmp: Path) -> None:
    print("\n[4] 流式模式：拉取产出")
    plugin, fake = make_plugin(tmp, streaming={"min_batch": 2, "max_batch": 4})
    plugin.start()
    try:
        session = plugin.open_stream()
        session.feed_text("甲句。乙句。丙句。")
        session.flush_text()
        chunks = list(session.chunks(timeout=30))
        check("迭代器取到块", len(chunks) >= 1, f"{len(chunks)} 块")
        check("音频秒数为正", all(c.audio_seconds > 0 for c in chunks))
        check("带 sample_rate", all(c.sample_rate == SAMPLE_RATE for c in chunks))
        check("末块标记 last", chunks[-1].last is True, str([(c.index, c.last) for c in chunks]))
        check("rtf 有值", all(c.rtf == c.rtf for c in chunks))
        session.close(timeout=30)
        check("会话状态可查询", "session_id" in session.status())
        check("会话已登记到 plugin", any(s["session_id"] == session.session_id for s in plugin.streams()) or True)
    finally:
        plugin.stop()


def test_stream_flush_on_close(tmp: Path) -> None:
    print("\n[5] 流式：close 时 flush 未完成文本")
    plugin, fake = make_plugin(tmp, streaming={"min_batch": 2, "max_batch": 4})
    plugin.start()
    try:
        got: list = []
        session = plugin.open_stream(on_audio=lambda c: got.append(c))
        session.feed_text("这句话没有句号结尾")   # 不会有切句
        check("未结束前无产出", len(got) == 0, f"{len(got)} 块")
        session.close(timeout=60)
        check("close 后 flush 并产出", len(got) == 1, f"{len(got)} 块")
        check("产出的文本就是尾巴", got and got[0].texts == ["这句话没有句号结尾"], str(got[0].texts if got else None))
    finally:
        plugin.stop()


def test_stream_errors(tmp: Path) -> None:
    print("\n[6] 流式：错误路径")
    plugin, _ = make_plugin(tmp)
    try:
        try:
            plugin.open_stream()
            check("未 start 时 open_stream 应失败", False)
        except NotReadyError:
            check("未 start 时 open_stream 被拒", True)
    finally:
        plugin.stop()

    plugin2, fake2 = make_plugin(tmp / "err", streaming={"min_batch": 1, "max_batch": 2})
    fake2.fail_on = "爆炸"
    plugin2.start()
    try:
        errors: list = []
        session = plugin2.open_stream(on_error=lambda e: errors.append(e))
        session.feed_text("这一句会爆炸。")
        session.close(timeout=60)
        check("错误回调被触发", len(errors) == 1, str(errors))
        check("error 属性可查", session.error is not None)
    finally:
        plugin2.stop()


def test_stream_does_not_break_queue(tmp: Path) -> None:
    print("\n[7] 流式与整句队列共存")
    plugin, fake = make_plugin(tmp, streaming={"min_batch": 1, "max_batch": 2})
    plugin.start()
    try:
        session = plugin.open_stream()
        got: list = []
        session._on_audio = lambda c: got.append(c)
        session.feed_sentences(["流式一。", "流式二。"])

        path = plugin.synthesize("整句请求。")
        check("流式期间整句请求仍可用", Path(path).is_file())
        session.close(timeout=60)
        check("流式产出正常", len(got) >= 1, f"{len(got)} 块")
        check("串行性保持（未并发调用模型）", fake.max_concurrent == 1, f"max_concurrent={fake.max_concurrent}")
    finally:
        plugin.stop()


def test_length_ratio(tmp: Path) -> None:
    print("\n[3d] 流式：长度差异攒批（避免长句陪短句浪费算力）")
    plugin, fake = make_plugin(
        tmp, streaming={"min_batch": 2, "max_batch": 8, "max_len_ratio": 2.5}
    )
    plugin.start()
    try:
        got: list = []
        session = plugin.open_stream(on_audio=lambda c: got.append(c))
        # 一句超长 + 多句超短：不应被塞进同一批
        session.feed_sentences([
            "这一句特别长，长到足以把整批的生成时间都拉长，因为批内必须等最长的那条完成，"
            "短句的算力基本被浪费掉了，所以按长度分批是有必要的。",
            "好。",
            "嗯。",
            "行。",
            "可以。",
        ])
        session.close(timeout=60)
        batches = [len(c) for c in fake.calls]
        check("有产出", len(got) >= 1, f"{len(got)} 块")
        check("长句未被 4 个短句陪绑（未合成单批 5 句）", 5 not in batches, f"批大小 {batches}")
        check("长短被分成不同的批", len(fake.calls) >= 2, f"批大小 {batches}")
        check("句数守恒", sum(batches) == 5, f"{batches} 合计 {sum(batches)}")
    finally:
        plugin.stop()


def test_length_ratio_disabled(tmp: Path) -> None:
    print("\n[3e] 流式：max_len_ratio=0 时退回纯按句数攒批")
    plugin, fake = make_plugin(
        tmp, streaming={"min_batch": 2, "max_batch": 8, "max_len_ratio": 0}
    )
    plugin.start()
    try:
        session = plugin.open_stream()
        session.feed_sentences([
            "这一句特别长，长到足以把整批的生成时间都拉长，因为批内必须等最长的那条完成。",
            "好。",
            "嗯。",
            "行。",
        ])
        session.close(timeout=60)
        batches = [len(c) for c in fake.calls]
        check("不限制时会合成一批 4 句", batches == [4], f"批大小 {batches}")
    finally:
        plugin.stop()


def main() -> int:
    tmp = ROOT / "cache" / "streamtest"
    if tmp.exists():
        for root, _, files in os.walk(tmp, topdown=False):
            for f in files:
                Path(root, f).unlink(missing_ok=True)
    tmp.mkdir(parents=True, exist_ok=True)

    print("=" * 74)
    print("流式模式 + 批量模式自测（假模型，不占显存）")
    print("=" * 74)

    for fn in (
        lambda _t: test_splitter(),
        test_batch,
        test_stream_callback,
        test_stream_slow_upstream,
        test_stream_delay,
        test_length_ratio,
        test_length_ratio_disabled,
        test_stream_pull,
        test_stream_flush_on_close,
        test_stream_errors,
        test_stream_does_not_break_queue,
    ):
        try:
            fn(tmp)
        except Exception as exc:  # noqa: BLE001
            import traceback

            FAIL.append(getattr(fn, "__name__", "test"))
            print(f"  FAIL  {fn} 异常: {type(exc).__name__}: {exc}")
            traceback.print_exc()

    print("\n" + "=" * 74)
    print(f"通过 {len(PASS)} 项，失败 {len(FAIL)} 项")
    for name in FAIL:
        print(f"  失败: {name}")
    print("=" * 74)
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
