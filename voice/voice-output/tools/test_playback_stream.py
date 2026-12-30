"""流式播放自测：FakeStream 注入，不发声、不碰 sounddevice、不需要 GPU。

覆盖：懒开流 / 设备信息记录 / 缓冲与已播计量 / 回调内容 / 欠载计数 /
暂停恢复 / 清缓冲 / 采样率校验 / 音量增益限幅 / drain / close 语义 /
write_chunk 鸭子类型 / 包级导出。

    .venv\\Scripts\\python.exe tools\\test_playback_stream.py

真设备用例（会真实出声，短促音）由环境变量门控::

    set RUN_PLAYBACK_TESTS=1 && .venv\\Scripts\\python.exe tools\\test_playback_stream.py
"""
from __future__ import annotations

import os
import sys
import time
from types import SimpleNamespace
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

os.environ.setdefault("TMP", str(ROOT / "cache" / "tmp"))
os.environ.setdefault("TEMP", str(ROOT / "cache" / "tmp"))

import numpy as np  # noqa: E402

import tts_service  # noqa: E402
from tts_service import PlaybackError, StreamPlayer  # noqa: E402
from tts_service.playback import default_output_device, list_output_devices  # noqa: E402

PASS: list[str] = []
FAIL: list[str] = []
RATE = 24000


def check(name: str, condition: bool, detail: str = "") -> None:
    (PASS if condition else FAIL).append(name)
    print(f"  {'PASS' if condition else 'FAIL'}  {name}{('  <- ' + detail) if detail and not condition else ''}")


class FakeStream:
    """假播放流：记录生命周期，回调由测试手动驱动。"""

    def __init__(self) -> None:
        self.started = False
        self.stopped = False
        self.closed = False
        self.callback = None

    def start(self) -> None:
        self.started = True

    def stop(self) -> None:
        self.stopped = True

    def close(self) -> None:
        self.closed = True


def make_factory(specs: list, duration_hint: str = ""):
    """返回 (stream, device_info) 的假工厂；specs 记录每次打开的参数。"""

    def factory(sample_rate, channels, blocksize, latency, device, callback):
        stream = FakeStream()
        stream.callback = callback
        stream.spec = (sample_rate, channels, blocksize, latency, device)
        specs.append(stream)
        info = {"index": None, "name": "fake-output", "hostapi": "fake", "max_out_channels": 1}
        return stream, info

    return factory


def make_player(specs: list, **kw) -> StreamPlayer:
    kw.setdefault("sample_rate", RATE)
    kw.setdefault("stream_factory", make_factory(specs))
    return StreamPlayer(**kw)


def consume(stream: FakeStream, frames: int = 240) -> np.ndarray:
    out = np.zeros((frames, 1), dtype=np.float32)
    stream.callback(out, frames, None, None)
    return out


def tone(seconds: float, amp: float = 0.5) -> np.ndarray:
    t = np.linspace(0.0, seconds, int(RATE * seconds), endpoint=False)
    return (np.sin(2.0 * np.pi * 440.0 * t) * amp).astype(np.float32)


# ------------------------------------------------------------------ 测试


def test_lazy_open_and_device_info() -> None:
    print("\n[1] 懒开流与设备信息")
    specs: list = []
    player = make_player(specs)
    check("构造不开流", not specs and not player.is_open)
    player.write(tone(0.05))
    check("首次 write 打开流", player.is_open and len(specs) == 1)
    check("流参数正确（24000Hz/单声道/默认设备）", specs[0].spec == (RATE, 1, 0, "high", None), str(specs[0].spec))
    check("流已启动", specs[0].started)
    check("device_info 来自工厂", player.device_info is not None and player.device_info["name"] == "fake-output")
    player.close(drain=False)


def test_buffer_accounting() -> None:
    print("\n[2] 缓冲与已播计量")
    specs: list = []
    player = make_player(specs)
    try:
        player.write(tone(0.5))  # 12000 帧
        check("buffered_seconds 正确", abs(player.buffered_seconds - 0.5) < 1e-6, f"{player.buffered_seconds}")
        check("未播放时 played_seconds 为 0", player.played_seconds == 0.0)
        consume(specs[0], 2400)  # 0.1s
        check("消费后缓冲减少", abs(player.buffered_seconds - 0.4) < 1e-6, f"{player.buffered_seconds}")
        check("已播时长正确", abs(player.played_seconds - 0.1) < 1e-6, f"{player.played_seconds}")
    finally:
        player.close(drain=False)


def test_callback_content() -> None:
    print("\n[3] 回调消费内容正确")
    specs: list = []
    player = make_player(specs)
    try:
        wave = tone(0.05, amp=0.5)
        player.write(wave)
        n = wave.size
        out = consume(specs[0], n)
        check("整块一次消费完", player.buffered_seconds == 0.0)
        check("输出内容与写入一致", np.allclose(out[:, 0], wave, atol=1e-6))
    finally:
        player.close(drain=False)


def test_underrun_counting() -> None:
    print("\n[4] 欠载计数")
    specs: list = []
    player = make_player(specs)
    try:
        player.write(tone(0.01))
        consume(specs[0], 240)
        base = player.underruns
        out = consume(specs[0], 240)  # 缓冲已空
        check("欠载时输出静音", not out.any())
        check("欠载计数增加", player.underruns == base + 1, f"{player.underruns}")
    finally:
        player.close(drain=False)


def test_pause_resume() -> None:
    print("\n[5] 暂停与恢复")
    specs: list = []
    player = make_player(specs)
    try:
        player.write(tone(0.1))
        player.pause()
        out = consume(specs[0], 480)
        check("暂停时输出静音", not out.any())
        check("暂停不清缓冲", abs(player.buffered_seconds - 0.1) < 1e-6)
        check("暂停不计欠载", player.underruns == 0)
        player.resume()
        consume(specs[0], 240)
        check("恢复后继续消费", abs(player.buffered_seconds - 0.09) < 1e-6)
    finally:
        player.close(drain=False)


def test_stop_clears() -> None:
    print("\n[6] 清缓冲")
    specs: list = []
    player = make_player(specs)
    try:
        player.write(tone(0.2))
        player.stop()
        check("stop 后缓冲为 0", player.buffered_seconds == 0.0)
        out = consume(specs[0], 240)
        check("stop 后回调输出静音", not out.any())
        check("流仍打开可继续写", player.is_open)
        player.write(tone(0.05))
        check("stop 后仍可写入", abs(player.buffered_seconds - 0.05) < 1e-6)
    finally:
        player.close(drain=False)


def test_sample_rate_rules() -> None:
    print("\n[7] 采样率校验")
    specs: list = []
    player = make_player(specs, sample_rate=None)
    try:
        try:
            player.write(tone(0.02))
            check("未指定采样率被拒绝", False)
        except PlaybackError:
            check("未指定采样率被拒绝", True)
        player.write(tone(0.02), sample_rate=RATE)
        try:
            player.write(tone(0.02), sample_rate=16000)
            check("中途换采样率被拒绝", False)
        except PlaybackError:
            check("中途换采样率被拒绝", True)
    finally:
        player.close(drain=False)


def test_volume_gain_and_clip() -> None:
    print("\n[8] 音量增益与限幅")
    specs: list = []
    player = make_player(specs)
    try:
        wave = tone(0.05, amp=0.5)
        player.write(wave, volume=0.5)
        out = consume(specs[0], wave.size)
        check("减半增益正确", np.allclose(out[:, 0], wave * 0.5, atol=1e-6))
        player.write(tone(0.05, amp=0.5), volume=4.0)
        out2 = consume(specs[0], wave.size)
        check("增益后限幅在 ±1.0", np.all(np.abs(out2[:, 0]) <= 1.0) and out2[:, 0].max() >= 0.99)
    finally:
        player.close(drain=False)


def test_drain() -> None:
    print("\n[9] drain 语义")
    specs: list = []
    player = make_player(specs)
    try:
        player.write(tone(0.1))
        check("有缓冲时 drain 超时返回 False", player.drain(timeout=0.05) is False)
        total = int(RATE * 0.1)
        consumed = 0
        while consumed < total:
            consume(specs[0], 240)
            consumed += 240
        check("播完后 drain 立即 True", player.drain(timeout=0.1) is True)
    finally:
        player.close(drain=False)


def test_write_chunk_adapter() -> None:
    print("\n[10] write_chunk 鸭子类型")
    specs: list = []
    player = make_player(specs)
    try:
        chunk = SimpleNamespace(waveform=tone(0.02), sample_rate=RATE, index=0)
        player.write_chunk(chunk)
        check("AudioChunk 形状对象可写", abs(player.buffered_seconds - 0.02) < 1e-6)
    finally:
        player.close(drain=False)


def test_close_semantics() -> None:
    print("\n[11] close 语义")
    specs: list = []
    player = make_player(specs)
    player.write(tone(0.02))
    player.close(drain=False)
    check("close 关闭并停止流", specs[0].stopped and specs[0].closed)
    try:
        player.write(tone(0.02))
        check("close 后 write 抛 PlaybackError", False)
    except PlaybackError:
        check("close 后 write 抛 PlaybackError", True)
    player.close()  # 幂等
    check("close 可重复调用", True)
    specs2: list = []
    player2 = make_player(specs2)
    player2.close(drain=True)  # 空缓冲直接关
    check("空缓冲 drain close 正常", not specs2)  # 从未开流


def test_exports() -> None:
    print("\n[12] 包级导出")
    check("StreamPlayer 已导出", tts_service.StreamPlayer is StreamPlayer)
    check("list_output_devices 已导出", callable(tts_service.list_output_devices))
    check("default_output_device 已导出", callable(tts_service.default_output_device))


def test_real_device() -> None:
    """真设备冒烟：短促音 + 分块间隙。RUN_PLAYBACK_TESTS=1 才跑。"""
    if os.environ.get("RUN_PLAYBACK_TESTS") != "1":
        print("\n[13] 真设备冒烟：跳过（设 RUN_PLAYBACK_TESTS=1 开启）")
        return
    print("\n[13] 真设备冒烟（0.5s 短音，会真实出声）")
    try:
        default_info = default_output_device()
    except PlaybackError as exc:
        check("真设备检测", False, str(exc))
        return
    check("检测到系统默认输出设备", default_info is not None and bool(default_info.get("name")), str(default_info))
    devs = list_output_devices()
    check("输出设备清单非空", len(devs) >= 1)

    player = StreamPlayer(sample_rate=RATE, volume=0.3)
    try:
        player.write(tone(0.3), RATE)
        time.sleep(0.25)  # 故意留出间隙 → 允许欠载
        player.write(tone(0.3), RATE)
        done = player.drain(timeout=5.0)
        check("全部播放完毕", done and player.buffered_seconds == 0.0)
        check("已播时长符合预期", abs(player.played_seconds - 0.6) < 0.1, f"{player.played_seconds:.3f}s")
        info = player.device_info or {}
        check("实际设备信息已记录", bool(info.get("name")), str(info))
        print(f"    设备: {info.get('name')} / 欠载 {player.underruns} 次 / 已播 {player.played_seconds:.2f}s")
    finally:
        player.close(drain=False)


def main() -> int:
    print("=" * 72)
    print("TTS 流式播放自测（假流，不发声、不占显存）")
    print(f"ROOT = {ROOT}")
    print("=" * 72)

    for fn in (
        test_lazy_open_and_device_info,
        test_buffer_accounting,
        test_callback_content,
        test_underrun_counting,
        test_pause_resume,
        test_stop_clears,
        test_sample_rate_rules,
        test_volume_gain_and_clip,
        test_drain,
        test_write_chunk_adapter,
        test_close_semantics,
        test_exports,
        test_real_device,
    ):
        try:
            fn()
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
