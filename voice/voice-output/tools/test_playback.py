"""播放器自测：FakeSink 注入，不发声、不需要 GPU / 模型权重。

覆盖：wav 头解析 / 音量增益与限幅 / 播放与等待语义 / 停止 / 抢占 /
is_playing 状态 / 关闭语义 / 模块级便捷接口 / 包级导出。

    .venv\\Scripts\\python.exe tools\\test_playback.py

真设备用例（会真实出声，0.3s 静音样本）由环境变量门控::

    set RUN_PLAYBACK_TESTS=1 && .venv\\Scripts\\python.exe tools\\test_playback.py
"""
from __future__ import annotations

import io
import os
import sys
import threading
import time
import wave
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

os.environ.setdefault("TMP", str(ROOT / "cache" / "tmp"))
os.environ.setdefault("TEMP", str(ROOT / "cache" / "tmp"))

import numpy as np  # noqa: E402

import tts_service  # noqa: E402
from tts_service import PlaybackError, WavPlayer, play_file  # noqa: E402
from tts_service.playback import WinsoundSink, apply_volume, read_wav_info  # noqa: E402

PASS: list[str] = []
FAIL: list[str] = []


def check(name: str, condition: bool, detail: str = "") -> None:
    (PASS if condition else FAIL).append(name)
    print(f"  {'PASS' if condition else 'FAIL'}  {name}{('  <- ' + detail) if detail and not condition else ''}")


class FakeSink:
    """假播放设备：记录 start 的数据，返回可配置的时长，不发出任何声音。"""

    name = "fake"

    def __init__(self, duration: float = 0.05) -> None:
        self.duration = duration
        self.started: list[bytes] = []
        self.stop_calls = 0

    def start(self, data: bytes) -> float:
        self.started.append(data)
        return self.duration

    def stop(self) -> None:
        self.stop_calls += 1


class BoomSink:
    """故障设备：start 必炸，验证 worker 线程的存活能力。"""

    name = "boom"

    def __init__(self) -> None:
        self.calls = 0

    def start(self, data: bytes) -> float:
        self.calls += 1
        raise RuntimeError("模拟设备故障")

    def stop(self) -> None:
        pass


def make_wav(
    seconds: float = 0.05,
    rate: int = 24000,
    amp: float = 0.5,
    sampwidth: int = 2,
    channels: int = 1,
) -> bytes:
    """生成一段正弦 wav 字节；amp=0 时为静音。"""
    t = np.linspace(0.0, seconds, max(1, int(rate * seconds)), endpoint=False)
    x = (np.sin(2.0 * np.pi * 440.0 * t) * amp * 32767.0).astype("<i2")
    if channels == 2:
        x = np.stack([x, x], axis=1).reshape(-1)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(sampwidth)
        w.setframerate(rate)
        w.writeframes(x.tobytes())
    return buf.getvalue()


def wav_samples(data: bytes) -> np.ndarray:
    with wave.open(io.BytesIO(data), "rb") as w:
        return np.frombuffer(w.readframes(w.getnframes()), dtype="<i2")


# ------------------------------------------------------------------ 测试


def test_wav_info() -> None:
    print("\n[1] wav 头解析")
    data = make_wav(seconds=0.05, rate=24000, channels=2)
    info = read_wav_info(data)
    check("时长解析正确", abs(info.duration_s - 0.05) < 0.005, f"{info.duration_s}")
    check("采样率正确", info.sample_rate == 24000)
    check("声道数正确", info.channels == 2)
    check("帧数正确", info.frames == 1200)
    check("非法数据不抛异常（时长 0）", read_wav_info(b"not-a-wav").duration_s == 0.0)


def test_apply_volume() -> None:
    print("\n[2] 音量增益与限幅")
    data = make_wav(amp=0.5)
    check("factor=1.0 原样返回", apply_volume(data, 1.0) is data)
    half = wav_samples(apply_volume(data, 0.5))
    origin = wav_samples(data)
    check("减半增益数值正确", np.allclose(half, np.rint(origin * 0.5), atol=1))
    loud = wav_samples(apply_volume(make_wav(amp=1.0), 4.0))
    check("增益后不越界 int16", loud.max() <= 32767 and loud.min() >= -32768)
    check("增益限幅生效", loud.max() == 32767)
    w8 = make_wav(sampwidth=1)
    check("非 16-bit 原样返回", apply_volume(w8, 0.5) == w8)


def test_play_wait() -> None:
    print("\n[3] 播放与等待语义")
    sink = FakeSink(duration=0.05)
    player = WavPlayer(sink=sink, settle_margin_s=0.02)
    try:
        t0 = time.monotonic()
        done = player.play(make_wav(0.05), wait=True, timeout=2.0)
        elapsed = time.monotonic() - t0
        check("wait=True 播完返回 True", done)
        check("等待时长接近音频时长", elapsed < 1.0, f"{elapsed:.3f}s")
        check("sink 收到音频数据", len(sink.started) == 1 and sink.started[0] == make_wav(0.05))
    finally:
        player.close()


def test_stop() -> None:
    print("\n[4] 停止语义")
    sink = FakeSink(duration=5.0)
    player = WavPlayer(sink=sink, settle_margin_s=0.02)
    try:
        player.play(make_wav(0.05), wait=False)
        time.sleep(0.1)
        check("播放中 is_playing=True", player.is_playing)
        player.stop()
        ok = player.wait(timeout=1.0)
        check("stop 后 wait 返回 True", ok)
        check("stop 后 is_playing=False", not player.is_playing)
        check("sink.stop 被调用", sink.stop_calls >= 1)
    finally:
        player.close()


def test_preempt() -> None:
    print("\n[5] 抢占语义")
    sink = FakeSink(duration=5.0)
    player = WavPlayer(sink=sink, settle_margin_s=0.02)
    try:
        player.play(make_wav(0.05), wait=False)
        time.sleep(0.1)
        player.play(make_wav(0.05), wait=False)
        time.sleep(0.3)
        check("新 play 抢占旧播放", len(sink.started) == 2, f"started={len(sink.started)}")
        check("抢占时旧播放已 stop", sink.stop_calls >= 1)
    finally:
        player.close()


def test_wait_timeout_and_state() -> None:
    print("\n[6] wait 超时与状态")
    sink = FakeSink(duration=1.0)
    player = WavPlayer(sink=sink, settle_margin_s=0.05)
    try:
        player.play(make_wav(0.05), wait=False)
        time.sleep(0.1)
        check("长音频 wait(timeout=0.05) 返回 False", player.wait(timeout=0.05) is False)
        check("仍在播放", player.is_playing)
        player.stop()
        time.sleep(0.2)
        check("stop 后回到空闲", not player.is_playing)
    finally:
        player.close()


def test_close_semantics() -> None:
    print("\n[7] 关闭语义")
    sink = FakeSink(duration=0.02)
    player = WavPlayer(sink=sink, settle_margin_s=0.02)
    player.close()
    check("close 后线程结束", not player._thread.is_alive())
    try:
        player.play(make_wav(0.02))
        check("close 后 play 抛 PlaybackError", False)
    except PlaybackError:
        check("close 后 play 抛 PlaybackError", True)
    player.close()  # 幂等
    check("close 可重复调用", True)


def test_validation() -> None:
    print("\n[8] 入参校验")
    sink = FakeSink(duration=0.02)
    player = WavPlayer(sink=sink, settle_margin_s=0.02)
    try:
        try:
            player.play(b"not-a-wav")
            check("非 WAV 数据被拒绝", False)
        except PlaybackError:
            check("非 WAV 数据被拒绝", True)
        try:
            player.play(make_wav(0.02), volume=99.0)
            check("非法音量被拒绝", False)
        except PlaybackError:
            check("非法音量被拒绝", True)
        check("校验失败时 sink 未启动", len(sink.started) == 0)
    finally:
        player.close()


def test_device_error_resilience() -> None:
    print("\n[9] 设备异常不带走 worker")
    sink = BoomSink()
    player = WavPlayer(sink=sink, settle_margin_s=0.02)
    try:
        try:
            player.play(make_wav(0.02), wait=True, timeout=2.0)
            check("设备异常以 PlaybackError 上报", False)
        except PlaybackError:
            check("设备异常以 PlaybackError 上报", True)
        check("异常信息包含底层原因", "模拟设备故障" in str(player.error))
        check("worker 线程仍存活", player._thread.is_alive())
        player.close()
        check("异常后 close 仍正常", not player._thread.is_alive())
    finally:
        player.close()


def test_play_file_and_exports() -> None:
    print("\n[10] 模块级接口与包级导出")
    sink = FakeSink(duration=0.02)
    player = WavPlayer(sink=sink, settle_margin_s=0.02)
    tmp = ROOT / "cache" / "selftest-playback"
    tmp.mkdir(parents=True, exist_ok=True)
    wav_path = tmp / "tone.wav"
    wav_path.write_bytes(make_wav(0.05))
    try:
        done = play_file(wav_path, wait=True, timeout=2.0, player=player)
        check("play_file(路径) 可播放", done and len(sink.started) == 1)
        check("包级导出 WavPlayer", tts_service.WavPlayer is WavPlayer)
        check("包级导出 play_file / stop_playback", callable(tts_service.play_file) and callable(tts_service.stop_playback))
        check("包级导出 PlaybackError", tts_service.PlaybackError is PlaybackError)
    finally:
        player.close()
        wav_path.unlink(missing_ok=True)


def test_real_device() -> None:
    """真设备冒烟：0.3s 静音 wav。RUN_PLAYBACK_TESTS=1 才跑。"""
    if os.environ.get("RUN_PLAYBACK_TESTS") != "1":
        print("\n[11] 真设备冒烟：跳过（设 RUN_PLAYBACK_TESTS=1 开启）")
        return
    if os.name != "nt":
        print("\n[11] 真设备冒烟：跳过（非 Windows）")
        return
    print("\n[11] 真设备冒烟（0.3s 静音）")
    sink = WinsoundSink()
    player = WavPlayer(sink=sink, settle_margin_s=0.1)
    try:
        t0 = time.monotonic()
        done = player.play(make_wav(seconds=0.3, amp=0.0), wait=True, timeout=3.0)
        elapsed = time.monotonic() - t0
        check("真设备播完返回 True", done)
        check("耗时约等于音频时长", 0.3 <= elapsed < 2.0, f"{elapsed:.3f}s")
    finally:
        player.close()


def main() -> int:
    print("=" * 72)
    print("TTS 播放器自测（假设备，不发声、不占显存）")
    print(f"ROOT = {ROOT}")
    print("=" * 72)

    for fn in (
        test_wav_info,
        test_apply_volume,
        test_play_wait,
        test_stop,
        test_preempt,
        test_wait_timeout_and_state,
        test_close_semantics,
        test_validation,
        test_device_error_resilience,
        test_play_file_and_exports,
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
