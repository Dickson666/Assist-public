"""延迟剖析：找出生成时间花在哪里，以及哪些手段能真正降延迟。

回答四个问题：
1. 单次生成里，文本编码 / talker 生成 / 分词器解码各占多少？
2. `max_new_tokens` 设大了是否白花时间（即解码是否提前停止）？
3. fp16 是否比 bf16 快？
4. 长文本 vs 短文本的延迟曲线（是否存在固定开销）？

    .venv\\Scripts\\python.exe tools\\probe_latency.py
"""
from __future__ import annotations

import os
import statistics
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

SHORT = "你好，这是一次延迟测试。"
LONG = (
    "大家好，这里是本地部署的语音合成服务。"
    "今天我们要聊的是如何降低语音生成的延迟，让用户几乎感觉不到等待。"
    "传统做法是等整段话全部生成完毕再播放，这样等待时间等于总生成时间。"
    "而流式做法是在生成出第一小段音频后就开始播放，等待时间就只剩下首段延迟了。"
)


def timed(model, text: str, **kw) -> tuple[float, float, float]:
    """返回 (总耗时, 音频时长, rtf)。"""
    torch.cuda.synchronize()
    t0 = time.time()
    wavs, sr = model.generate_custom_voice(text=text, **kw)
    torch.cuda.synchronize()
    elapsed = time.time() - t0
    audio = len(wavs[0]) / sr
    return elapsed, audio, elapsed / audio if audio else float("nan")


def main() -> int:
    config, base = load_config(None, base_dir=ROOT)
    model_dir = config.model.resolved_path(base)
    print("=" * 78)
    print("延迟剖析")
    print("=" * 78)
    print(f"模型: {model_dir.name}   设备: {config.model.device}")

    from qwen_tts import Qwen3TTSModel

    def load(dtype_name: str, attn: str = "sdpa"):
        torch.cuda.empty_cache()
        t0 = time.time()
        m = Qwen3TTSModel.from_pretrained(
            str(model_dir),
            device_map=config.model.device,
            dtype=getattr(torch, dtype_name),
            attn_implementation=attn,
        )
        return m, time.time() - t0

    model, load_s = load(config.model.dtype)
    print(f"加载({config.model.dtype}/{config.model.attn_implementation}): {load_s:.1f}s")
    print(f"加载后显存: {torch.cuda.memory_allocated() / 2**20:.0f} MiB")

    kw = {"language": "Chinese", "speaker": "vivian"}

    # ---------------------------------------------------------- 1) 长度曲线
    print("\n[1] 文本长度 → 延迟曲线（max_new_tokens=1024）")
    print(f"    {'字符数':>6} {'总耗时s':>9} {'音频s':>7} {'rtf':>6} {'每字耗时s':>10}")
    prev = None
    for text, label in ((SHORT, "短"), (LONG, "长")):
        el, audio, rtf = timed(model, text, max_new_tokens=1024, **kw)
        print(
            f"    {len(text):>6} {el:>9.2f} {audio:>7.2f} {rtf:>6.2f} {el / len(text):>10.3f}   ({label})"
        )
        prev = el

    # ------------------------------------------- 2) max_new_tokens 是否白花
    print("\n[2] max_new_tokens 对同一长文本的影响（若解码提前停止，耗时应几乎不变）")
    results = {}
    for mt in (256, 512, 1024, 2048):
        el, audio, rtf = timed(model, LONG, max_new_tokens=mt, **kw)
        results[mt] = el
        print(f"    max_new_tokens={mt:<5} 耗时 {el:6.2f}s  音频 {audio:5.2f}s  rtf {rtf:.2f}")
    spread = max(results.values()) - min(results.values())
    print(f"    → 最大差值 {spread:.2f}s（差值小说明解码按 EOS 提前停止，设大不额外花钱）")

    # ------------------------------------------------- 3) 短句重复测稳定性
    print("\n[3] 短句重复 3 次（看抖动，判断是否有固定开销）")
    times = []
    for i in range(3):
        el, audio, _ = timed(model, SHORT, max_new_tokens=256, **kw)
        times.append(el)
        print(f"    第{i + 1}次 {el:.2f}s（音频 {audio:.2f}s）")
    print(f"    中位数 {statistics.median(times):.2f}s   最小 {min(times):.2f}s")

    # ------------------------------------------------------- 4) 精度对比
    print("\n[4] 精度对比（同模型重载）")
    for dtype_name in ("float16", "bfloat16"):
        try:
            m2, _ = load(dtype_name)
            el, audio, rtf = timed(m2, SHORT, max_new_tokens=256, **kw)
            print(f"    {dtype_name:<10} {el:6.2f}s  音频 {audio:.2f}s  rtf {rtf:.2f}")
            del m2
            torch.cuda.empty_cache()
        except Exception as exc:  # noqa: BLE001
            print(f"    {dtype_name}: 失败 {type(exc).__name__}: {str(exc)[:80]}")

    # ------------------------------------------------------- 5) 初始化开销
    print("\n[5] 每次调用是否包含文本编码等固定开销")
    print("    同一句连续调用两次，比较第一次（含 warmup）与第二次")
    first = timed(model, SHORT, max_new_tokens=256, **kw)[0]
    second = timed(model, SHORT, max_new_tokens=256, **kw)[0]
    print(f"    第一次 {first:.2f}s   第二次 {second:.2f}s   差 {first - second:+.2f}s")

    print("\n" + "=" * 78)
    print("说明：上面的总耗时是「整段生成完」的时间。用户感知的延迟是这个值，")
    print("      除非能做到『生成一小段就播放』——那才叫流式。")
    print("=" * 78)
    return 0


if __name__ == "__main__":
    sys.exit(main())
