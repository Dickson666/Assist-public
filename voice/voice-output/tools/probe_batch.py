"""批处理吞吐实验：一次喂多条文本，看总耗时是否显著优于逐条串行。

只回答一个问题：batch 能否提升吞吐（因为 GPU 利用率只有 ~39%）。

    .venv\\Scripts\\python.exe tools\\probe_batch.py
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

import torch  # noqa: E402

from tts_service import load_config  # noqa: E402

SENTENCE = "今天天气不错，我们出去走走吧。"


def run_batch(tts, texts: list[str], label: str) -> tuple[float, float, float]:
    """返回 (总耗时, 音频总时长, 吞吐倍率)。"""
    n = len(texts)
    torch.cuda.synchronize()
    t0 = time.time()
    wavs, sr = tts.generate_custom_voice(
        text=texts,
        language=["Chinese"] * n,
        speaker=["vivian"] * n,
        max_new_tokens=512,
    )
    torch.cuda.synchronize()
    elapsed = time.time() - t0
    audio_total = sum(len(w) for w in wavs) / sr
    print(
        f"  {label:<22} {elapsed:6.2f}s   音频合计 {audio_total:5.2f}s   "
        f"RTF {elapsed / audio_total:5.2f}   每条 {elapsed / n:6.2f}s"
    )
    return elapsed, audio_total, elapsed / n


def main() -> int:
    config, base = load_config(None, base_dir=ROOT)
    model_dir = config.model.resolved_path(base)
    from qwen_tts import Qwen3TTSModel

    t0 = time.time()
    tts = Qwen3TTSModel.from_pretrained(
        str(model_dir),
        device_map=config.model.device,
        dtype=getattr(torch, config.model.dtype),
        attn_implementation=config.model.attn_implementation,
    )
    print(f"加载 {time.time() - t0:.1f}s")
    print("=" * 74)
    print(f"文本（每句 {len(SENTENCE)} 字，全部相同）：{SENTENCE}")
    print("=" * 74)

    base_per_item = None
    results = {}
    for n in (1, 2, 4):
        elapsed, audio, per_item = run_batch(tts, [SENTENCE] * n, f"batch={n}")
        results[n] = per_item
        if n == 1:
            base_per_item = per_item

    print("=" * 74)
    print("相对单条串行的每条耗时：")
    for n, per_item in results.items():
        speedup = base_per_item / per_item
        print(f"  batch={n}: 每条 {per_item:6.2f}s   单条效率提升 {speedup:.2f}×")
    best_n = min(results, key=lambda k: results[k])
    best = results[best_n]
    print(f"\n最佳每条耗时 {best:.2f}s（batch={best_n}），单条效率提升 {base_per_item / best:.2f}×")
    if base_per_item / best >= 1.5:
        print("→ 批处理有效：吞吐显著提升，值得在多请求场景做成批处理")
    else:
        print("→ 批处理收益有限：瓶颈不在算力并行度，需从推理循环本身优化")
    print("=" * 74)
    return 0


if __name__ == "__main__":
    sys.exit(main())
