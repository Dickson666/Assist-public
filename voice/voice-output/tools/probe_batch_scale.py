"""找批处理的最佳规模与显存上限（8GB 卡的关键问题）。

只回答一个问题：batch 再加大，RTF 能否降到 1 以下？显存何时爆？

    .venv\\Scripts\\python.exe tools\\probe_batch_scale.py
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


def main() -> int:
    config, base = load_config(None, base_dir=ROOT)
    model_dir = config.model.resolved_path(base)
    from qwen_tts import Qwen3TTSModel

    tts = Qwen3TTSModel.from_pretrained(
        str(model_dir),
        device_map=config.model.device,
        dtype=getattr(torch, config.model.dtype),
        attn_implementation=config.model.attn_implementation,
    )
    print("=" * 74)
    print("批规模扫描（找 RTF<1 的门槛与显存上限）")
    print("=" * 74)
    print(f"每句 {len(SENTENCE)} 字，全部相同\n")
    print(f"  {'batch':>5} {'总耗时s':>9} {'音频s':>8} {'RTF':>7} {'每条s':>8} {'峰值显存MiB':>12}")
    print("-" * 74)

    best = None
    for n in (1, 4, 8):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        try:
            torch.cuda.synchronize()
            t0 = time.time()
            wavs, sr = tts.generate_custom_voice(
                text=[SENTENCE] * n,
                language=["Chinese"] * n,
                speaker=["vivian"] * n,
                max_new_tokens=512,
            )
            torch.cuda.synchronize()
            elapsed = time.time() - t0
        except RuntimeError as exc:
            peak = torch.cuda.max_memory_allocated() / 2**20
            print(f"  {n:>5} 失败（峰值 {peak:.0f} MiB）: {str(exc)[:60]}")
            torch.cuda.empty_cache()
            break
        audio = sum(len(w) for w in wavs) / sr
        peak = torch.cuda.max_memory_allocated() / 2**20
        rtf = elapsed / audio
        print(f"  {n:>5} {elapsed:>9.2f} {audio:>8.2f} {rtf:>7.2f} {elapsed / n:>8.2f} {peak:>12.0f}")
        if best is None or rtf < best[1]:
            best = (n, rtf)
        del wavs
        torch.cuda.empty_cache()

    print("-" * 74)
    if best:
        print(f"最低 RTF {best[1]:.2f}（batch={best[0]}）")
        if best[1] < 1.0:
            print("→ 已低于实时：分块错位播放可行，能做到连续出声")
        else:
            print(f"→ 仍高于实时 {best[1]:.2f}×，流畅播放仍需再加速 {best[1]:.2f} 倍")
    return 0


if __name__ == "__main__":
    sys.exit(main())
