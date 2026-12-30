"""检查生成期间的 GPU 利用率与 KV cache 行为。

如果 GPU 利用率很低，说明瓶颈不是算力，而是 kernel 启动开销/自回归串行，
存在优化空间。

    .venv\\Scripts\\python.exe tools\\probe_gpu_util.py
"""
from __future__ import annotations

import os
import subprocess
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

os.environ.setdefault("TMP", str(ROOT / "cache" / "tmp"))
os.environ.setdefault("TEMP", str(ROOT / "cache" / "tmp"))

import torch  # noqa: E402

from tts_service import load_config  # noqa: E402

TEXT = "大家好，这里是本地部署的语音合成服务，今天我们来聊一聊延迟问题。"


def sample_util(stop: threading.Event, out: list[float], mem: list[float]) -> None:
    while not stop.is_set():
        try:
            r = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=utilization.gpu,memory.used",
                    "--format=csv,noheader,nounits",
                    "-i",
                    "0",
                ],
                capture_output=True,
                text=True,
                timeout=10,
            )
            u, m = r.stdout.strip().split(", ")
            out.append(float(u))
            mem.append(float(m))
        except Exception:  # noqa: BLE001
            pass
        time.sleep(1.0)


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

    # 静态查看：talker 的配置里有没有 use_cache
    cfg = tts.model.config.talker_config
    print(f"talker use_cache 配置: {getattr(cfg, 'use_cache', '未设置')}")
    print(f"talker 层数 {cfg.num_hidden_layers}  hidden {cfg.hidden_size}  "
          f"code_groups {cfg.num_code_groups}")

    util: list[float] = []
    mem: list[float] = []
    stop = threading.Event()
    th = threading.Thread(target=sample_util, args=(stop, util, mem), daemon=True)
    th.start()

    torch.cuda.synchronize()
    t0 = time.time()
    wavs, sr = tts.generate_custom_voice(
        text=TEXT, language="Chinese", speaker="vivian", max_new_tokens=1024
    )
    torch.cuda.synchronize()
    elapsed = time.time() - t0
    stop.set()
    th.join(timeout=5)

    audio_s = len(wavs[0]) / sr
    frames = int(audio_s * 12.5)
    print("=" * 68)
    print(f"音频 {audio_s:.2f}s   总耗时 {elapsed:.2f}s   RTF {elapsed / audio_s:.2f}")
    print(f"约 {frames} 帧语音 → 每帧 {elapsed / frames * 1000:.0f} ms")
    if util:
        util_s = sorted(util)
        print(f"GPU 利用率样本: {util}")
        print(f"  平均 {sum(util) / len(util):.1f}%   最高 {max(util):.0f}%   最低 {min(util):.0f}%")
        print(f"显存占用: {min(mem):.0f} – {max(mem):.0f} MiB")
    else:
        print("未采到利用率样本")
    print("=" * 68)
    if util and sum(util) / len(util) < 60:
        print("→ 利用率偏低：瓶颈不是算力，而是自回归串行 + kernel 启动开销")
    else:
        print("→ 利用率高：接近算力瓶颈，加速只能靠更强硬件或更小模型")
    return 0


if __name__ == "__main__":
    sys.exit(main())
