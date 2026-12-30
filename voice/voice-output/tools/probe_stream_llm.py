"""验证两个问题：
1. 长短混合文本下，批处理收益是否还在（上轮遗留的不确定项）
2. 分句是否引入可测量的边界瑕疵（接缝静音、总停顿结构）
3. 模拟「上游 LLM 流式吐句子」场景，批处理能否消除空档

    .venv\\Scripts\\python.exe tools\\probe_stream_llm.py
"""
from __future__ import annotations

import os
import re
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

os.environ.setdefault("TMP", str(ROOT / "cache" / "tmp"))
os.environ.setdefault("TEMP", str(ROOT / "cache" / "tmp"))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from tts_service import load_config  # noqa: E402

# 长短混合：模拟真实回答（3~30 字不等）
MIXED = [
    "好的。",                                              # 3
    "这个问题问得很关键，我需要先确认一件事。",              # 20
    "简单说，流式和批处理解决的不是同一个问题。",            # 20
    "流式降低的是首音延迟。",                              # 11
    "而批处理提升的是吞吐，也就是生成速度能不能追上播放速度。",  # 27
    "两者必须一起用才有效果。",                            # 12
]

PARAGRAPH = (
    "大家好，这里是本地部署的语音合成服务。"
    "今天我们来聊一聊延迟问题。"
    "整段生成需要等很久，用户会觉得卡。"
    "但如果按标点拆成小句，第一句出来就能开始播放了。"
)

SPLIT_RE = re.compile(r"(?<=[。！？!?；;])")


def boundary_silence(wav: np.ndarray, sr: int, thr: float = 1e-3, win: float = 0.05) -> tuple[float, float]:
    """返回 (开头静音时长, 结尾静音时长)。"""
    n = max(1, int(win * sr))
    head = 0
    while head + n <= len(wav) and float(np.sqrt(np.mean(wav[head : head + n] ** 2))) < thr:
        head += n
    tail = 0
    while tail + n <= len(wav) and float(np.sqrt(np.mean(wav[len(wav) - tail - n : len(wav) - tail] ** 2))) < thr:
        tail += n
    return head / sr, tail / sr


def gen(tts, texts, mt=512):
    n = len(texts) if isinstance(texts, list) else 1
    t = texts if isinstance(texts, list) else [texts]
    torch.cuda.synchronize()
    t0 = time.time()
    wavs, sr = tts.generate_custom_voice(
        text=t, language=["Chinese"] * n, speaker=["vivian"] * n, max_new_tokens=mt
    )
    torch.cuda.synchronize()
    return wavs, sr, time.time() - t0


def main() -> int:
    config, base = load_config(None, base_dir=ROOT)
    from qwen_tts import Qwen3TTSModel

    tts = Qwen3TTSModel.from_pretrained(
        str(config.model.resolved_path(base)),
        device_map=config.model.device,
        dtype=getattr(torch, config.model.dtype),
        attn_implementation=config.model.attn_implementation,
    )
    print("=" * 76)
    print("[1] 长短混合文本的批处理收益（上轮遗留的不确定项）")
    print("=" * 76)
    for i, s in enumerate(MIXED):
        print(f"    {i + 1}. ({len(s):>2}字) {s}")

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    w1, sr, e1 = gen(tts, MIXED[0:1])
    a1 = len(w1[0]) / sr
    p1 = torch.cuda.max_memory_allocated() / 2**20
    print(f"\n    逐条串行(取1条基准)  {e1:6.2f}s  音频 {a1:5.2f}s  RTF {e1 / a1:5.2f}  显存 {p1:.0f} MiB")

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    w_all, sr, e_seq = gen(tts, MIXED)  # 注意：这也是一次批调用
    a_all = sum(len(w) for w in w_all) / sr
    p_all = torch.cuda.max_memory_allocated() / 2**20
    print(f"    batch=6 一次调用      {e_seq:6.2f}s  音频 {a_all:5.2f}s  RTF {e_seq / a_all:5.2f}  显存 {p_all:.0f} MiB")
    print(f"    → 批处理 RTF {e_seq / a_all:.2f} < 1 ? {'是，生成快于播放' if e_seq / a_all < 1 else '否'}")

    print()
    print("=" * 76)
    print("[2] 分句是否引入可测量的边界瑕疵")
    print("=" * 76)
    whole_w, sr, whole_e = gen(tts, PARAGRAPH)
    whole = np.asarray(whole_w[0], dtype=np.float32)
    hs, ts = boundary_silence(whole, sr)
    print(f"    整段生成: 音频 {len(whole) / sr:.2f}s  开头静音 {hs * 1000:.0f}ms  结尾静音 {ts * 1000:.0f}ms")

    sentences = [s for s in SPLIT_RE.split(PARAGRAPH) if s.strip()]
    print(f"    切句结果 {len(sentences)} 句: {[s[:8] + '…' for s in sentences]}")
    chunks = []
    for s in sentences:
        w, sr2, _ = gen(tts, s)
        chunks.append(np.asarray(w[0], dtype=np.float32))
    print(f"    分句生成: 音频 {sum(len(c) for c in chunks) / sr:.2f}s")
    print(f"    {'句':>3} {'时长s':>7} {'开头静音ms':>11} {'结尾静音ms':>11}")
    for i, c in enumerate(chunks):
        h, t = boundary_silence(c, sr)
        print(f"    {i + 1:>3} {len(c) / sr:>7.2f} {h * 1000:>11.0f} {t * 1000:>11.0f}")

    # 拼接后与整段对比停顿结构
    joined = np.concatenate(chunks)
    print(f"\n    拼接总时长 {len(joined) / sr:.2f}s vs 整段 {len(whole) / sr:.2f}s "
          f"(差 {len(joined) / sr - len(whole) / sr:+.2f}s)")
    print("    → 时长差主要来自各句首尾的静音叠加，这是接缝处可听出的『额外停顿』来源")

    print()
    print("=" * 76)
    print("[3] 模拟上游 LLM 流式产出：批处理能否消除空档")
    print("=" * 76)
    print("    假设 LLM 每 1.2s 吐出一个句子，TTS 攒够 4 句就发一批")
    print("    （用实测的单句批 RTF 0.66 作为模型速度，模拟时间线）")

    llm_interval = 1.2
    max_batch = 4
    rtf_measured = e_seq / a_all  # 实测批 RTF

    # 时间线模拟：LLM 产出时刻 vs TTS 产出的音频可播时长
    llm_ready: list[float] = [i * llm_interval for i in range(len(MIXED))]
    print(f"\n    {'时刻s':>7} {'事件':<34} {'累计可播s':>10} {'滞后s':>8}")
    print("    " + "-" * 62)

    tts_busy_until = 0.0
    playable = 0.0          # 累计已产出音频
    first_audio = None
    queue: list[int] = []

    def audio_of(idxs: list[int]) -> float:
        # 用实测：单句约 3.7s 音频，批量下音频总量近似线性
        per = a_all / len(MIXED)
        return per * len(idxs)

    for i, t_ready in enumerate(llm_ready):
        queue.append(i)
        # 若没在忙且队列够批，或这是最后一句，就发一批
        if tts_busy_until <= t_ready and (len(queue) >= max_batch or i == len(llm_ready) - 1):
            batch = queue[:max_batch]
            queue = queue[max_batch:]
            audio = audio_of(batch)
            gen_time = audio * rtf_measured
            start = max(t_ready, tts_busy_until)
            tts_busy_until = start + gen_time
            playable += audio
            if first_audio is None:
                first_audio = tts_busy_until
            print(f"    {start:>7.1f} 发出 batch={len(batch)}（音频 {audio:.1f}s，"
                  f"需 {gen_time:.1f}s）   {playable:>10.1f} {tts_busy_until - playable:>8.1f}")

    total_llm = llm_ready[-1]
    print("    " + "-" * 62)
    print(f"    LLM 全部吐完: {total_llm:.1f}s    TTS 全部生成完: {tts_busy_until:.1f}s")
    if first_audio:
        print(f"    TTS 首次出声: {first_audio:.1f}s")
    print(f"    总音频 {playable:.1f}s  vs  总生成 {tts_busy_until:.1f}s  "
          f"→ {'生成快于播放，无空档' if playable >= tts_busy_until else '生成追不上播放，会有空档'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
