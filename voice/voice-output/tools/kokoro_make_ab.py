"""听感 A/B 素材生成 + 客观量对比。

对齐 outputs/ 下现有的 Qwen3-TTS wav：
  outputs/hello_qwen3_tts.wav    <- "你好，我是本地部署的语音合成模型，现在正在用显卡生成这段语音。" (vivian)
  outputs/hello_serena_short.wav <- "你好，我是本地部署的语音合成模型。" (serena)
用同样的文本出 Kokoro 版本，落在 outputs/kokoro/ab/，可以直接对着听。

同时按早期实测记录 的口径量「逐句拼接 vs 整段一次」的接缝静音，
以及多语言抽样。**音质好坏是主观判断，脚本只给客观量，结论要人来听。**

    .venv\\Scripts\\python.exe tools\\kokoro_make_ab.py
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

import kokoro_lib as K  # noqa: E402
from verify_streaming_e2e import SENTENCES  # noqa: E402

OUT = ROOT / "outputs" / "kokoro"

# 与 outputs/ 下现有 Qwen wav 完全相同的文本
AB_TEXTS = {
    "ab1_hello_qwen3tts": ("你好，我是本地部署的语音合成模型，现在正在用显卡生成这段语音。", 7.28),
    "ab2_serena_short": ("你好，我是本地部署的语音合成模型。", 3.84),
}

ZH_VOICES = ["zf_xiaoxiao", "zf_xiaobei", "zf_xiaoni", "zf_xiaoyi",
             "zm_yunxi", "zm_yunjian", "zm_yunxia", "zm_yunyang"]

MULTILANG = [
    ("a", "af_heart", "Hello, this is the local text to speech model speaking."),
    ("b", "bf_emma", "Hello, this is the local text to speech model speaking."),
    ("e", "ef_dora", "Hola, este es el modelo local de síntesis de voz."),
    ("f", "ff_siwis", "Bonjour, ceci est le modèle local de synthèse vocale."),
    ("i", "if_sara", "Ciao, questo è il modello locale di sintesi vocale."),
    ("p", "pf_dora", "Olá, este é o modelo local de síntese de voz."),
    ("h", "hf_alpha", "नमस्ते, यह स्थानीय पाठ से वाक् मॉडल है।"),
    ("j", "jf_alpha", "こんにちは、これはローカルの音声合成モデルです。"),
]


def silence_stats(wave: np.ndarray, sr: int, thresh: float = 1e-3) -> dict:
    """首/尾静音毫秒 + 静音样本占比。"""
    loud = np.where(np.abs(wave) > thresh)[0]
    if len(loud) == 0:
        return {"lead_ms": None, "tail_ms": None, "silent_ratio": 1.0}
    return {
        "lead_ms": loud[0] / sr * 1000,
        "tail_ms": (len(wave) - 1 - loud[-1]) / sr * 1000,
        "silent_ratio": float(np.mean(np.abs(wave) <= thresh)),
    }


def describe(tag: str, text: str, wave: np.ndarray, gen_s: float, ref_s: float | None = None) -> None:
    sr = K.SAMPLE_RATE
    s = silence_stats(wave, sr)
    dur = len(wave) / sr
    peak, rms = float(np.max(np.abs(wave))), float(np.sqrt(np.mean(wave ** 2)))
    ref = f"  Qwen {ref_s:.2f}s" if ref_s else ""
    print(f"    {tag:<26} {dur:>5.2f}s  生成 {gen_s:.2f}s  RTF {gen_s / dur:.3f}  "
          f"{dur / len(text):.3f}s/字  首静音 {s['lead_ms']:>6.0f}ms 尾静音 {s['tail_ms']:>6.0f}ms  "
          f"peak {peak:.3f} rms {rms:.3f}{ref}")


def main() -> int:
    print("=" * 82)
    print("Kokoro-82M 听感 A/B 素材 + 客观量")
    print("=" * 82)
    eng = K.KokoroEngine(device="cuda")
    print(f"模型加载 {eng.load_seconds:.2f}s")
    eng.synthesize("预热。", ZH_VOICES[0], "z")

    # ---------------------------------------------------- 1. 与现有 Qwen wav 同文本
    print("\n[1] 与 outputs/ 下 Qwen wav 同文本、同音色性别（8 个中文音色）")
    for name, (text, qwen_s) in AB_TEXTS.items():
        print(f"  文本({len(text)} 字): {text}")
        print(f"    参照 Qwen3-TTS: {qwen_s:.2f}s (vivian/serena)  {qwen_s / len(text):.3f}s/字")
        for v in ZH_VOICES:
            r = eng.synthesize(text, v, "z")
            K.write_wav(OUT / "ab" / f"{name}_{v}.wav", r["waveform"])
            describe(v, text, r["waveform"], r["generate_s"], qwen_s)
        print()

    # ------------------------------------------- 2. 逐句拼接 vs 整段（接缝静音）
    print("[2] 12 句（verify_streaming_e2e.SENTENCES）：逐句拼接 vs 整段一次")
    per_sentence, total_gen = [], 0.0
    for s in SENTENCES:
        r = eng.synthesize(s, ZH_VOICES[0], "z")
        per_sentence.append(r["waveform"])
        total_gen += r["generate_s"]
    joined = np.concatenate(per_sentence)
    K.write_wav(OUT / "stream_12_per_sentence.wav", joined)

    para_text = "".join(SENTENCES)
    t0 = time.perf_counter()
    whole = eng.synthesize(para_text, ZH_VOICES[0], "z")
    whole_gen = time.perf_counter() - t0
    K.write_wav(OUT / "stream_12_whole_paragraph.wav", whole["waveform"])

    js, ws = silence_stats(joined, K.SAMPLE_RATE), silence_stats(whole["waveform"], K.SAMPLE_RATE)
    print(f"    整段文本 {len(para_text)} 字（Kokoro 音素上限 510）")
    print(f"    逐句拼接: {len(joined) / K.SAMPLE_RATE:6.2f}s  生成 {total_gen:.2f}s  RTF {total_gen / (len(joined) / K.SAMPLE_RATE):.3f}"
          f"  首静音 {js['lead_ms']:.0f}ms 尾静音 {js['tail_ms']:.0f}ms")
    print(f"    整段一次: {len(whole['waveform']) / K.SAMPLE_RATE:6.2f}s  生成 {whole_gen:.2f}s  "
          f"RTF {whole_gen / (len(whole['waveform']) / K.SAMPLE_RATE):.3f}"
          f"  首静音 {ws['lead_ms']:.0f}ms 尾静音 {ws['tail_ms']:.0f}ms")
    print(f"    拼接比整段长 {len(joined) / K.SAMPLE_RATE - len(whole['waveform']) / K.SAMPLE_RATE:+.2f}s"
          f"（接缝静音合计，Qwen 侧同口径为 +0.64s，见早期实测记录）")
    print(f"    -> {OUT / 'stream_12_per_sentence.wav'}")
    print(f"    -> {OUT / 'stream_12_whole_paragraph.wav'}")

    # ------------------------------------------------------------ 3. 多语言抽样
    print("\n[3] 多语言抽样（每种语言一句）")
    for lang, voice, text in MULTILANG:
        try:
            r = eng.synthesize(text, voice, lang)
            K.write_wav(OUT / "multilang" / f"{lang}_{voice}.wav", r["waveform"])
            describe(f"{lang}/{voice}", text, r["waveform"], r["generate_s"])
        except Exception as exc:  # noqa: BLE001
            print(f"    {lang}/{voice:<14} 不可用: {type(exc).__name__}: {str(exc)[:90]}")

    print(f"\n全部素材: {OUT}")
    print("=" * 82)
    return 0


if __name__ == "__main__":
    sys.exit(main())
