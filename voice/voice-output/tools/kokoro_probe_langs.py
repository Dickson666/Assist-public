"""Kokoro 多语言覆盖实测：哪些语言真的能出声。

Kokoro-82M 有 9 个语言字母（a/b/e/f/h/i/j/p/z），但 G2P 来源不同：
  * a/b  -> misaki.en（需要 spaCy 的 en_core_web_sm，见 tools/fetch_spacy_en_model.py）
  * z    -> misaki.zh（jieba + pypinyin + cn2an）
  * j    -> misaki.ja（需要 misaki[ja]）
  * 其余 -> phonemizer + espeak-ng（e/f/h/i/p）
所以「官方支持 9 种语言」不等于「装完 kokoro 就能用 9 种」。本脚本逐个真跑一遍。

顺带诊断 phonemizer 的临时目录问题：EspeakAPI 会把 espeak-ng 的 DLL 复制到
`tempfile.mkdtemp()` 再加载，沙箱下这一步会 PermissionError。

    .venv\\Scripts\\python.exe tools\\kokoro_probe_langs.py
"""
from __future__ import annotations

import os
import shutil
import sys
import tempfile
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

SAMPLES = {
    "a": "Hello, this is the local text to speech model.",
    "b": "Hello, this is the local text to speech model.",
    "e": "Hola, este es el modelo local de síntesis de voz.",
    "f": "Bonjour, ceci est le modèle local de synthèse vocale.",
    "h": "नमस्ते, यह स्थानीय पाठ से वाक् मॉडल है।",
    "i": "Ciao, questo è il modello locale di sintesi vocale.",
    "j": "こんにちは、これはローカルの音声合成モデルです。",
    "p": "Olá, este é o modelo local de síntese de voz.",
    "z": "你好，我是本地部署的语音合成模型。",
}
VOICE = {"a": "af_heart", "b": "bf_emma", "e": "ef_dora", "f": "ff_siwis",
         "h": "hf_alpha", "i": "if_sara", "j": "jf_alpha", "p": "pf_dora",
         "z": "zf_xiaoxiao"}


def diag_tempdir() -> None:
    print("[0] 临时目录诊断（phonemizer 需要 mkdtemp + 复制 DLL）")
    print(f"    tempfile.gettempdir() = {tempfile.gettempdir()}")
    candidates = [ROOT / "cache" / "tmp", Path(tempfile.gettempdir())]
    for cand in candidates:
        cand.mkdir(parents=True, exist_ok=True)
        try:
            d = tempfile.mkdtemp(dir=str(cand))
            probe = Path(d) / "probe.bin"
            probe.write_bytes(b"x" * 16)
            shutil.copy(str(probe), str(Path(d) / "probe_copy.bin"))
            shutil.rmtree(d, ignore_errors=True)
            print(f"    {str(cand):<52} mkdtemp+copy OK")
        except Exception as exc:  # noqa: BLE001
            print(f"    {str(cand):<52} FAIL {type(exc).__name__}: {exc}")


def main() -> int:
    diag_tempdir()

    import kokoro_lib as K  # noqa: PLC0415

    print("\n[1] 逐个语言真跑一遍")
    eng = K.KokoroEngine(device="cuda")
    print(f"    模型加载 {eng.load_seconds:.2f}s")

    ok, bad = [], []
    for lang in sorted(SAMPLES):
        voice = VOICE[lang]
        try:
            r = eng.synthesize(SAMPLES[lang], voice, lang)
            ok.append(lang)
            print(f"    {lang} / {voice:<12} OK    {r['audio_seconds']:>5.2f}s 音频 "
                  f"RTF {r['rtf']:.3f}")
        except Exception as exc:  # noqa: BLE001
            bad.append(lang)
            first = traceback.format_exc().strip().splitlines()[-1]
            print(f"    {lang} / {voice:<12} FAIL  {type(exc).__name__}: {str(exc)[:100]}")
            print(f"        {first[:160]}")

    print(f"\n    可用 {len(ok)}/9: {ok}")
    print(f"    不可用 {len(bad)}/9: {bad}")
    print("=" * 80)
    return 0


if __name__ == "__main__":
    sys.exit(main())
