"""Kokoro 一次调用到底能吃多长的文本？（关键坑）

背景：`KPipeline.__call__`（非英文分支）拿到音素串后有一句

    elif len(ps) > 510:
        logger.warning(f'Truncating len(ps) == {len(ps)} > 510')
        ps = ps[:510]

而 `kokoro/__init__.py` 里写着 `logger.disable("kokoro")` —— **这条警告默认是被关掉的**，
超出部分会被无声截掉。中文 IPA 每个汉字约 6~7 个音素，所以上限大约只有 70~80 个汉字，
而 tts_service 的 `generation.max_text_chars` 默认是 2000。

本脚本用「音频时长随字数是否饱和」来实证截断，而不是只看代码。

    .venv\\Scripts\\python.exe tools\\kokoro_probe_longtext.py
"""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))

import kokoro_lib as K  # noqa: E402
from verify_streaming_e2e import SENTENCES  # noqa: E402

VOICE = "zf_xiaoxiao"
LANG = "z"


def main() -> int:
    print("=" * 84)
    print("Kokoro 单次调用长度上限（910 音素截断检验）")
    print("=" * 84)
    eng = K.KokoroEngine(device="cuda")
    pipe = eng.pipeline(LANG)
    eng.synthesize("预热。", VOICE, LANG)
    print(f"模型加载 {eng.load_seconds:.2f}s")

    print("\n[1] 每句的音素长度（中文 IPA 每字几个音素？）")
    tot_ps = tot_ch = 0
    for i, s in enumerate(SENTENCES):
        ps, _ = pipe.g2p(s)
        tot_ps += len(ps)
        tot_ch += len(s)
        print(f"  {i:>2} {len(s):>3} 字 -> {len(ps):>4} 音素   ({len(ps) / len(s):.1f} 音素/字)")
    print(f"  合计 {tot_ch} 字 -> {tot_ps} 音素  (平均 {tot_ps / tot_ch:.2f} 音素/字)")
    print(f"  => 510 音素上限约合 {510 / (tot_ps / tot_ch):.0f} 个汉字")

    print("\n[2] 逐句累加成整段，看音频时长是否饱和（饱和 = 被截断）")
    print(f"  {'句数':>4} {'字数':>5} {'音素':>5} {'截断?':>6} {'音频s':>7} {'s/字':>7} {'RTF':>6}")
    prev_spc = None
    for k in range(1, len(SENTENCES) + 1):
        text = "".join(SENTENCES[:k])
        ps, _ = pipe.g2p(text)
        cut = "是" if len(ps) > 510 else "否"
        r = eng.synthesize(text, VOICE, LANG)
        spc = r["audio_seconds"] / len(text)
        flag = ""
        if prev_spc and spc < prev_spc * 0.7:
            flag = "   <- 明显塌陷"
        prev_spc = spc
        print(f"  {k:>4} {len(text):>5} {len(ps):>5} {cut:>6} {r['audio_seconds']:>7.2f} "
              f"{spc:>7.3f} {r['rtf']:>6.3f}{flag}")

    print("\n[3] 单句逐条（服务实际会这么用）——同样字数下的时长对照")
    per = sum(eng.synthesize(s, VOICE, LANG)["audio_seconds"] for s in SENTENCES)
    print(f"  12 句逐条合计 {per:.2f}s / {tot_ch} 字 = {per / tot_ch:.3f} s/字")
    print("  ↳ 与 [2] 最后一行的 s/字 相比：若后者明显更小，就是把后面的文本截掉了")

    print("=" * 84)
    return 0


if __name__ == "__main__":
    sys.exit(main())
