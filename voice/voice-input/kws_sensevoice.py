# -*- coding: utf-8 -*-
"""
kws_sensevoice.py —— 关键词唤醒语音转文字工具（CLI 入口）

实现已下沉到 asr_service 包（WakeWordSession / KwsWatcher）；本文件只是
命令行外壳。其它服务嵌入请直接用 asr_service 包，见 INTEGRATION.md。

功能（与初验版一致）：
    常驻监听麦克风，charctc-kws 模型（iic/speech_charctc_kws_phone-xiaoyun）
    滑窗检测唤醒词（默认"小云小云"），命中后自动采集指令语音（含唤醒前 1.5s
    回看），说完（静音 1.2s 或 15s 上限）落盘并走识别管线转文字。

用法（先按 README.md「安装依赖」设置环境变量）：
    python kws_sensevoice.py                    # 监听"小云小云"
    python kws_sensevoice.py --word 你好小智    # 换唤醒词（非训练词命中率下降）
    python kws_sensevoice.py --score 0.5        # 提高误报门槛
    python kws_sensevoice.py --device 2
    python kws_sensevoice.py --selftest [wav]   # 离线通路测试（不打开麦克风）
"""

import argparse
import sys
import time
from pathlib import Path

# 自举必须先于第三方依赖：asr_service 包会把 voice/site-packages 挂进 sys.path
import asr_service  # noqa: F401  （导入即完成环境自举）

import sounddevice as sd
import soundfile as sf

from asr_service import WakeWordSession, print_transcription

sys.stdout.reconfigure(encoding="utf-8")

HERE = Path(__file__).resolve().parent


def _find_default_test_wav() -> Path:
    """selftest 默认音频：优先 kws 模型仓库自带样例，否则退回项目样例（需自行下载）。"""
    candidates = list((HERE / "models").glob("**/*speech_charctc_kws*/**/example/*.wav")) or \
        list((HERE / "models").glob("**/*speech_charctc_kws*/**/*.wav")) or \
        [HERE / "data" / "jfk.flac"]
    return candidates[0]


def main() -> None:
    parser = argparse.ArgumentParser(description="关键词唤醒语音转文字（fsmn-kws + SenseVoice）")
    parser.add_argument("--word", default=asr_service.DEFAULT_KEYWORD, help="唤醒词（默认 小云小云）")
    parser.add_argument("--score", type=float, default=None,
                        help="唤醒置信度门槛（默认取 config.toml [kws].score）")
    parser.add_argument("--device", type=int, default=None, help="麦克风设备编号（--list-devices 查看）")
    parser.add_argument("--list-devices", action="store_true", help="列出音频设备后退出")
    parser.add_argument("--selftest", nargs="?", const="auto", default=None, metavar="WAV",
                        help="离线通路测试：把 WAV 按块喂给 KWS 检测后退出（不打开麦克风）")
    args = parser.parse_args()

    if args.list_devices:
        print(sd.query_devices())
        return

    # ---- 离线通路测试：只加载 KWS 模型，不加载 ASR 管线，不打开麦克风 ----
    if args.selftest is not None:
        wav_path = _find_default_test_wav() if args.selftest == "auto" else Path(args.selftest)
        if not wav_path.exists():
            # 语音样例不随公开仓库分发：缺样例时明确跳过，而不是抛 FileNotFoundError。
            print(f"[跳过] 找不到测试音频：{wav_path}")
            print("      样例音频不随公开仓库发布，先运行 python download_audio.py 取回，"
                  "或用 `--selftest <你的音频>` 指定文件。")
            return
        watcher = asr_service.KwsWatcher(asr_service.load_kws_model(), args.word)
        info = sf.info(str(wav_path))
        print(f"通路测试：{wav_path}  ({info.duration:.1f} s, 唤醒词『{args.word}』)")
        hits = asr_service.kws_selftest(watcher, wav_path)
        for t, keyword, score in hits:
            print(f"  [{t:6.2f} s] 检测到唤醒词：{keyword} (score {score:.3f})")
        print(f"结果：{'命中 ' + str(len(hits)) + ' 次' if hits else '未检测到唤醒词（无命中即通路正常，说明误报为 0）'}")
        return

    print("正在加载模型（fsmn-kws + SenseVoice + fsmn-vad）...", flush=True)
    t0 = time.time()
    engine = asr_service.create_engine(lazy=False)
    kws_model = asr_service.load_kws_model()
    print(f"模型就绪（{time.time() - t0:.1f} 秒）。", flush=True)

    session = WakeWordSession(engine, keyword=args.word, score=args.score,
                              kws_model=kws_model, device=args.device,
                              on_result=print_transcription)

    print("=" * 60, flush=True)
    print(f"唤醒词『{args.word}』监听中...（说完指令停顿 1.2 秒自动结束；Ctrl+C 退出）", flush=True)
    print(f"录音将保存到 {session.recordings_dir}", flush=True)
    print("=" * 60, flush=True)
    session.run()


if __name__ == "__main__":
    main()
