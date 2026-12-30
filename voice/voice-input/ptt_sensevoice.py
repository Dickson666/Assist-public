# -*- coding: utf-8 -*-
"""
ptt_sensevoice.py —— 按键说话（Push-To-Talk）语音转文字工具（CLI 入口）

实现已下沉到 asr_service 包（PushToTalkSession 会话类）；本文件只是命令行
外壳，负责参数解析与控制台输出。其它服务嵌入请直接用 asr_service 包，
见 INTEGRATION.md。

功能（与初验版一致）：
    按住 PTT 键（默认 F9）录音，松开后：
      1) 录音保存为 data/recordings/rec_时间戳.wav（16 kHz 单声道 PCM16）；
      2) 走识别管线（fsmn-vad 离线分割 -> 逐段 SenseVoice），分段 WAV 同目录留档；
      3) 控制台打印 [识别结果]。

用法（先按 README.md「安装依赖」设置环境变量）：
    python ptt_sensevoice.py                # 默认 PTT 键 = F9
    python ptt_sensevoice.py --key space    # 换 PTT 键
    python ptt_sensevoice.py --device 2     # 指定麦克风
    python ptt_sensevoice.py --list-devices
"""

import argparse
import sys
import time

# 自举必须先于第三方依赖：asr_service 包会把 voice/site-packages 挂进 sys.path
import asr_service  # noqa: F401  （导入即完成环境自举）

import sounddevice as sd

from asr_service import PushToTalkSession, print_transcription

sys.stdout.reconfigure(encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="按住按键说话，松手转文字（FunASR + SenseVoice-Small）")
    parser.add_argument("--key", default=None,
                        help="PTT 键别名（默认取 config.toml [ptt].default_key），可选: "
                             + ", ".join(asr_service.KEY_ALIASES) + "，或单个字符")
    parser.add_argument("--device", type=int, default=None,
                        help="麦克风设备编号（不填用系统默认；编号可用 --list-devices 查看）")
    parser.add_argument("--list-devices", action="store_true", help="列出音频设备后退出")
    args = parser.parse_args()

    if args.list_devices:
        print(sd.query_devices())
        return
    if args.key is not None and args.key not in asr_service.KEY_ALIASES and len(args.key) != 1:
        parser.error(f"未知按键别名: {args.key}")

    print("正在加载模型（SenseVoice-Small + fsmn-vad 离线分割；首次运行需下载约 900 MB）...", flush=True)
    t0 = time.time()
    engine = asr_service.create_engine(lazy=False)
    print(f"模型就绪（{time.time() - t0:.1f} 秒）。", flush=True)

    session = PushToTalkSession(engine, ptt_key=args.key, device=args.device,
                                on_result=print_transcription)

    print("=" * 60, flush=True)
    print(f"PTT 键 = {args.key}：按住说话，松开自动转文字；Ctrl+C 退出", flush=True)
    print(f"录音将保存到 {session.recordings_dir}", flush=True)
    print("=" * 60, flush=True)
    session.run()


if __name__ == "__main__":
    main()
