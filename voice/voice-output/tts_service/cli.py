"""独立 CLI 服务：可自己跑起来，用于开发验证。

两种入口共用同一份内核（`TtsPlugin`），行为完全一致：

    # 一次性：给文本→出音频→退出
    python -m tts_service.cli say "你好，世界" -o out.wav

    # 常驻交互：启动一次，反复输入文本出音频（模型只加载一次）
    python -m tts_service.cli interactive

    # 播放本地 wav（不加载模型，回放/试听；可多个按顺序播）
    python -m tts_service.cli play out.wav

交互模式命令（以 `:` 开头）：

    :speaker vivian      切换音色
    :lang Chinese        切换语言
    :out <目录>          切换输出目录
    :config              打印当前生效配置
    :status              打印运行状态（队列/计数/显存）
    :devices             列出可用音色与语言
    :jobs [n]            最近 n 条作业
    :log [n]             最近 n 条日志
    :play [on|off]       自动播放开关（合成后立即出声）
    :stop                停止当前播放
    :mute                关闭自动播放并停止当前播放
    :volume <0~4>        播放音量
    :stream <文本>       流式合成并即时播放（边生成边播）
    :device <名|序号>    切换播放输出设备（默认用系统默认设备，:devices 查清单）
    :wav <文本>          生成并返回路径（等价于裸文本）
    :help                帮助
    :q / :quit           退出
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

# 允许 `python tts_service/cli.py` 与 `python -m tts_service.cli` 两种跑法
if __package__ in (None, ""):  # pragma: no cover - 直接执行脚本时走这里
    _VOICE_OUTPUT = Path(__file__).resolve().parent.parent
    if str(_VOICE_OUTPUT) not in sys.path:
        sys.path.insert(0, str(_VOICE_OUTPUT))

from tts_service import (  # noqa: E402
    VERSION,
    BusyError,
    ConfigError,
    JobCancelledError,
    JobTimeoutError,
    NotReadyError,
    SynthesisError,
    TtsError,
    TtsPlugin,
)

HELP_TEXT = """可用命令：
  :speaker <名字>      切换音色（:devices 查看可选）
  :lang <语言>         切换语言（Chinese / English / auto ...）
  :out <目录>          切换输出目录
  :tokens <整数>       调整 max_new_tokens
  :play [on|off]       自动播放开关（合成后立即出声）
  :stop                停止当前播放
  :mute                关闭自动播放并停止当前播放
  :volume <0~4>        播放音量（线性增益，1.0 = 原声）
  :stream <文本>       流式合成并即时播放（边生成边播）
  :device <名|序号>    切换播放输出设备（默认用系统默认设备，:devices 查清单）
  :config              打印当前生效配置
  :status              打印运行状态
  :devices             列出音色与语言
  :jobs [n]            最近 n 条作业（默认 10）
  :log [n]             最近 n 条日志（默认 10）
  :help                显示本帮助
  :q / :quit / :exit   退出
直接输入文本即合成，输出 wav 路径；空行忽略。"""


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="tts",
        description=f"Qwen3-TTS 本地服务 CLI（v{VERSION}）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=HELP_TEXT,
    )
    parser.add_argument("--config", default=None, help="配置文件路径（默认 config/service.json）")
    parser.add_argument("--base-dir", default=None, help="相对路径基准目录（默认 voice-output）")
    parser.add_argument("--speaker", default=None, help="覆盖音色")
    parser.add_argument("--language", default=None, help="覆盖语言")
    parser.add_argument("--out", default=None, help="输出目录或 wav 路径")
    parser.add_argument("--max-new-tokens", type=int, default=None, help="生成上限")
    parser.add_argument("--no-warmup", action="store_true", help="启动时不预热")
    parser.add_argument("--play", action="store_true", help="合成后立即自动播放（say 模式会等播完再退出）")
    parser.add_argument("--volume", type=float, default=None, help="播放音量（0~4，默认 1.0）")
    parser.add_argument("--device", default=None, help="播放输出设备（名字或序号；默认系统默认设备）")
    parser.add_argument("-v", "--verbose", action="store_true", help="打印 DEBUG 级日志")

    sub = parser.add_subparsers(dest="mode")

    say = sub.add_parser("say", help="一次性：文本→音频→退出")
    say.add_argument("text", nargs="+", help="待合成文本（多段会拼接）")
    say.add_argument("-o", "--output", default=None, help="输出 wav 路径")
    say.add_argument("--stream", action="store_true", help="流式合成并即时播放（边生成边播，不出 wav 文件）")

    sub.add_parser("interactive", aliases=["repl"], help="常驻交互会话（模型只加载一次）")
    play_cmd = sub.add_parser("play", help="播放本地 wav（不加载模型，秒开）")
    play_cmd.add_argument("wav", nargs="+", help="wav 文件路径（可多个，按顺序播放）")
    # 注意 dest 不能叫 volume：子解析器的默认值会覆盖全局 --volume 已解析的值
    play_cmd.add_argument("--volume", dest="play_volume", type=float, default=None, help="播放音量（0~4）")
    sub.add_parser("status", help="打印环境与配置状态后退出")
    sub.add_parser("devices", help="列出可用音色与语言后退出")
    return parser


def make_plugin(args: argparse.Namespace) -> TtsPlugin:
    overrides: dict[str, object] = {}
    gen: dict[str, object] = {}
    if args.speaker:
        gen["speaker"] = args.speaker
    if args.language:
        gen["language"] = args.language
    if args.max_new_tokens:
        gen["max_new_tokens"] = args.max_new_tokens
    if gen:
        overrides["generation"] = gen
    if args.out and not getattr(args, "output", None):
        target = Path(args.out)
        if target.suffix.lower() == ".wav":
            overrides["audio"] = {"filename_template": target.name}
        else:
            overrides["audio"] = {"output_dir": str(target)}
    if args.verbose:
        overrides["logging"] = {"level": "DEBUG"}

    from tts_service.config import load_config

    config, base = load_config(args.config, base_dir=args.base_dir, overrides=overrides or None)
    return TtsPlugin(config, base_dir=base)


def print_status(plugin: TtsPlugin) -> None:
    print(json.dumps(plugin.status(), ensure_ascii=False, indent=2))


def print_devices(plugin: TtsPlugin, *, audio: bool = True) -> None:
    speakers = plugin.engine.speakers
    languages = plugin.engine.languages
    print(f"音色 ({len(speakers)}): {', '.join(speakers) if speakers else '（模型未加载，先启动）'}")
    print(f"语言 ({len(languages)}): {', '.join(languages) if languages else '（模型未加载，先启动）'}")
    if not audio:
        return
    try:
        from tts_service.playback import list_output_devices

        devs = list_output_devices()
    except TtsError as exc:
        print(f"音频输出设备: 不可用（{exc}）")
        return
    print(f"音频输出设备 ({len(devs)}):")
    for d in devs[:12]:
        print(f"  [{d['index']}] {d['name']}（{d['hostapi']}）")
    if len(devs) > 12:
        print(f"  … 其余 {len(devs) - 12} 个略（:device <序号> 选择）")


def _autoplay(path: str, *, volume: float | None = None, wait: bool = False) -> None:
    """播放合成结果；失败只提示不中断（播放出问题不该毁掉一次成功的合成）。"""
    from tts_service.playback import play_file

    try:
        play_file(path, wait=wait, volume=volume)
    except TtsError as exc:  # PlaybackError 是 TtsError 子类
        print(f"[播放失败] {type(exc).__name__}: {exc}", file=sys.stderr)


def _stop_playback() -> None:
    from tts_service.playback import stop_playback

    stop_playback()


def _playback_device_line(device: int | str | None) -> str:
    """启动检测：报告当前将使用的输出设备（sounddevice 不可用时如实说明）。"""
    from tts_service.playback import default_output_device

    try:
        info = default_output_device()
    except TtsError as exc:
        return f"播放设备: 不可用（{exc}）"
    if info is None:
        return "播放设备: 未检测到输出设备"
    suffix = f"（指定: {device}）" if device else "（系统默认）"
    return f"播放设备: {info.get('name')}{suffix}"


def _stream_say(plugin: TtsPlugin, args: argparse.Namespace, text: str) -> int:
    """say --stream：文本切块生成，音频块到达即播，不等整段合成完。"""
    from tts_service.playback import StreamPlayer

    plugin.start(warmup=not args.no_warmup)
    pb_cfg = plugin.config.playback
    volume = args.volume if args.volume is not None else pb_cfg.volume
    device: int | str | None = (args.device or pb_cfg.device) or None
    player = StreamPlayer(volume=volume, device=device)
    try:
        session = plugin.open_stream(on_audio=player.write_chunk)
        session.feed_text(text)
        stats = session.close()  # flush 剩余文本 + 等生成完
        player.drain(timeout=600.0)  # 把剩余缓冲播完（时长与文本长度成正比）
        info = player.device_info or {}
        print(
            f"[stream] {stats.get('chunks_emitted')} 块 / "
            f"{stats.get('generated_audio_s')}s 音频，已播完"
            f"（设备: {info.get('name')}，欠载 {player.underruns} 次）",
            file=sys.stderr,
        )
    finally:
        player.close(drain=False)
        plugin.stop()
    return 0


def _stream_interactive(plugin: TtsPlugin, state: dict, text: str) -> None:
    """交互模式 :stream：一次流式合成 + 即时播放（播放器随播随关）。"""
    from tts_service.playback import StreamPlayer

    pb_cfg = plugin.config.playback
    device: int | str | None = (state.get("device") or pb_cfg.device) or None
    player = StreamPlayer(volume=state["volume"], device=device)
    try:
        session = plugin.open_stream(on_audio=player.write_chunk)
        session.feed_text(text)
        stats = session.close()
        player.drain(timeout=600.0)
        info = player.device_info or {}
        print(
            f"[stream] {stats.get('chunks_emitted')} 块 / "
            f"{stats.get('generated_audio_s')}s 音频，已播完"
            f"（设备: {info.get('name')}，欠载 {player.underruns} 次）"
        )
    except TtsError as exc:
        print(f"[流式失败] {type(exc).__name__}: {exc}")
    finally:
        player.close(drain=False)


def run_say(plugin: TtsPlugin, args: argparse.Namespace) -> int:
    text = " ".join(args.text).strip()
    if getattr(args, "stream", False):
        return _stream_say(plugin, args, text)
    plugin.start(warmup=not args.no_warmup)
    try:
        out = args.output or args.out
        path = plugin.synthesize(text, out_path=out)
    finally:
        plugin.stop()
    if args.play:
        # 必须等播完：进程退出会掐断异步播放
        print(f"[播放] {path}（等待播完…）", file=sys.stderr)
        _autoplay(path, volume=args.volume, wait=True)
    print(path)
    return 0


def run_interactive(plugin: TtsPlugin, args: argparse.Namespace) -> int:
    plugin.start(warmup=not args.no_warmup)
    pb_cfg = plugin.config.playback
    state = {
        "speaker": args.speaker or plugin.config.generation.speaker,
        "language": args.language or plugin.config.generation.language,
        "out": args.out,
        "max_new_tokens": args.max_new_tokens,
        "play": bool(args.play or pb_cfg.enabled),
        "volume": args.volume if args.volume is not None else pb_cfg.volume,
        "device": (args.device or pb_cfg.device) or None,
    }
    st = plugin.status()
    print(f"Qwen3-TTS 服务已就绪（{st.get('runtime_device')}，加载 {st.get('load_seconds')}s）")
    print_devices(plugin)
    print(_playback_device_line(state["device"]))
    if state["play"]:
        print(f"自动播放已开启（音量 {state['volume']}，:mute 关闭）")
    print("输入文本即合成；:help 查看命令，:q 退出。")

    while True:
        try:
            line = input("tts> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not line:
            continue
        if line.startswith(":"):
            if _handle_command(plugin, state, line):
                break
            continue
        try:
            path = plugin.synthesize(
                line,
                speaker=state["speaker"],
                language=state["language"],
                max_new_tokens=state["max_new_tokens"],
                out_path=state["out"],
            )
            print(f"→ {path}")
            if state["play"]:
                _autoplay(path, volume=state["volume"], wait=False)
                print("[播放] 播放中（:stop 停止，再次合成会自动切换）")
        except NotReadyError as exc:
            print(f"[未就绪] {exc}")
        except SynthesisError as exc:
            print(f"[生成失败] {exc}")
        except TtsError as exc:
            print(f"[错误] {type(exc).__name__}: {exc}")

    _stop_playback()
    plugin.stop()
    print("已退出。")
    return 0


def _handle_command(plugin: TtsPlugin, state: dict, line: str) -> bool:
    """返回 True 表示要退出。"""
    parts = line[1:].split(maxsplit=1)
    cmd = parts[0].lower() if parts else ""
    arg = parts[1].strip() if len(parts) > 1 else ""

    if cmd in {"q", "quit", "exit"}:
        return True
    if cmd in {"help", "h", "?"}:
        print(HELP_TEXT)
    elif cmd == "speaker":
        if not arg:
            print(f"当前音色: {state['speaker']}")
        else:
            speaker = arg.lower()
            available = plugin.engine.speakers
            if available and speaker not in available:
                print(f"未知音色 {speaker}；可用: {', '.join(available)}")
            else:
                state["speaker"] = speaker
                print(f"音色 → {speaker}")
    elif cmd in {"lang", "language"}:
        if not arg:
            print(f"当前语言: {state['language']}")
        else:
            state["language"] = arg
            print(f"语言 → {arg}")
    elif cmd == "out":
        state["out"] = arg or None
        print(f"输出目录 → {arg or '（配置默认）'}")
    elif cmd in {"tokens", "tokens_max", "max_new_tokens"}:
        try:
            state["max_new_tokens"] = int(arg)
            print(f"max_new_tokens → {state['max_new_tokens']}")
        except ValueError:
            print("需要一个整数")
    elif cmd == "play":
        if not arg:
            state["play"] = not state["play"]
        elif arg.lower() in {"on", "1", "true", "yes"}:
            state["play"] = True
        elif arg.lower() in {"off", "0", "false", "no"}:
            state["play"] = False
        else:
            print("用法: :play [on|off]")
            return False
        print(f"自动播放 → {'开' if state['play'] else '关'}")
    elif cmd == "mute":
        state["play"] = False
        _stop_playback()
        print("自动播放 → 关（已停止当前播放）")
    elif cmd == "stop":
        _stop_playback()
        print("已停止播放")
    elif cmd == "volume":
        try:
            vol = float(arg)
        except ValueError:
            print("用法: :volume <0~4>")
            return False
        if not 0.0 <= vol <= 4.0:
            print("音量需在 0~4")
            return False
        state["volume"] = vol
        print(f"音量 → {vol}")
    elif cmd == "stream":
        if not arg:
            print("用法: :stream <文本>（边生成边播）")
            return False
        _stream_interactive(plugin, state, arg)
    elif cmd == "device":
        if not arg:
            print(_playback_device_line(state["device"]))
        else:
            state["device"] = arg
            print(f"播放设备 → {arg}（下次流式播放生效；:devices 查清单，winsound 文件播放不选设备）")
    elif cmd == "config":
        print(json.dumps(plugin.describe(), ensure_ascii=False, indent=2))
    elif cmd == "status":
        print_status(plugin)
    elif cmd == "devices":
        print_devices(plugin)
    elif cmd == "jobs":
        n = int(arg) if arg.isdigit() else 10
        for job in plugin.jobs(n):
            print(
                f"  {job['job_id']}  {job['state']:<9} {job['speaker']:<9} "
                f"{job.get('audio_seconds')}s  {job.get('audio_path') or ''}"
            )
    elif cmd == "log":
        n = int(arg) if arg.isdigit() else 10
        for entry in plugin.logs(n):
            print(f"  [{entry.get('level')}] {entry.get('event')}: {entry.get('message')}")
    else:
        print(f"未知命令 :{cmd}（:help 查看帮助）")
    return False


def run_play_files(args: argparse.Namespace) -> int:
    """播放本地 wav，不加载模型、不读配置文件 —— 秒开，回放/试听用。"""
    from tts_service.playback import PlaybackError, play_file

    volume = args.play_volume if args.play_volume is not None else args.volume
    rc = 0
    for raw in args.wav:
        path = Path(raw)
        if not path.is_file():
            print(f"[播放失败] 文件不存在: {path}", file=sys.stderr)
            rc = 1
            continue
        try:
            print(f"[播放] {path}")
            play_file(path, wait=True, volume=volume)
        except PlaybackError as exc:
            print(f"[播放失败] {exc}", file=sys.stderr)
            rc = 1
    return rc


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    # play 子命令不需要模型与配置文件，放在插件构造之前处理
    if args.mode == "play":
        try:
            return run_play_files(args)
        except KeyboardInterrupt:
            print("\n已中断。", file=sys.stderr)
            return 130

    try:
        plugin = make_plugin(args)
    except (ConfigError, TtsError) as exc:
        # ConfigError 继承 ValueError 而非 TtsError，必须单列——
        # 否则配置错误会以 traceback 裸崩 exit 1，违反 §6 的退出码契约（实测踩过）
        print(f"[配置错误] {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2

    mode = args.mode or "interactive"
    try:
        if mode == "say":
            return run_say(plugin, args)
        if mode in {"interactive", "repl"}:
            return run_interactive(plugin, args)
        if mode == "status":
            plugin.start(warmup=False)
            try:
                print_status(plugin)
            finally:
                plugin.stop()
            return 0
        if mode == "devices":
            plugin.start(warmup=False)
            try:
                print_devices(plugin)
            finally:
                plugin.stop()
            return 0
    except BusyError as exc:
        print(f"[繁忙] {exc}", file=sys.stderr)
        return 3
    except JobTimeoutError as exc:
        print(f"[超时] {exc}", file=sys.stderr)
        return 4
    except JobCancelledError as exc:
        print(f"[已取消] {exc}", file=sys.stderr)
        return 5
    except TtsError as exc:
        print(f"[错误] {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\n已中断。", file=sys.stderr)
        return 130

    parser.print_help()
    return 1


if __name__ == "__main__":  # pragma: no cover
    os.environ.setdefault("PYTHONIOENCODING", "utf-8")
    sys.exit(main())
