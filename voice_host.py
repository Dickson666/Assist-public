"""voice 集成宿主侧：CLI 语音会话循环 + 两个常驻子进程的行协议客户端。

定位（v1，见 docs/development-progress.md 与 docs/config-reference.md 的 voice 段）：
- `/voice` 进入**语音会话循环**：按住 PTT 键说话 → 识别文本作为一条用户输入
  跑一轮 agent → 最终回复整段送 TTS 合成并播放 → 播完回监听；
- 语音输入 = `AsrProcess`：常驻子进程跑 voice-input 的 PTT 工具，解析其 stdout
  行协议（行前缀契约见 `voice/voice-input/INTEGRATION.md` §2.4，此处不复制其
  实现，只消费文档化契约）；
- 语音输出 = `TtsProcess`：常驻子进程跑 voice-output 的 TTS CLI 交互模式
  （`interactive --play`），握手（`服务已就绪`）/ 回执（`→ <path>.wav`）/ 退出
  （`:q`）契约见 `voice/voice-output/docs/host-integration.md`。

两个硬约束的落实：
- **主路径 stdlib-only**：torch 系依赖都在 voice/ 自己的环境里，本模块只 import
  标准库，用子进程 + 文本行协议对接；管道读写显式 `encoding="utf-8"`（两个
  voice 交付文档都标过的坑）；
- **进程常驻**（用户决策）：TTS 进程懒启动后存活整个 app 生命周期（冷加载
  26~38s 只付一次，`VoiceHost.shutdown()` 统一回收）；ASR 引擎常驻 2~3 GB，
  只在语音会话期间存活（进入会话拉起、退出回收），避免编码工作时白占内存。

播放时序（读 `tts_service/cli.py` 实证）：播报走交互模式的 **`:stream` 流式命令**
——服务侧 StreamSession 按句切块、Kokoro `max_batch=1` 贪心即发，**边合成边播放**；
`[stream] …已播完` 行是精确的"合成+播放全部结束"信号，宿主以它回到监听。
（整段合成落盘的 `speak()` 路径保留给烟测与备选：其 `→ path` 回执先于异步播放、
协议无播完信号，不适合做播报主路径。）

送 TTS 的文本先过 `clean_for_speech()`（Markdown 净化，2026-09）：模型偶尔仍会
输出 `**加粗**` / `# 标题` / 行内代码 / `[文字](链接)` 这类标记，TTS 会逐字念出来；
清洗只作用于**送 TTS 的副本**，控制台显示与 trace 记录保持原样。
"""

from __future__ import annotations

import contextlib
import json
import os
import queue
import re
import subprocess
import threading
import time
import tomllib
import wave
from dataclasses import dataclass
from typing import Callable, Iterator

from config import VoiceConfig


class VoiceHostError(Exception):
    """voice 宿主侧错误（子进程缺失、写入失败、进程死亡等）。"""


class VoiceTtsError(VoiceHostError):
    """TTS 单次合成失败（协议错误行 / 回执超时 / 进程退出）。"""


@dataclass
class AsrEvent:
    """一条 ASR 行协议事件：`result` = 最终识别文本；`status` = 过程提示。"""

    kind: str  # "result" | "status"
    text: str


@dataclass
class VoiceTurnOutcome:
    """一轮对话给语音循环的最小结果（由 chat.py 的 handle_message 产出）。

    voice_host 不 import chat（避免循环依赖），因此用这个中性数据类解耦：
    语音循环只关心"要播报什么文本"与"是否有挂起确认"。
    """

    response: str = ""
    pending_action_id: str | None = None


# ---------------------------------------------------------------------------
# ASR 行协议（契约来源：voice/voice-input/INTEGRATION.md §2.4 行前缀表）
# ---------------------------------------------------------------------------

_ASR_RESULT_PREFIX = "[识别结果] "
# 状态行前缀：`  segNN [...]` 分段明细按"非前缀行"兜底处理，不单列。
_ASR_STATUS_PREFIXES = (
    "[录音文件] ",
    "[唤醒] ",
    "[忽略] ",
    "[错误] ",
    "[提示] ",
    "[录音中...]",
    "[已提交]",
)


def parse_asr_line(line: str) -> AsrEvent | None:
    """把 ASR stdout 的一行解析成事件；不属于协议的行返回 None（忽略）。"""
    text = str(line or "").rstrip("\r\n")
    if not text:
        return None
    if text.startswith(_ASR_RESULT_PREFIX):
        return AsrEvent("result", text[len(_ASR_RESULT_PREFIX):].strip())
    for prefix in _ASR_STATUS_PREFIXES:
        if text.startswith(prefix):
            return AsrEvent("status", text)
    return None


# 直启模式下 mode → 脚本映射（与 voice.bat 的分发表一致）。
_ASR_SCRIPTS = {"ptt": "ptt_sensevoice.py", "kws": "kws_sensevoice.py"}


def asr_command(
    *,
    launcher: str,
    mode: str,
    ptt_key: str,
    python: str | None = None,
) -> tuple[list[str], str | None, dict[str, str]]:
    """构造 ASR 子进程的 (argv, cwd, 环境变量覆盖)。两种形态：

    - **voice.bat 形态**（`python` 为空）：`cmd /c voice.bat <mode>`，环境自包含
      （voice.bat 内部设置 PYTHONPATH / TMP / MODELSCOPE / 编码）；
    - **直启形态**（`python` 非空，依赖并入 venv）：`[<python>, <脚本>]` 直接
      运行，cwd=启动器所在目录（voice-input）。**不能**走 voice.bat——它的
      PYTHONPATH 会把旧 site-packages（CPU torch）遮蔽进 venv 进程。

    `--key` 是 PTT 专属参数（KWS 的 argparse 无此参数，传了会被拒收）。
    """
    launcher_abs = os.path.abspath(launcher)
    workdir = os.path.dirname(launcher_abs) or None
    env_extra: dict[str, str] = {"PYTHONIOENCODING": "utf-8"}
    if python:
        script = _ASR_SCRIPTS.get(mode)
        if script is None:
            raise VoiceHostError(f"不支持的 ASR 模式：{mode}")
        argv = [os.path.abspath(python), script]
        # 与 voice.bat / asr_service 自举同一指向（后者为 setdefault，不冲突）。
        env_extra["MODELSCOPE_CACHE"] = os.path.join(workdir or ".", "models")
        env_extra["MODELSCOPE_HOME"] = os.path.join(workdir or ".", ".modelscope")
    elif os.name == "nt" and launcher_abs.lower().endswith(".bat"):
        argv = ["cmd", "/c", launcher_abs, mode]
    else:
        argv = [launcher_abs, mode]
    if mode == "ptt":
        argv += ["--key", ptt_key]
    return argv, workdir, env_extra


def voice_input_config_path(launcher: str) -> str:
    """voice-input 配置文件（config.toml）的定位规则：启动器所在目录下。

    启动器只作目录锚点（voice.bat 本体可不存在），配置文件与它同目录——
    唤醒词读取与 `/voice config` 都靠这一条规则定位，改一处两边一致。
    """
    return os.path.join(os.path.dirname(os.path.abspath(launcher)), "config.toml")


def _read_toml_file(path: str) -> dict | None:
    """读一个小 TOML 文件；缺失 / 损坏返回 None（调用方降级展示，不抛错）。

    tomllib.TOMLDecodeError 是 ValueError 子类，与 OSError 一并捕获即可。
    """
    try:
        with open(path, "rb") as toml_file:
            return tomllib.load(toml_file)
    except (OSError, ValueError):
        return None


def _read_json_file(path: str) -> dict | None:
    """读一个小 JSON 文件；缺失 / 解析失败 / 顶层不是对象返回 None（降级展示）。"""
    try:
        with open(path, "r", encoding="utf-8") as json_file:
            data = json.load(json_file)
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _section_value(data: dict, section: str, key: str, default):
    """读 `data[section][key]`；段/键缺失或值是空白字符串时回退 default。

    "空串视为缺失"与 read_wake_word 对 keyword 的语义一致：voice 两侧配置里
    这些键的合法值都非空，空串只可能是占位或写错，不如展示默认值。
    """
    section_data = data.get(section)
    if not isinstance(section_data, dict):
        return default
    value = section_data.get(key)
    if value is None or (isinstance(value, str) and not value.strip()):
        return default
    return value


def read_wake_word(launcher: str, default: str = "小云小云") -> str:
    """从 voice-input 的 `config.toml` 读唤醒词（`[kws].keyword`），供横幅展示。

    宿主**不**向 `voice.bat kws` 传 `--word` / `--score`：唤醒词与置信度门槛
    的单一真源是 voice-input 自己的 config.toml（KWS.md §2），这里只读取用于
    提示文案。文件缺失/损坏/键缺失时回退默认值（该模型的训练词就是
    "小云小云"，命中率才有保障——见 KWS.md §1 关于非训练词的说明）。
    """
    data = _read_toml_file(voice_input_config_path(launcher))
    if data is None:
        return default
    word = str(data.get("kws", {}).get("keyword", "") or "").strip()
    return word or default


def voice_banner(
    mode: str,
    *,
    ptt_key: str,
    wake_word: str = "小云小云",
) -> str:
    """语音会话的用法横幅（按交互形态分文案）。"""
    if mode == "kws":
        return f"语音会话开始：说「{wake_word}」唤醒后直接说话，说完停顿约 1 秒；Ctrl+C 退出。"
    return f"语音会话开始：按住 {ptt_key.upper()} 说话，松手自动识别；Ctrl+C 退出。"


class AsrProcess:
    """voice-input PTT 工具的常驻子进程壳（stdout 行协议 → AsrEvent 流）。

    生命周期：`/voice` 进入会话时 `start()`，退出会话时 `stop()`——ASR 引擎
    常驻内存约 2~3 GB，只让它在语音会话期间存活。
    """

    def __init__(
        self,
        *,
        launcher: str,
        mode: str,
        ptt_key: str,
        python: str | None = None,
        stderr_log_path: str | None = None,
    ) -> None:
        self._launcher = launcher
        self._mode = mode
        self._ptt_key = ptt_key
        self._python = python
        self._stderr_log_path = stderr_log_path
        self._proc: subprocess.Popen[str] | None = None
        self._stderr_file = None

    def start(self) -> None:
        """拉起 PTT/KWS 子进程；关键路径不存在时抛 VoiceHostError。"""
        if self.is_running:
            return
        # 模式校验放在文件存在性之前：非法模式不必依赖本机文件即可失败。
        if self._mode not in ("ptt", "kws"):
            raise VoiceHostError(f"不支持的 ASR 模式：{self._mode}")
        launcher = os.path.abspath(self._launcher)
        if self._python:
            # 直启形态：解释器必须存在；启动器只作目录锚点（voice.bat 可不存在），
            # 校验对象是其所在目录。
            python_abs = os.path.abspath(self._python)
            if not os.path.isfile(python_abs):
                raise VoiceHostError(f"ASR 解释器不存在：{self._python}")
            workdir = os.path.dirname(launcher) or None
            if workdir and not os.path.isdir(workdir):
                raise VoiceHostError(f"ASR 工作目录不存在：{workdir}")
        else:
            # voice.bat 形态：启动器本体必须存在。
            if not os.path.exists(launcher):
                raise VoiceHostError(f"ASR 启动器不存在：{launcher}")
            workdir = os.path.dirname(launcher) or None
        argv, workdir, env_extra = asr_command(
            launcher=launcher,
            mode=self._mode,
            ptt_key=self._ptt_key,
            python=self._python or None,
        )
        env = {**os.environ, **env_extra}
        if self._stderr_log_path:
            os.makedirs(os.path.dirname(os.path.abspath(self._stderr_log_path)) or ".", exist_ok=True)
            # 追加写：多次会话的 funasr 日志连续留痕，便于排查。
            self._stderr_file = open(self._stderr_log_path, "ab")
        # `--key` 是 PTT 模式专属参数（KWS.md §2：kws 只有 --word/--score/
        # --device/--selftest），传给 kws 会被 argparse 拒收（实测秒退 exit 2）；
        # KWS 的唤醒词/门槛走 voice-input 自己的 config.toml，宿主不传参。
        # （argv 拼装规则收在 asr_command，两种形态见其 docstring。）
        self._proc = subprocess.Popen(  # noqa: S603 (argv 是内部拼装的白名单命令)
            argv,
            cwd=workdir,
            env=env,
            stdout=subprocess.PIPE,
            stderr=self._stderr_file or subprocess.DEVNULL,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )

    @property
    def is_running(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def events(self) -> Iterator[AsrEvent]:
        """逐行读取 stdout 并产出协议事件；进程退出（EOF）时迭代自然结束。"""
        if self._proc is None or self._proc.stdout is None:
            raise VoiceHostError("ASR 进程未启动。")
        for line in self._proc.stdout:
            event = parse_asr_line(line)
            if event is not None:
                yield event

    def stop(self) -> None:
        """回收子进程与管道；幂等。"""
        proc, self._proc = self._proc, None
        if proc is not None:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    with contextlib.suppress(subprocess.TimeoutExpired):
                        proc.wait(timeout=5)
            if proc.stdout is not None:
                proc.stdout.close()
        if self._stderr_file is not None:
            with contextlib.suppress(OSError):
                self._stderr_file.close()
            self._stderr_file = None


# ---------------------------------------------------------------------------
# TTS 行协议（契约来源：voice/voice-output/docs/host-integration.md + cli.py 实证）
# ---------------------------------------------------------------------------

class TtsLineProtocol:
    """TTS 交互模式行协议的纯逻辑（无 I/O，独立可测）。

    - 握手：任何含「服务已就绪」的行置 ready（cli.py 打印
      `Qwen3-TTS 服务已就绪（…）`，后续的音色/设备/提示行一律忽略）；
    - 播报（主路径）：发 `:stream <文本>` 行——服务侧按句边合成边播放，
      以 `[stream] …已播完` 统计行为精确结束信号；
    - 合成落盘（备选/烟测）：发一行裸文本，消费行直到 `→ <path>.wav` 回执
      或错误前缀行（此时不会有回执）；
    - EOF（feed(None)）与超时都视为失败。
    """

    READY_MARKER = "服务已就绪"
    RECEIPT_RE = re.compile(r"→\s*(\S+\.wav)")
    STREAM_DONE_RE = re.compile(r"\[stream\]")
    ERROR_PREFIXES = (
        "[生成失败] ",
        "[未就绪] ",
        "[错误] ",
        "[配置错误] ",
        "[繁忙] ",
        "[超时] ",
        "[流式失败] ",
    )

    def __init__(self) -> None:
        self.ready = threading.Event()
        self._lines: "queue.Queue[str | None]" = queue.Queue()

    def feed(self, line: str | None) -> None:
        """喂入服务侧一行输出；None 表示 stdout EOF（进程退出）。"""
        if line is not None and self.READY_MARKER in line:
            self.ready.set()
        self._lines.put(line)

    def wait_ready(self, timeout: float) -> bool:
        return self.ready.wait(timeout)

    def _consume_until(
        self,
        *,
        timeout: float,
        done: Callable[[str], bool],
    ) -> str:
        """消费行直到 done(line) 命中；错误前缀行 / EOF / 超时抛 VoiceTtsError。"""
        deadline = time.monotonic() + max(0.0, timeout)
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise VoiceTtsError(f"TTS 等待超时（{timeout:g}s）。")
            try:
                raw = self._lines.get(timeout=remaining)
            except queue.Empty:
                raise VoiceTtsError(f"TTS 等待超时（{timeout:g}s）。") from None
            if raw is None:
                raise VoiceTtsError("TTS 进程已退出。")
            if done(raw):
                return raw
            if raw.startswith(self.ERROR_PREFIXES):
                raise VoiceTtsError(raw.strip())
            # 其余行（回显、状态、提示）忽略，继续等。

    def stream(self, text: str, *, timeout: float, write: Callable[[str], None]) -> str:
        """`:stream <文本>`：返回 `[stream] …已播完` 统计行（合成+播放全结束）。"""
        line = " ".join(str(text).split())
        if not line:
            raise VoiceTtsError("TTS 待播报文本为空。")
        write(f":stream {line}")
        return self._consume_until(timeout=timeout, done=self.STREAM_DONE_RE.search)

    def request(self, text: str, *, timeout: float, write: Callable[[str], None]) -> str:
        """发送一行文本并等待 `→ path` 回执，返回 wav 绝对路径（合成落盘路径）。"""
        line = " ".join(str(text).split())
        if not line:
            raise VoiceTtsError("TTS 待合成文本为空。")
        write(line)
        raw = self._consume_until(timeout=timeout, done=self.RECEIPT_RE.search)
        return self.RECEIPT_RE.search(raw).group(1)


class TtsProcess:
    """voice-output TTS CLI 交互模式的常驻子进程壳。

    常驻策略（用户决策）：懒启动、跨 `/voice` 会话复用、app 退出时统一回收；
    冷加载 26~38s 只在进程生命周期内付一次。
    """

    def __init__(
        self,
        *,
        python: str,
        config_path: str,
        workdir: str | None = None,
        startup_timeout_s: float = 180.0,
        synth_timeout_s: float = 180.0,
        stderr_log_path: str | None = None,
    ) -> None:
        self._python = python
        self._config_path = config_path
        self._workdir = workdir
        self._startup_timeout_s = startup_timeout_s
        self._synth_timeout_s = synth_timeout_s
        self._stderr_log_path = stderr_log_path
        self._protocol = TtsLineProtocol()
        self._proc: subprocess.Popen[str] | None = None
        self._stderr_file = None
        self._reader: threading.Thread | None = None

    def start(self) -> None:
        """拉起 `interactive --play` 子进程并启动 stdout 读取线程。"""
        if self.is_running:
            return
        python = os.path.abspath(self._python)
        if not os.path.exists(python):
            raise VoiceHostError(f"TTS 解释器不存在：{python}")
        config_path = os.path.abspath(self._config_path)
        if not os.path.exists(config_path):
            raise VoiceHostError(f"TTS 服务配置不存在：{config_path}")
        workdir = self._workdir
        if not workdir:
            # 缺省推导：<voice-output>/.venv/Scripts/python.exe → <voice-output>。
            workdir = os.path.dirname(os.path.dirname(os.path.dirname(python)))
        if not os.path.isdir(workdir):
            raise VoiceHostError(f"TTS 工作目录不存在：{workdir}")
        env = dict(os.environ)
        # 直调 python -m（不经 tts.bat），必须自带编码契约（host-integration §7.1）。
        env["PYTHONIOENCODING"] = "utf-8"
        if self._stderr_log_path:
            os.makedirs(os.path.dirname(os.path.abspath(self._stderr_log_path)) or ".", exist_ok=True)
            self._stderr_file = open(self._stderr_log_path, "ab")
        argv = [
            python,
            "-m",
            "tts_service.cli",
            "--config",
            config_path,
            # `--play` 是主解析器全局参数，必须写在子命令之前：
            # `interactive --play` 会被子解析器拒收（exit 2，实测踩过）。
            "--play",
            "interactive",
        ]
        self._proc = subprocess.Popen(  # noqa: S603 (argv 内部拼装)
            argv,
            cwd=workdir,
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self._stderr_file or subprocess.DEVNULL,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
        self._reader = threading.Thread(
            target=self._read_stdout, name="voice-tts-reader", daemon=True
        )
        self._reader.start()

    def _read_stdout(self) -> None:
        proc = self._proc
        if proc is None or proc.stdout is None:
            return
        try:
            for line in proc.stdout:
                self._protocol.feed(line.rstrip("\r\n"))
        except (OSError, ValueError):
            pass
        finally:
            self._protocol.feed(None)  # EOF 哨兵：请求侧立即失败而不是干等超时。

    @property
    def is_running(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def wait_ready(self, timeout: float | None = None) -> bool:
        """等待握手行；进程在等待期间退出时立即返回 False。"""
        effective = timeout if timeout is not None else self._startup_timeout_s
        deadline = time.monotonic() + effective
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return False
            if self._proc is not None and self._proc.poll() is not None:
                return False
            if self._protocol.ready.is_set():
                return True
            if self._protocol.wait_ready(min(remaining, 0.5)):
                return True

    def speak_stream(self, text: str) -> str:
        """流式播报一段文本（服务侧按句边合成边播放），阻塞到播放结束。

        返回 `[stream] …已播完` 统计行——它是精确的完成信号，宿主无需再估算
        播放时长。超时上限 = `synth_timeout_s`（合成兜底）+ 按文本长度放大的
        播放余量（粗估下限语速 ≈2 字/秒；完成判定以统计行为准，估算只影响
        最坏情况下的等待上限）。
        """
        if not self.is_running:
            raise VoiceHostError("TTS 进程未运行。")
        timeout = self._synth_timeout_s + len(text) / 2.0
        return self._protocol.stream(
            text,
            timeout=timeout,
            write=self._write_line,
        )

    def speak(self, text: str) -> str:
        """整段合成落盘（`→ path` 回执），返回 wav 绝对路径。

        合成与播放不重叠、且需要宿主自行等待播放结束（协议无播完信号），
        因此只作烟测与备选路径，播报主路径是 `speak_stream`。
        """
        if not self.is_running:
            raise VoiceHostError("TTS 进程未运行。")
        return self._protocol.request(
            text,
            timeout=self._synth_timeout_s,
            write=self._write_line,
        )

    def _write_line(self, line: str) -> None:
        proc = self._proc
        if proc is None or proc.stdin is None:
            raise VoiceHostError("TTS 进程未运行。")
        try:
            proc.stdin.write(line + "\n")
            proc.stdin.flush()
        except (OSError, ValueError) as exc:
            raise VoiceHostError(f"TTS 写入失败：{exc}") from exc

    def close(self) -> None:
        """写 `:q` 优雅退出；超时升级 terminate/kill。幂等。"""
        proc, self._proc = self._proc, None
        if proc is not None:
            if proc.poll() is None and proc.stdin is not None:
                try:
                    proc.stdin.write(":q\n")
                    proc.stdin.flush()
                except (OSError, ValueError):
                    pass
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.terminate()
                    try:
                        proc.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        with contextlib.suppress(subprocess.TimeoutExpired):
                            proc.wait(timeout=5)
            if proc.stdin is not None:
                with contextlib.suppress(OSError, ValueError):
                    proc.stdin.close()
            if proc.stdout is not None:
                proc.stdout.close()
        reader, self._reader = self._reader, None
        if reader is not None:
            reader.join(timeout=2)
        if self._stderr_file is not None:
            with contextlib.suppress(OSError):
                self._stderr_file.close()
            self._stderr_file = None


# ---------------------------------------------------------------------------
# 文本切分与播放等待
# ---------------------------------------------------------------------------

# 单条播报文本上限（字符）：一条 = 一次 `:stream` 往返；上限的作用是约束单次
# 失败的爆炸半径与超时余量——按句流式在服务侧内部完成，条内句子可任意多。
_TTS_MAX_CHARS = 300
_TTS_SPLIT_ENDINGS = "。！？!?；;…"

# ---- TTS 前的 Markdown 净化规则（只去标记，不动正文） ----
_FENCE = re.compile(r"```.*?(?:```|$)", re.S)  # 含未闭合围栏（回复被截断时）
_IMAGE = re.compile(r"!\[([^\]]*)\]\([^)]*\)")
_LINK = re.compile(r"\[([^\]]+)\]\([^)]*\)")
_URL = re.compile(r"<?(?:https?://|www\.)\S+>?")
_HTML_TAG = re.compile(r"</?[A-Za-z][A-Za-z0-9]*(?:\s[^>]*)?>")
_INLINE_CODE = re.compile(r"`+([^`]*)`+")
_ESCAPE = re.compile(r"\\([\\`*_{}\[\]()#+\-.!>])")
_STRONG3 = re.compile(r"\*{3}(.+?)\*{3}", re.S)
_STRONG = re.compile(r"\*{2}(.+?)\*{2}", re.S)
# 单星号斜体：两侧不挨数字，避免把 `2*3*4` 这类算式吃掉。
_EM_STAR = re.compile(r"(?<!\d)\*(?!\s)([^*\n]+?)(?<!\s)\*(?!\d)")
_STRONG_U = re.compile(r"__(.+?)__", re.S)
_STRIKE = re.compile(r"~~(.+?)~~", re.S)
# 单下划线斜体只在**词边界**识别：`a_b_c` / `voice_host.py` 这类标识符必须原样保留。
_EM_U = re.compile(r"(?<![\w])_(?!\s)([^_\n]+?)(?<!\s)_(?![\w])")
_ASTERISK_RUN = re.compile(r"\*{2,}")
_UNDERSCORE_RUN = re.compile(r"_{2,}")
_TILDE_RUN = re.compile(r"~{2,}")
_HRULE = re.compile(r"^\s{0,3}(?:[-*_]\s*){3,}$")
_HEADING = re.compile(r"^\s{0,3}#{1,6}\s*")
_QUOTE = re.compile(r"^\s{0,3}>\s?")
_BULLET = re.compile(r"^\s{0,3}[-*+]\s+")


def clean_for_speech(text: str) -> str:
    """TTS 前的 Markdown 净化：去掉"念出来是噪音"的标记，正文一字不改。

    voice 模式的系统提示词只是**劝导**模型别用 Markdown，模型仍会偶尔输出
    `**加粗**`、`# 标题`、行内代码、`[文字](链接)`，而 TTS 会逐字念出来（服务侧只按
    句切分，不做语义处理）。这里做**最小必要**清理，不实现 Markdown 解析器：

    - 代码块整块丢弃（念代码没有意义；控制台上仍按原样显示）；
    - 行内代码 / 加粗 / 斜体：去标记、留内容；
    - 链接留文字、图片留替代文字、裸 URL 丢弃（念不出来）；
    - 行首的 `#` / `>` / `-` `*` `+` 与分隔线去掉；有序号 `1.` 保留（读起来自然）；
    - 表格竖线换成空格。

    刻意不做的：不把数字/单位口语化、不做长度截断、不处理表情符号——那些属于
    "改写"而不是"去噪"，需要规格再动。清洗**幂等**且不动换行/空白，单行化与切句
    仍由 `split_for_tts` 负责。
    """
    cleaned = str(text or "")
    if not cleaned:
        return ""
    cleaned = _FENCE.sub(" ", cleaned)
    cleaned = _IMAGE.sub(r"\1", cleaned)
    cleaned = _LINK.sub(r"\1", cleaned)
    cleaned = _URL.sub(" ", cleaned)
    cleaned = _HTML_TAG.sub(" ", cleaned)
    cleaned = _INLINE_CODE.sub(r"\1", cleaned)
    cleaned = _ESCAPE.sub(r"\1", cleaned)
    cleaned = _STRONG3.sub(r"\1", cleaned)
    cleaned = _STRONG.sub(r"\1", cleaned)
    cleaned = _EM_STAR.sub(r"\1", cleaned)
    cleaned = _STRONG_U.sub(r"\1", cleaned)
    cleaned = _STRIKE.sub(r"\1", cleaned)
    cleaned = _EM_U.sub(r"\1", cleaned)
    cleaned = _ASTERISK_RUN.sub(" ", cleaned)
    cleaned = _UNDERSCORE_RUN.sub(" ", cleaned)
    cleaned = _TILDE_RUN.sub(" ", cleaned)

    lines: list[str] = []
    for raw in cleaned.splitlines():
        line = raw.replace("|", " ")  # 表格竖线先换成空格
        if _HRULE.match(line):  # 分隔线（含表格分隔行 `| --- | --- |`）整行丢弃
            continue
        line = _HEADING.sub("", line)
        line = _QUOTE.sub("", line)
        line = _BULLET.sub("", line)
        lines.append(line.rstrip())
    return "\n".join(lines).strip()


def split_for_tts(text: str, max_chars: int = _TTS_MAX_CHARS) -> list[str]:
    """把任意回复文本切成"单行、短"的合成序列。

    先折叠换行/连续空白（交互协议一行一条），再按强标点切句、贪心打包到
    max_chars 内；无标点的超长片段硬切。返回的每段都非空。
    """
    collapsed = " ".join(str(text or "").split())
    if not collapsed:
        return []
    # 先按强标点切成带标点的片段（标点跟随前句，保持韵律）。片段保留原始空白
    # （折叠后的空格），打包时原样拼接——否则英文句子会被拼成 "Hello.World"。
    pieces: list[str] = []
    start = 0
    for index, char in enumerate(collapsed):
        if char in _TTS_SPLIT_ENDINGS:
            piece = collapsed[start : index + 1]
            if piece.strip():
                pieces.append(piece)
            start = index + 1
    tail = collapsed[start:]
    if tail.strip():
        pieces.append(tail)
    # 贪心打包：相邻片段能塞进同一条就合并，减少回执往返与逐段播放余量开销。
    chunks: list[str] = []
    for piece in pieces:
        if chunks and len(chunks[-1]) + len(piece) <= max_chars:
            chunks[-1] += piece
        elif len(piece) <= max_chars:
            chunks.append(piece)
        else:
            # 无标点超长：硬切。
            for offset in range(0, len(piece), max_chars):
                chunks.append(piece[offset : offset + max_chars])
    return [chunk.strip() for chunk in chunks if chunk.strip()]


def wav_play_seconds(path: str | None) -> float | None:
    """从 wav 头读精确时长（秒）；无法解析（非 wav / 不存在）返回 None。

    当前仅供烟测校验合成产物；播报主路径的完成信号是 `[stream] …已播完` 行，
    不再依赖时长估算。
    """
    if not path:
        return None
    try:
        with contextlib.closing(wave.open(path, "rb")) as wav_file:
            rate = wav_file.getframerate()
            frames = wav_file.getnframes()
    except Exception:
        # wave 对非法头会抛多种异常（wave.Error / EOFError / OSError），
        # 这里是尽力而为的校验，任何解析失败都如实返回 None。
        return None
    if rate <= 0:
        return None
    return frames / float(rate)


# ---------------------------------------------------------------------------
# 语音会话循环
# ---------------------------------------------------------------------------

# 语音确认映射词（子串匹配，先判确认后判拒绝）；v1 最小集，宁缺勿滥——
# "不"单独成词误伤面太大（"我想不到了"），只收多字词。
VOICE_CONFIRM_WORDS = ("确认", "确定", "同意", "是的", "好的", "可以", "没问题")
VOICE_REJECT_WORDS = ("取消", "拒绝", "不要", "不用", "算了", "放弃")
VOICE_REPROMPT = "没听清。请说：确认，或者取消。"
VOICE_CONFIRM_PROMPT = "工具调用等待确认。请说：确认，或者取消。"


def _match_confirmation(text: str) -> str | None:
    """把一句识别文本归类为 confirm / reject / None（未命中）。"""
    compact = "".join(text.split())
    if not compact:
        return None
    if any(word in compact for word in VOICE_CONFIRM_WORDS):
        return "confirm"
    if any(word in compact for word in VOICE_REJECT_WORDS):
        return "reject"
    return None


def _speak_turn(tts, text: str, printer: Callable[[str], None]) -> None:
    """把一段回复送 TTS 流式播报；单段失败降级为文字（回复已在控制台显示）。

    送合成前先过 `clean_for_speech`：模型偶尔仍会输出 Markdown 标记，TTS 会照念；
    **只清洗送 TTS 的副本**，控制台显示与 trace 记录保持原样。清洗后为空（例如回复
    整段都是代码块）则静默跳过——此时正文已在控制台上可读。

    `speak_stream` 阻塞到 `[stream] …已播完`——合成与播放流水线化（按句边生成
    边播）发生在服务侧 StreamSession 内部，宿主回到监听时音频必然已放完。
    """
    if tts is None:
        return
    for chunk in split_for_tts(clean_for_speech(text)):
        try:
            tts.speak_stream(chunk)
        except VoiceHostError as exc:  # 含 VoiceTtsError 子类
            printer(f"  [TTS] 播报失败：{exc}")
            return


def run_voice_loop(
    *,
    asr,
    tts,
    turn_handler: Callable[[str], "VoiceTurnOutcome | None"],
    printer: Callable[[str], None] = print,
) -> None:
    """语音会话主循环（单线程；asr/tts 可注入假实现测试）。

    流程：读 ASR 事件 → 状态行回显 / 识别文本交给 `turn_handler` 跑一轮 →
    有挂起确认则进入语音确认子状态 → 否则播报最终回复。

    异常约定：
    - `KeyboardInterrupt` 由调用方处理（chat.py 的 REPL 会把 Ctrl+C 当作退出
      整个 app，语音循环必须让自己的退出语义停在会话层）；
    - `EOFError`（识别文本是 /quit）原样上抛 → REPL 退出整个应用。
    """
    pending_action_id: str | None = None
    for event in asr.events():
        if event.kind == "status":
            printer(f"  [语音] {event.text}")
            continue
        text = event.text.strip()
        if not text:
            continue
        # 语音确认子状态：不跑 agent，只映射 /confirm 或 /reject。
        if pending_action_id is not None:
            verdict = _match_confirmation(text)
            if verdict is None:
                printer(f"  [语音] {text}")
                _speak_turn(tts, VOICE_REPROMPT, printer)
                continue
            command = (
                f"/confirm {pending_action_id}"
                if verdict == "confirm"
                else f"/reject {pending_action_id}"
            )
            pending_action_id = None
            outcome = turn_handler(command)
            if outcome is not None and outcome.response.strip():
                _speak_turn(tts, outcome.response, printer)
            continue

        try:
            outcome = turn_handler(text)
        except EOFError:
            raise
        if outcome is None:
            # 斜杠命令等无回复路径：控制台已显示结果，语音侧静默。
            continue
        if outcome.pending_action_id:
            pending_action_id = outcome.pending_action_id
            printer(f"  [语音] 等待语音确认（/confirm {pending_action_id}）")
            _speak_turn(tts, VOICE_CONFIRM_PROMPT, printer)
            continue
        if outcome.response.strip():
            _speak_turn(tts, outcome.response, printer)


# ---------------------------------------------------------------------------
# /voice 命令宿主（进程生命周期 + 配置）
# ---------------------------------------------------------------------------

class VoiceHost:
    """`/voice` 命令的宿主：持有 voice 配置、两个子进程与 turn 回调。

    由 chat.py 的 main() 构造并注入 handle_message；本类不认识 harness，
    只通过 `turn_handler(text) -> VoiceTurnOutcome | None` 回调驱动一轮对话。
    """

    def __init__(
        self,
        *,
        config: VoiceConfig,
        turn_handler: Callable[[str], "VoiceTurnOutcome | None"],
        log_dir: str = "logs",
        mode_router=None,
        printer: Callable[[str], None] = print,
    ) -> None:
        self._config = config
        self._turn_handler = turn_handler
        self._log_dir = log_dir
        self._mode_router = mode_router
        self._printer = printer
        self._tts: TtsProcess | None = None

    def handle_command(self, message: str) -> None:
        """/voice 分发：`/voice` 或 `/voice on` 进入语音会话（阻塞直至 Ctrl+C）；
        `/voice config` 只读打印当前生效配置。

        config 分支**刻意不做 enabled 门禁**：语音没开时恰恰最需要看配置
        （诊断"为什么没生效"），而且它是纯读操作，不会碰任何子进程。
        """
        parts = message.split(maxsplit=1)
        sub = parts[1].strip().lower() if len(parts) > 1 else "on"
        if sub in {"off", "stop"}:
            self._printer("语音会话独占终端：进入后按 Ctrl+C 退出回文字模式。")
            return
        if sub == "config":
            self._print_config()
            return
        if sub not in {"on", "start", ""}:
            self._printer("用法：/voice [on|config]")
            return
        self.run_session()

    def _print_config(self) -> None:
        """/voice config：打印当前生效的语音配置（只读视图，懒读取、逐侧降级）。

        为什么要在这里汇总：语音个性化散在三份配置里（config.json 的 `voice`
        段 / voice-input 的 config.toml / TTS 的 service-kokoro.json），格式与
        生效时机各不相同，此前没有一个"看当前生效值"的入口。本命令在触发时
        **才读**两侧文件（VoiceHost 构造时不读，不拖慢启动），任何一侧读不到
        都降级展示并继续——本命令的定位是"看现状"，文件坏了也要能看到其余配置。

        两侧降级语义不同（照实展示，不编造）：
        - config.toml 缺失/损坏时，voice-input 真的会整体回退内置默认
          （voice_config._DEFAULTS），因此照实展示默认值；
        - TTS 服务配置缺失/损坏时 TtsProcess 启动即失败（播报降级为纯文字），
          不存在"默认生效值"，故只给降级提示、不列假值；文件在但键缺失时
          展示"（未设置）"。
        """
        printer = self._printer
        config = self._config
        printer("语音配置（当前生效值；各文件的生效时机见 docs/config-reference.md §voice）：")
        printer("开关与入口（config.json 的 voice 段）：")
        printer(f"  enabled = {config.enabled}")
        printer(f"  asr_mode = {config.asr_mode}（ptt=按键说话 / kws=唤醒词）")
        printer(f"  asr_ptt_key = {config.asr_ptt_key}")
        printer(f"  唤醒词 = {read_wake_word(config.asr_launcher)}")
        printer("识别（voice/voice-input/config.toml）：")
        asr_data = _read_toml_file(voice_input_config_path(config.asr_launcher))
        if asr_data is None:
            printer("  配置文件未找到，使用内置默认。")
            asr_data = {}
        printer(f"  language = {_section_value(asr_data, 'pipeline', 'language', 'auto')}")
        printer(f"  device = {_section_value(asr_data, 'engine', 'device', 'auto')}")
        printer(f"合成（TTS 服务配置 {config.tts_config}）：")
        tts_data = _read_json_file(config.tts_config)
        if tts_data is None:
            printer("  配置文件未找到或不可读（进入语音会话时 TTS 将降级为纯文字）。")
            tts_data = {}
        unset = "（未设置）"
        printer(f"  backend = {_section_value(tts_data, 'model', 'backend', unset)}")
        printer(f"  speaker = {_section_value(tts_data, 'generation', 'speaker', unset)}")
        printer(f"  language = {_section_value(tts_data, 'generation', 'language', unset)}")
        printer(f"  sample_rate = {_section_value(tts_data, 'audio', 'sample_rate', unset)}")
        printer("超时（config.json 的 voice 段）：")
        printer(f"  tts_startup_timeout_s = {config.tts_startup_timeout_s}")
        printer(f"  tts_synth_timeout_s = {config.tts_synth_timeout_s}")
        printer("模式：voice 模式的提示词与工具名单（tool_names）见 /mode voice。")

    def run_session(self) -> None:
        """一次完整的语音会话：切 voice 模式 → 确保 TTS → 拉起 ASR → 循环 → 回收。"""
        if not self._config.enabled:
            self._printer("语音功能未启用：在 config.json 的 voice 段设置 enabled=true。")
            return
        asr: AsrProcess | None = None
        previous_mode: str | None = None
        try:
            tts = self._ensure_tts()
            previous_mode = self._switch_to_voice_mode()
            asr = self._start_asr()
            self._printer(
                voice_banner(
                    self._config.asr_mode,
                    ptt_key=self._config.asr_ptt_key,
                    wake_word=read_wake_word(self._config.asr_launcher),
                )
            )
            if tts is None:
                self._printer("（TTS 不可用：回复仅文字显示）")
            else:
                self._printer("（首次识别/合成含模型加载，会明显偏慢）")
            run_voice_loop(
                asr=asr,
                tts=tts,
                turn_handler=self._turn_handler,
                printer=self._printer,
            )
        except KeyboardInterrupt:
            self._printer("")
        except VoiceHostError as exc:
            self._printer(f"语音会话结束：{exc}")
        finally:
            if asr is not None:
                asr.stop()
            if previous_mode is not None:
                self._restore_mode(previous_mode)
        self._printer("已退出语音会话。")

    def _switch_to_voice_mode(self) -> str | None:
        """进入语音会话前切到 voice 模式（只改内存指针），返回原模式名供恢复。

        语音对话的语气 / 边界 / 工具名单按 voice 模式装配；配置里没有 voice
        模式（`switch` 抛 ValueError）时保持当前模式继续，语音循环仍可用。
        """
        router = self._mode_router
        if router is None or router.current_name == "voice":
            return None
        previous = router.current_name
        try:
            router.switch("voice")
        except ValueError:
            self._printer("（未配置 voice 模式，沿用当前模式装配）")
            return None
        self._printer("已切换到 voice 模式（退出语音会话时恢复）。")
        return previous

    def _restore_mode(self, name: str) -> None:
        """退出语音会话后恢复进入前的模式（指针切换，下一轮生效）。"""
        try:
            self._mode_router.switch(name)
        except ValueError:
            return
        self._printer(f"已恢复模式：{name}。")

    def _start_asr(self) -> AsrProcess:
        asr = AsrProcess(
            launcher=self._config.asr_launcher,
            mode=self._config.asr_mode,
            ptt_key=self._config.asr_ptt_key,
            # 非空 = 依赖并入 venv 的直启形态（GPU 识别）；空 = voice.bat 形态。
            python=self._config.asr_python or None,
            stderr_log_path=os.path.join(self._log_dir, "voice_asr.stderr.log"),
        )
        asr.start()
        return asr

    def _ensure_tts(self) -> TtsProcess | None:
        """取一个可用的 TTS 进程：复用存活的；否则冷启动 + 握手。失败降级 None。"""
        if self._tts is not None and self._tts.is_running and self._tts.wait_ready(0.1):
            return self._tts
        if self._tts is not None:
            # 进程已死（显存被占、崩溃等）：先收尾再重建，不留半死进程。
            self._tts.close()
            self._tts = None
        try:
            tts = TtsProcess(
                python=self._config.tts_python,
                config_path=self._config.tts_config,
                startup_timeout_s=self._config.tts_startup_timeout_s,
                synth_timeout_s=self._config.tts_synth_timeout_s,
                stderr_log_path=os.path.join(self._log_dir, "voice_tts.stderr.log"),
            )
            tts.start()
        except VoiceHostError as exc:
            self._printer(f"TTS 启动失败：{exc}（语音回复降级为文字）")
            return None
        except OSError as exc:
            self._printer(f"TTS 启动失败：{exc}（语音回复降级为文字）")
            return None
        self._printer(
            f"TTS 模型加载中（最多等待 {self._config.tts_startup_timeout_s}s，"
            "冷启动约 30s、仅首次）…"
        )
        if not tts.wait_ready():
            tts.close()
            self._printer("TTS 握手超时（进程已退出或未就绪），语音回复降级为文字。")
            return None
        self._tts = tts
        return tts

    def shutdown(self) -> None:
        """回收常驻 TTS 进程（app 退出路径调用；ASR 已按会话回收）。"""
        if self._tts is not None:
            self._tts.close()
            self._tts = None
