"""确定性验收器（M3，AGENTS.md §5 / §6 / §9）。

回答"做完没"（§9）：任务自然 final 后，按 ``TaskContract.verify`` 逐条执行
确定性检查——shell 命令（退出码 0 即通过）+ 产物断言（存在性 + 文本子串）。
全部通过才算 Verified；任一失败逐条收集**人读原因**（含命令序号 / 产物路径
定位），供任务内修复轮直接作为新输入（§6），不由模型口头声明完成。

硬边界：仅标准库、无 LLM 调用、无网络。单条命令超时 / 异常**不抛出**，
捕获为 ``passed=False`` 并记录进 failures（一条坏命令不拖垮整份报告）。
数据类风格与 JSON 往返约定对齐 ``agent/task_plan.py``（frozen dataclass +
``to_dict`` / ``from_dict``）。

产物路径语义：相对 ``workspace_root`` 的 POSIX 斜杠路径（AGENTS.md 硬约束，
两平台行为一致）。``contains`` 以读到文件为前提：文件不存在而契约又要求
包含子串时，无法确认包含，全部子串记入 ``missing_substrings`` 并计失败
（``must_exist=False`` 且 ``contains`` 为空时，"允许不存在"才真正成立）。
"""

from __future__ import annotations

import subprocess
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

from agent.child_env import child_env
from agent.task_plan import VerifySpec

# output_tail 的最大长度（字符数）：命令输出只保留尾部，防长输出撑爆上下文。
OUTPUT_TAIL_CHARS = 2000


@dataclass(frozen=True)
class CommandResult:
    """单条验收命令的确定性执行结果。"""

    # 原样记录的 shell 命令。
    command: str
    # 退出码；超时 / 异常导致未拿到退出码时为 -1。
    exit_code: int
    # 是否通过（退出码 0；超时 / 异常一律 False）。
    passed: bool
    # stdout+stderr 合并后的尾部（≤ OUTPUT_TAIL_CHARS 字符）。
    output_tail: str
    # 单条命令耗时（毫秒）。
    duration_ms: int

    def to_dict(self) -> dict:
        """转成可 JSON 序列化的 dict（用 ``asdict``，字段增删自动跟随）。"""
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict) -> "CommandResult":
        """从 dict 重建（缺失字段取默认值，JSON 往返无损）。"""
        return cls(
            command=payload.get("command", ""),
            exit_code=int(payload.get("exit_code", -1)),
            passed=bool(payload.get("passed", False)),
            output_tail=payload.get("output_tail", ""),
            duration_ms=int(payload.get("duration_ms", 0)),
        )


@dataclass(frozen=True)
class ArtifactResult:
    """单个产物断言的确定性检查结果（路径相对 workspace_root，POSIX 斜杠）。"""

    # 契约里写的相对路径（POSIX 斜杠，原样记录）。
    path: str
    # 产物（文件**或目录**）是否存在；2026-10 起目录同样算存在。
    exists: bool
    # contains 是否全部命中（contains 为空即无要求，恒 True）。
    contains_ok: bool
    # 未命中的子串（文件不存在且 contains 非空时 = 全部子串）。
    missing_substrings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        """转成可 JSON 序列化的 dict（用 ``asdict``，字段增删自动跟随）。"""
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict) -> "ArtifactResult":
        """从 dict 重建（缺失字段取默认值，JSON 往返无损）。"""
        return cls(
            path=payload.get("path", ""),
            exists=bool(payload.get("exists", False)),
            contains_ok=bool(payload.get("contains_ok", True)),
            missing_substrings=list(payload.get("missing_substrings") or []),
        )


@dataclass(frozen=True)
class VerifyReport:
    """一次 run_verify 的汇总：ok = 全部命令与产物断言通过（无 failures）。"""

    # 是否全部通过。
    ok: bool
    # 逐条命令结果（与 spec.commands 同序）。
    command_results: list[CommandResult] = field(default_factory=list)
    # 逐个产物结果（与 spec.artifacts 同序）。
    artifact_results: list[ArtifactResult] = field(default_factory=list)
    # 人读失败原因（每条含命令序号 / 产物路径定位）。
    failures: list[str] = field(default_factory=list)
    # 整次验收总耗时（毫秒）。
    duration_ms: int = 0

    def to_dict(self) -> dict:
        """转成可 JSON 序列化的 dict（嵌套结果类一并转换）。"""
        return {
            "ok": self.ok,
            "command_results": [item.to_dict() for item in self.command_results],
            "artifact_results": [item.to_dict() for item in self.artifact_results],
            "failures": list(self.failures),
            "duration_ms": self.duration_ms,
        }

    @classmethod
    def from_dict(cls, payload: dict) -> "VerifyReport":
        """从 dict 重建（嵌套结果自动还原，JSON 往返无损）。"""
        return cls(
            ok=bool(payload.get("ok", False)),
            command_results=[
                item if isinstance(item, CommandResult) else CommandResult.from_dict(item)
                for item in (payload.get("command_results") or [])
            ],
            artifact_results=[
                item if isinstance(item, ArtifactResult) else ArtifactResult.from_dict(item)
                for item in (payload.get("artifact_results") or [])
            ],
            failures=list(payload.get("failures") or []),
            duration_ms=int(payload.get("duration_ms", 0)),
        )


def _to_tail(*chunks: str | None) -> str:
    """合并若干输出片段，取尾部 ≤ OUTPUT_TAIL_CHARS 字符。"""
    combined = "".join(chunk or "" for chunk in chunks)
    return combined[-OUTPUT_TAIL_CHARS:]


def _decode_output(value: object) -> str:
    """把 TimeoutExpired 携带的输出归一为 str（text 模式下也可能是 bytes）。"""
    if value is None:
        return ""
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return str(value)


def _run_command(
    command: str, workspace_root: Path, timeout_seconds: float
) -> tuple[CommandResult, str | None]:
    """执行单条验收命令，永不抛出；返回 (结果, 失败原因或 None)。"""
    started = time.monotonic()
    try:
        completed = subprocess.run(
            command,
            shell=True,
            cwd=str(workspace_root),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            # 双侧钉 UTF-8（与 agent_tools/command_tools.py 同口径）：验收命令
            # 输出含中文/符号时，locale 默认编码（中文 Windows = GBK）会炸
            # reader 线程或产生乱码；子进程 stdio 同步钉 utf-8 保证回读一致。
            # 同时经 child_env() 剔除宿主机凭证：验收命令是任务契约里写死的，
            # 但同样是"模型可影响内容"的子进程，没有理由给它宿主机 key。
            env=child_env(),
            timeout=timeout_seconds,
        )
        duration_ms = int(round((time.monotonic() - started) * 1000))
        tail = _to_tail(completed.stdout, completed.stderr)
        passed = completed.returncode == 0
        failure = None if passed else (
            f"命令退出码非 0（exit={completed.returncode}）：{command}。"
        )
        return (
            CommandResult(
                command=command,
                exit_code=completed.returncode,
                passed=passed,
                output_tail=tail,
                duration_ms=duration_ms,
            ),
            failure,
        )
    except subprocess.TimeoutExpired as error:
        duration_ms = int(round((time.monotonic() - started) * 1000))
        tail = _to_tail(_decode_output(error.stdout), _decode_output(error.stderr))
        failure = (
            f"命令超时（>{timeout_seconds:g}s 被终止）：{command}。"
            f"输出尾部：{tail.strip() or '（无输出）'}"
        )
        return (
            CommandResult(
                command=command,
                exit_code=-1,
                passed=False,
                output_tail=tail,
                duration_ms=duration_ms,
            ),
            failure,
        )
    except Exception as error:  # noqa: BLE001 —— 单条命令异常不得拖垮整份报告
        duration_ms = int(round((time.monotonic() - started) * 1000))
        failure = f"命令执行异常（{type(error).__name__}: {error}）：{command}。"
        return (
            CommandResult(
                command=command,
                exit_code=-1,
                passed=False,
                output_tail="",
                duration_ms=duration_ms,
            ),
            failure,
        )


def _check_artifact(
    artifact, workspace_root: Path
) -> tuple[ArtifactResult, list[str]]:
    """检查单个产物断言，永不抛出；返回 (结果, 失败原因列表)。

    ``artifact`` 为 ``ArtifactCheck``（鸭子类型，避免循环依赖）。

    产物可以是**文件或目录**（2026-10 修正）：契约里"某交付目录必须存在"是合法
    且自然的意图，而此前一律按 ``is_file()`` 判定——目录恒为 False，于是一条
    ``must_exist=True`` 的目录断言**在任何情况下都无法通过**。真跑实测：一条这
    样的断言让任务把两个修复周期、共 79 步预算全耗在追一个"并不存在的问题"上，
    最终步数耗尽判失败（详见 ``docs/development-progress.md``）。

    ``contains`` 只对文件内容有意义：目录带非空 ``contains`` 属于**契约写错**。
    此时明确报"断言不适用"并指明是计划的问题，而不是伪装成"产物不存在"——后者
    会把模型引向"去修产物"，而那正是它改不动的东西。
    """
    relative = artifact.path
    # 契约路径是 POSIX 斜杠的相对路径；Path 接受 "/"，两平台一致。
    absolute = workspace_root / Path(relative)
    is_directory = absolute.is_dir()
    is_file = absolute.is_file()
    # 存在性判定：目录与文件同等对待（详见 docstring 的 2026-10 修正）。
    exists = is_directory or is_file
    missing: list[str] = []
    failures: list[str] = []

    if is_file:
        try:
            content = absolute.read_text(encoding="utf-8", errors="replace")
            missing = [needle for needle in artifact.contains if needle not in content]
        except OSError as error:
            # 读不了 = 无法确认包含，与"文件不存在"同等对待。
            exists = False
            failures.append(
                f"产物无法读取（{type(error).__name__}: {error}）：{relative}。"
            )
    elif is_directory and artifact.contains:
        # 契约错误：contains 只能断言文件内容。既不算"不存在"（那会引导模型去
        # 创建一个**已经存在**的目录），也不能悄悄放过（那会弱化验收强度）。
        missing = list(artifact.contains)
        failures.append(
            f"产物断言不适用：{relative} 是目录，contains 只能用于文件"
            f"（缺少子串 {missing!r}）；这是验收条件本身写错，应修正计划而非产物。"
        )

    if not exists:
        if artifact.must_exist:
            failures.append(f"产物不存在：{relative}（must_exist=True）。")
        if artifact.contains:
            # 文件缺失 / 不可读时无法确认任何子串，全部记为未命中。
            missing = list(artifact.contains)
            failures.append(
                f"产物无法检查包含（文件不存在）：{relative}，"
                f"缺少子串 {missing!r}。"
            )
    elif missing and not is_directory:
        failures.append(f"产物缺少子串：{relative}，缺少 {missing!r}。")

    result = ArtifactResult(
        path=relative,
        exists=exists,
        contains_ok=not missing,
        missing_substrings=missing,
    )
    return result, failures


def run_verify(
    spec: VerifySpec,
    *,
    workspace_root: str | Path = ".",
    command_timeout_seconds: float = 120.0,
) -> VerifyReport:
    """按 ``VerifySpec`` 执行全部确定性检查，返回汇总报告（永不抛出）。

    - commands 逐条 ``subprocess.run(shell=True, cwd=workspace_root)``，
      退出码 0 即通过；输出取 stdout+stderr 合并尾部 ≤ 2000 字符；
    - artifacts 逐个查存在性（``must_exist``）与文本子串（``contains``，
      utf-8 / errors="replace"）；
    - failures 逐条收集人读原因（含命令序号 / 产物路径定位）；
    - 单条命令超时 / 异常捕获为 passed=False，不影响其余检查。
    """
    root = Path(workspace_root)
    started = time.monotonic()
    command_results: list[CommandResult] = []
    artifact_results: list[ArtifactResult] = []
    failures: list[str] = []

    for index, command in enumerate(spec.commands, start=1):
        result, failure = _run_command(command, root, command_timeout_seconds)
        command_results.append(result)
        if failure:
            failures.append(f"命令 {index}/{len(spec.commands)} {failure}")

    for artifact in spec.artifacts:
        result, artifact_failures = _check_artifact(artifact, root)
        artifact_results.append(result)
        failures.extend(artifact_failures)

    duration_ms = int(round((time.monotonic() - started) * 1000))
    return VerifyReport(
        ok=not failures,
        command_results=command_results,
        artifact_results=artifact_results,
        failures=failures,
        duration_ms=duration_ms,
    )
