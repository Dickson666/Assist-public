"""命令工具：受控的本地 shell / 解释器执行入口（路线 A，2026-11 起两个工具）。

| 工具 | 静态权限 | 执行方式 | 风险分级 |
| --- | --- | --- | --- |
| `command` | local_write* | shell（Windows cmd.exe / POSIX sh） | **策略侧按命令内容动态计算**（`permission_for`） |
| `python_run` | LOCAL_WRITE | `shell=False`，argv 直投 | 恒 LOCAL_WRITE（工具描述如实声明其能力边界） |

* 静态档只用于展示与兜底；真正的执行档在授权时由 `_classify_shell_command`
  对整条命令计算：只读白名单段 → READ_ONLY；写入黑名单 / 再开一层 shell /
  提权 / git 非只读子命令 / 解析不出安全形态 → DESTRUCTIVE（用户确认后放行）；
  其余（python 前导、构建工具、未知命令）→ LOCAL_WRITE。
  旧设计（已删）是"模型在 command_read / command_write / command_danger 三档
  工具里自己选"，等于让模型申报风险，选错就靠工具间静默改道兜底——那张路由网
  （`_route_non_python_command` 等）已随本次合并删除。

为什么读用白名单、写用黑名单：只读命令集合小且稳定，白名单可枚举；而"可能写入"
的命令几乎无穷（各种构建/包管理工具），只能反过来列举明确危险的。两者的共同点是
都**先做静态校验、再执行**，静态校验挡住的是"明显不该跑的命令"，不等于沙箱。

关键设计不变量：
1. **风险档属于命令，不属于工具名**：`ToolPermissionPolicy` 经
   `CommandTool.permission_for(arguments)` 拿到本次调用的档位——DESTRUCTIVE
   一律等确认（`auto_allow_tools` 显式点名视为用户信任整档），READ_ONLY /
   LOCAL_WRITE 按 `auto_allow_permissions` 放行。分级器"看不清"（空命令/换行/
   拆词失败）时保守判 DESTRUCTIVE：遗漏必须是"多问一次"，不能是"放行"。
2. **两个工具的边界是机制边界**：`command` 走 shell（保留管道/重定向/glob 语义），
   `python_run` 走 argv 直投（免 shell 解释税 + 解释器归一化）。python 命令两者
   都可执行：经 `command` 会在写入路径改道 argv 直投（`_route_python_command`），
   经 `python_run` 直接走；`python_run` 收到非 Python 命令**拒绝并指向 command**，
   不再静默改道——"工具名=工具职责"必须可预测。
3. **前导可执行名归一化**（`_normalize_command_argv`）：`python` / `python3` /
   `pip` / `pytest` 在本机可能不存在或是 Windows Store 占位符（`exit 9009`），
   因此统一换成当前解释器（`sys.executable`）或 `python -m pip|pytest`。
   显式给出路径（`.venv/Scripts/python.exe`）时原样尊重 —— 那才是用户/项目
   真正想要的解释器。
4. **失败是数据不是异常**：命令跑起来后，非零退出码统一通过 `content` 里的
   `exit_code:` 与 `data["exit_code"]` 返回，`ToolResult` 仍是 success。
   只有"没能执行"（找不到命令、超时、命令被策略阻断）才抛 `ToolError`。
   这样模型既能区分"命令不存在"（换写法）与"命令跑了但失败"（看输出）。
5. **平台差异用"声明"而不是"翻译"**（`describe_shell_environment`）：两套 shell
   的语法无法可靠互译，翻译错了会静默改变语义，因此只把本机事实讲清楚。
6. **前导 `cd <目录> &&` 是"换 cwd"，不是 shell 链**（2026-10 保留）：`command`
   写入路径与 `python_run` 都会把它剥出来，过路径守卫校验后作为 cwd 使用
   （`_split_leading_cd`）；破坏性档原样交给 shell（cd 由 shell 处理），确认后
   混合链（`cd && python ... && rm ...`）整体执行——分级器把混合链送进破坏性档
   正是为了消灭"建议死循环"（历史实测：基线 5 轮里 19 次良性链被逼进危险档）。

相关文档：docs/config-reference.md（`tool_policy` / `workspace`）、
docs/development-progress.md（命令工具与 `python_run` 的归一化说明）。
"""

from __future__ import annotations

import os
import platform
import re
import shlex
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

from agent.child_env import child_env
from agent_tools.base import (
    BaseTool,
    ToolArguments,
    ToolError,
    ToolPermission,
    ToolResult,
    truncate_for_output,
)
from agent_tools.file_tools import WorkspacePathGuard
from agent_tools.registry import ToolRegistry


# 只读白名单：命令本身不修改工作区（也不应修改）。这是分级器
# （`_classify_segment`，经 `CommandTool.permission_for` 生效）判"这段是 READ_ONLY"
# 的唯一判据，因此新增条目要保守 —— 例如 `sed` 只在无 `-i` 时才是只读，但静态
# 校验无法看参数语义，只能靠"用户是否给它写权限"来兜底。
READ_ONLY_EXECUTABLES = {
    "cat",
    "cd",
    "echo",
    "find",
    "git",
    "head",
    "ls",
    "pwd",
    "rg",
    "sed",
    "tail",
    "wc",
}

# Python 相关前导名：出现在这里（或以前缀形式出现，见 _is_python_executable）就
# 归 `python_run` 管，`command` 的写入 / 只读路径一律拒绝（现存只有 `command`
# 与 `python_run` 两个命令工具，见模块 docstring 的不变量 2）。
PYTHON_EXECUTABLES = {
    "python",
    "python3",
    "pip",
    "pip3",
    "pytest",
    "py.test",
}

# `git` 在只读白名单里，因此必须额外限制子命令：只有这几个子命令是只读的。
# 分级器（`_classify_segment`）与段级校验（`_validate_read_only_command`）**都要**
# 检查—— 2026-09 修复：此前字符串路径漏检该限制，等于可放行 `git commit` /
# `git push` 等破坏性命令。
READ_ONLY_GIT_SUBCOMMANDS = {
    "branch",
    "diff",
    "log",
    "show",
    "status",
}

# 写入工具黑名单：这些命令要么能执行任意脚本/任意 shell（bash/sh/zsh/fish/perl/
# ruby/osascript），要么能提权或改权限（sudo/su/chmod/chown），要么直接破坏数据
# （rm/rmdir/dd/mkfs），要么把数据搬出工作区（ssh/scp/telnet/wget）。
# 拒绝它们等于强制模型走结构化工具；确实要跑这类命令，只能经分级器判成
# DESTRUCTIVE 档（当年叫 `command_danger`，2026-11 已合并进单一 `command`，
# 风险档由策略侧按命令内容计算）并由用户确认。
BLOCKED_WRITE_EXECUTABLES = {
    "bash",
    "chmod",
    "chown",
    "dd",
    "fish",
    "mkfs",
    "osascript",
    "perl",
    "rm",
    "rmdir",
    "ruby",
    "scp",
    "sh",
    "ssh",
    "sudo",
    "su",
    "telnet",
    "wget",
    "zsh",
}

# 破坏性 git 子命令：会改写工作区/历史/远端，只读或"可能写"的入口都不该执行它们。
BLOCKED_WRITE_GIT_SUBCOMMANDS = {
    "checkout",
    "clean",
    "commit",
    "merge",
    "pull",
    "push",
    "rebase",
    "reset",
    "restore",
}

# DESTRUCTIVE 档（当年叫 `command_danger`；现由分级器 `_classify_shell_command`
# 按命令内容判定，应配合用户确认）的阻断面刻意更小：它只挡住"打开一个任意
# shell / 提权"这两类"完全失去控制面"的动作，其余交给权限策略与用户确认。
# 挡得太死会让这一档失去存在意义（它本来就是给高危操作准备的出口）。
BLOCKED_DANGER_EXECUTABLES = {
    "bash",
    "fish",
    "osascript",
    "sh",
    "sudo",
    "su",
    "zsh",
}


# 现有两个命令工具（`command` / `python_run`）共用的参数 schema：统一 timeout /
# max_output_chars 语义，避免同一个"超时"在不同工具里默认值不同（模型会记住一套
# 并到处套用）。
COMMAND_PROPERTIES: dict[str, Any] = {
    "command": {
        "type": "string",
        "description": "需要执行的命令，使用类似shell的方式执行",
    },
    "timeout": {
        "type": "integer",
        "description": "超时时间，单位秒，默认 10，最大 60。",
    },
    "max_output_chars": {
        "type": "integer",
        "description": "最大返回字符数，默认 8000。",
    },
}


# ---- shell 通用入口（路线 A，2026-11）----
# 风险分级由【策略侧按命令内容计算】（ToolPermissionPolicy 经 permission_for
# 读取），不再由模型"选哪档工具"决定。模型只有两个执行工具：
#   command     —— shell 世界（经 shell 执行，支持管道/重定向/glob）
#   python_run  —— 代码世界（argv 直投，免 cmd.exe 转义税）
# 分级规则（_classify_shell_command）：逐段取前导可执行名——
#   命中"再开一层 shell/提权"名单或写入黑名单、git 非只读子命令、换行、
#   解析失败 → DESTRUCTIVE（需用户确认）
#   只读白名单（含 git 只读子命令、无改写参数）→ READ_ONLY
#   其余（python 前导、构建工具、未知命令）→ LOCAL_WRITE


# 再开一层 shell / 解释器的命令：整条控制面移交，参数里的任何东西都不再经过
# 本模块的校验（`cmd /c del ...` 的 del 藏在参数里，白名单黑名单都看不见），
# 因此按破坏性档处理、走用户确认。旧三档设计中 Windows 的 cmd/powershell 不在
# BLOCKED_DANGER_EXECUTABLES 里，写入档可放行 `cmd /c ...`——分级器补上这一洞。
_SHELL_SPAWNERS = {
    "cmd",
    "cmd.exe",
    "powershell",
    "powershell.exe",
    "pwsh",
    "pwsh.exe",
    "wsl",
    "wsl.exe",
}


def _classify_segment(executable: str, args: list[str]) -> ToolPermission:
    """按前导可执行名给单段命令定风险档（分级规则见模块 docstring）。"""
    if _is_python_executable(executable):
        # Python 命令走写入路径（校验后改道 argv 直投执行），与旧 python_run 同档。
        return ToolPermission.LOCAL_WRITE
    if executable in BLOCKED_DANGER_EXECUTABLES or executable in _SHELL_SPAWNERS:
        return ToolPermission.DESTRUCTIVE
    if executable in BLOCKED_WRITE_EXECUTABLES:
        # 旧设计里这些命令在写入档被"硬拒绝"（模型只能换思路或放弃）；
        # 合并后升为破坏性档：由用户确认后放行，比死路更有出口。
        return ToolPermission.DESTRUCTIVE
    if executable == "git" and args and args[0] not in READ_ONLY_GIT_SUBCOMMANDS:
        return ToolPermission.DESTRUCTIVE
    if executable in READ_ONLY_EXECUTABLES:
        try:
            _reject_mutating_flags(executable, args)
        except ToolError:
            # 看似只读的改写参数（find -delete / sed -i）：按写入档处理。
            return ToolPermission.LOCAL_WRITE
        return ToolPermission.READ_ONLY
    return ToolPermission.LOCAL_WRITE


def _classify_shell_command(command: str) -> ToolPermission:
    """给整条 shell 命令计算风险档；这是 `command` 工具的权限真源。

    取各段中的最高档。任何"看不清"的形态（空命令、换行、拆词失败、拆不出
    可执行名）都保守地判 DESTRUCTIVE——分级器的遗漏必须是"多问一次"，
    而不能是"放行"。
    """
    command = str(command or "").strip()
    if not command:
        return ToolPermission.DESTRUCTIVE
    if "\n" in command or "\r" in command:
        # 换行会被 shell 当命令分隔符，但 token 化认不出（见 _reject_newline_command）。
        return ToolPermission.DESTRUCTIVE
    try:
        groups = _command_groups(command)
    except Exception:
        return ToolPermission.DESTRUCTIVE
    if not groups:
        return ToolPermission.DESTRUCTIVE
    level = ToolPermission.READ_ONLY
    for group in groups:
        segment_level = _classify_segment(Path(group[0]).name, group[1:])
        if segment_level is ToolPermission.DESTRUCTIVE:
            return ToolPermission.DESTRUCTIVE
        if segment_level is ToolPermission.LOCAL_WRITE:
            level = ToolPermission.LOCAL_WRITE
    return level


class CommandTool(BaseTool):
    """本地 shell 命令的通用入口：风险档由系统按命令内容计算，而非按工具名。

    三个执行路径与旧三档工具行为一致（只读=白名单分段校验；写入=黑名单 +
    Python 改道 argv 直投；破坏性=极简阻断、确认后执行），差别只在：模型不再
    挑选"哪一档"，而是由策略侧对整条命令分级后决定自动执行还是等确认。
    """

    name = "command"
    description = (
        "执行本地 shell 命令（Windows 上经 cmd.exe）。系统按命令内容自动分级："
        "只读命令（如 git status、ls）与工作区写入命令（如 npm test、echo x> f）自动执行；"
        "判定为破坏性（rm、ssh、git push/reset、powershell 等，或解析不出安全形态）时暂停等待用户确认。"
        "Python/pip/pytest 命令优先用 python_run（不经 shell、无转义税），用本工具执行也按同一分级处理。"
    )
    category = "system"
    keywords = ("命令", "shell", "运行", "执行", "terminal", "command", "git", "npm", "终端")
    parameters_schema = {
        "type": "object",
        "properties": COMMAND_PROPERTIES,
        "required": ["command"],
        "additionalProperties": False,
    }
    # 静态档只用于展示与兜底（spec 的 permission 字段、不支持动态分级的旧路径）；
    # 真正的执行档经 permission_for 按调用参数计算。取"最常见档"作为静态值。
    permission = ToolPermission.LOCAL_WRITE

    def __init__(self, path_guard: WorkspacePathGuard | None = None) -> None:
        self.path_guard = path_guard or WorkspacePathGuard()
        super().__init__()

    def permission_for(self, arguments: ToolArguments) -> ToolPermission:
        """策略侧动态分级入口：按命令内容给出本次调用的风险档（永不抛异常）。"""
        try:
            return _classify_shell_command(
                str((arguments or {}).get("command") or "")
            )
        except Exception:
            return ToolPermission.DESTRUCTIVE

    def run(self, arguments: ToolArguments) -> ToolResult:
        command = str(arguments["command"] or "")
        level = _classify_shell_command(command)
        if level is ToolPermission.DESTRUCTIVE:
            return self._run_destructive(command, arguments)
        if level is ToolPermission.READ_ONLY:
            # 只读路径：整串交给 shell（引号、变量、glob 按 shell 语义处理），
            # 逐段白名单校验由 _run_read_only_shell 负责（与分级器双保险）。
            return _run_read_only_shell(command, arguments, self.path_guard)
        return self._run_write(command, arguments)

    def _run_write(self, command: str, arguments: ToolArguments) -> ToolResult:
        # 前导 `cd <目录> &&` 先剥出来当 cwd（2026-10），详见 _split_leading_cd。
        cwd_relative, command = _split_leading_cd(command)
        if not command:
            raise ToolError(
                "`cd` 之后没有要执行的命令：请写成 `cd <目录> && <命令>`。"
            )
        # argv 只用于判定是否 Python 命令（需要归一化后的前导名）；
        # 真正的执行仍用原始字符串 + shell=True，保留 shell 语法自由度。
        argv = _parse_command(command)
        try:
            _validate_write_command(command)
        except ToolError:
            # 校验失败不立刻报错：是 Python 命令则改道 argv 直投（不经 shell），
            # 比拒绝后让模型重发一次更省往返；不是 Python 命令才抛原始错误。
            routed = _route_python_command(
                argv, arguments, self.path_guard, cwd_relative=cwd_relative
            )
            if routed is not None:
                return routed
            raise
        return _run_shell_command(
            command,
            arguments,
            self.path_guard,
            # 写路径用写权限解析 cwd：命令的相对路径都落在这个目录下。
            cwd_access="write",
            cwd_relative=cwd_relative,
        )

    def _run_destructive(self, command: str, arguments: ToolArguments) -> ToolResult:
        # 破坏性档：极简阻断（只挡"再开一层 shell / 提权"），其余交给确认门。
        # 注意不再拒绝 Python 前导——分级器把混合链（cd && python ... && rm ...）
        # 整体送进本档，确认后应原样执行；按前导拒绝会复活"建议死循环"。
        _validate_destructive_command(command)
        return _run_shell_command(
            command,
            arguments,
            self.path_guard,
            cwd_access="write",
        )


def _venv_python_hint() -> str:
    """虚拟环境解释器的平台写法（Windows 用 Scripts，POSIX 用 bin）。"""
    return r".venv\Scripts\python.exe" if os.name == "nt" else ".venv/bin/python"


# 空设备重定向（POSIX /dev/null、Windows nul）——跨平台命令都要能识别。
_NULL_REDIRECT_RE = r"\s*[12]?>(?:/dev/null|nul)\s*$"


def describe_shell_environment(
    python_command: str = "",
    *,
    read_only_commands: "set[str] | None" = None,
) -> list[str]:
    """把本机 shell 环境事实写成给模型看的说明行（跨平台"声明式适配"）。

    为什么声明而不翻译命令：POSIX 与 cmd 的语法/命令集差异（管道、重定向、引号、
    glob、变量展开、内建命令）**无法可靠地互相翻译**，翻译错了会静默改变语义，
    比"命令不存在"更危险。这里改为把本机事实讲清楚，配合工具失败时的明确报错
    （"找不到命令：cat"、exit_code 9009），让模型自己写平台正确的命令。

    产物是静态 prompt 的一部分（随会话前缀固化），因此本函数只依赖本机环境、
    同机同输入必得同输出。
    """
    # 命令清单来自白名单本身（而不是硬编码字符串）：改了白名单，给模型的说明
    # 自动跟着变，不会出现"文档说能用、实际被拒"的偏差。
    commands = sorted(read_only_commands or READ_ONLY_EXECUTABLES)
    # cd/echo 是两边 shell 的内建命令（which 查不到，但确实可用）。
    builtins = {"cd", "echo"}
    # 逐个 which 出"白名单里本机真正可用的子集"：模型据此避免写出必然失败的命令。
    available = [name for name in commands if name in builtins or shutil.which(name)]
    if os.name == "nt":
        shell = "cmd.exe"
        separator = "\\"
        absence = (
            "本机没有 `pwd` / `ls` / `cat` / `touch` / `mkdir -p` 等 POSIX 命令；"
            "列目录用 file_list、读文件内容用 file_read、显示当前目录用 `cd`"
        )
        chaining = "串联用 `&&` 或 `&`，空设备是 `nul`（不是 /dev/null）"
    else:
        # 用 $SHELL 的 basename 报告真实 shell（zsh/bash/sh 的行为差异足以影响写法）。
        shell = Path(os.environ.get("SHELL") or "sh").name
        separator = "/"
        absence = (
            "本机没有 Windows 的 `dir` / `copy` 等命令；"
            "列目录用 `ls`、读文件内容用 `cat` 或 file_read"
        )
        chaining = "串联用 `;` / `&&`，空设备是 `/dev/null`"

    lines = [
        f"- 运行环境：{platform.system() or os.name}（{platform.release()}）；"
        f"命令工具经 {shell} 执行，路径分隔符 `{separator}`"
        "（工具返回的路径统一为 `/`，两种写法都能读取）。",
        f"- 命令写法：{absence}；{chaining}。不要照搬另一平台的写法。",
        # 工具优先级说明：结构化工具比 shell 更稳（不经 shell 解析、输出结构一致），
        # 因此把它写进 prompt 而不是指望模型自己偏好。
        "- 优先用结构化工具（file_read / file_write / file_list / file_search / "
        "git_* / python_run），shell 只作兜底；命令不存在时工具会明确报错，按报错改写法即可。",
        f"- command 工具只读白名单（整条命令按内容自动分级：只读与写入自动执行、"
        f"破坏性需确认）：{', '.join(commands)}；"
        f"其中本机实际可用：{', '.join(available) or '（无）'}。",
    ]
    if python_command:
        # 只在调用方确实解析出了系统 Python 命令时才提它，否则会写出一句空话。
        lines.append(
            f"- 系统 Python 命令：`{python_command}`；虚拟环境解释器：`{_venv_python_hint()}`。"
        )
    return lines


class PythonRunTool(BaseTool):
    """Python 相关命令的专用入口（虚拟环境、脚本、测试、pip 安装）。

    定位（路线 A）：与 `command` 的边界是**机制边界**而非命名空间边界——
    本工具 `shell=False` argv 直投，免掉 cmd.exe 的引号/重定向解释税，并做
    解释器归一化（python/pip/pytest → 本机真实解释器，见 `_normalize_command_argv`）。
    非 Python 命令不再改道执行：明确拒绝并指向 `command`（shell 通用入口），
    让"工具名=工具职责"重新成立。
    """

    name = "python_run"
    # description 很长，因为它同时在承担"工具选择提示"与"用法约束"两件事：
    # 什么时候用它（Python 相关）、什么时候不用它（读短文件用 file_read、
    # 写人类可读文件用 file_write）、以及必须用虚拟环境。
    description = (
        "主要执行 Python 相关本地命令（创建/使用虚拟环境、运行 Python 脚本、unittest/pytest、pip 安装）；"
        "运行python程序时，请使用虚拟环境，优先使用 .venv 或其他已有虚拟环境，如果没有请先创建"
        "python_run 命令以 python、python3、pip、pytest 或虚拟环境解释器路径开头"
        f"（本机虚拟环境解释器是 {_venv_python_hint()}），不要写 PYTHONPATH=... 前缀；"
        "非 Python 命令请改用 command 工具（shell 通用入口，按内容自动分级）；"
        "本工具不注入环境变量（argv 直投、经工作区根执行），需要定制环境时请经项目级配置；"
        "不要使用python_run读取可以使用file_read读取的简短文件和单一文件，只在多文件读取和适合程序化读取时使用；"
        "代码、文档、配置等人类可读且需要精确内容控制的文件必须用 file_write，不要用 python_run 写入；"
        "CSV、HTML、图像、编码、压缩等脚本生成产物可以用 python_run 程序化生成。"
    )
    keywords = (
        "python",
        "python3",
        ".venv",
        "venv",
        "pip",
        "pytest",
        "unittest",
        "运行测试",
        "训练脚本",
        "python script",
    )
    permission = ToolPermission.LOCAL_WRITE

    def __init__(self, path_guard: WorkspacePathGuard | None = None) -> None:
        self.path_guard = path_guard or WorkspacePathGuard()
        super().__init__()

    def run(self, arguments: ToolArguments) -> ToolResult:
        # 前导 `cd <目录> &&` 剥出来当受守卫校验的 cwd（2026-10 保留）：
        # 这是"在子目录里跑测试"的惯用写法，不属于 shell 链。
        raw_command = str(arguments["command"] or "")
        cwd_relative, raw_command = _split_leading_cd(raw_command)
        if not raw_command:
            raise ToolError(
                "`cd` 之后没有要执行的命令：请写成 `cd <目录> && <命令>`。"
            )
        # 归一化"有限 shell 语法"：把 2>&1 / 1>&2 / 末尾 echo $? 去掉，
        # 因为本工具不经 shell 执行、这些标记无法生效（详见
        # `_normalize_python_shell_command`）。第二个返回值表示是否发生了改写，
        # 这里不需要（trace 只看实际执行的命令）。
        command, _ = _normalize_python_shell_command(raw_command)
        # 复制参数后替换 command：不修改调用方传入的字典。
        run_arguments = dict(arguments)
        run_arguments["command"] = command
        argv = _parse_command(command)
        # 非 Python 命令直接拒绝（不再改道）：清晰的失败反馈 + 明确的替代入口
        # （command），让"python_run 只跑代码"这条边界对模型可预测。
        _validate_python(argv)
        # shell=False + argv 直投：Python 命令不需要 shell 语义，少了 shell 就少了
        # 一层引号/重定向/展开的解释差异（也避开了 Windows store stub 的转发问题）。
        return _run_command(
            argv,
            run_arguments,
            self.path_guard,
            cwd_access="write",
            cwd_relative=cwd_relative,
        )


def register_command_tools(
    registry: ToolRegistry,
    *,
    path_guard: WorkspacePathGuard | None = None,
) -> None:
    """注册全部命令工具（共享同一个路径守卫，用于校验 cwd 归属）。

    路线 A 之后只有两个工具：`command`（shell 通用入口，策略侧动态分级）与
    `python_run`（Python 代码 argv 直投）。旧的 command_read / command_write /
    command_run / command_danger 已合并，不再注册。
    """
    guard = path_guard or WorkspacePathGuard()
    registry.register(CommandTool(guard))
    registry.register(PythonRunTool(guard))


def _strip_outer_quotes(token: str) -> str:
    """去掉 token 最外层成对的引号（`posix=False` 拆词会保留它们）。"""
    if len(token) >= 2 and token[0] == token[-1] and token[0] in ("'", '"'):
        return token[1:-1]
    return token


def _split_command_tokens(command: str) -> list[str]:
    """按"类 shell"规则拆词；**Windows 上必须保住反斜杠**（2026-10）。

    shlex 的 POSIX 规则把 `\\` 当转义符，于是未加引号的 `C:\\Users\\...\\python.exe`
    被拆成 `C:Users...python.exe`。这个失真同时造成两个真跑可观测的问题：

    1. **校验被绕过**：`_reject_python_command` 认不出它是一条 Python 命令，于是
       "Python 命令只有一个入口"这条不变量失效——模型用未加引号的绝对路径跑
       unittest，经当时的 `command_danger`（当时的工具名，现已合并为 `command`，
       由分级器判档）执行并触发确认暂停（自主运行当场卡死）；
    2. **执行报错**：`python_run` 的 argv 直投拿着被吃掉的路径，报"找不到命令"，
       模型据此认为 python_run 用不了，进一步升级到 destructive 档。

    Windows 因此改用 `posix=False`（不解释反斜杠）并逐 token 去外层引号；POSIX
    平台路径本身用 `/`，保持原规则即可。
    """
    if os.name != "nt":
        return shlex.split(command)
    return [_strip_outer_quotes(token) for token in shlex.split(command, posix=False)]


def _parse_command(command: str) -> list[str]:
    """把命令拆成 argv（供校验与 argv 直投执行使用）。

    用"类 shell"规则拆词（见 `_split_command_tokens`：Windows 上保住反斜杠，
    否则 `C:\\...\\python.exe` 会被误拆）；拆完立刻做前导可执行名归一化。
    拆分失败（引号不闭合等）转成 `ToolError`，让模型看到明确原因。
    """
    command = command.strip()
    if not command:
        raise ToolError("命令不能为空。")
    try:
        return _normalize_command_argv(_split_command_tokens(command))
    except ValueError as exc:
        raise ToolError(f"命令解析失败：{exc}") from exc


# 只读路径按 `&&` / `;` 切段（`\|` 这类管道留给后续校验去拦截）；负向后顾避免
# 把转义的 `\&&`（字面参数）当成连接符。
_SHELL_SEPARATOR_RE = re.compile(r"(?<!\\)(?:&&|;)")
# shell 运算符 token 集合：出现在这里说明"下一个 token 又是一个新命令的开头"，
# 校验必须继续检查它。
_SHELL_OPERATOR_TOKENS = {"|", "||", "&&", ";", ">", ">>", "<", "2>", "2>>", "&"}


def _command_groups(command: str) -> list[list[str]]:
    """把命令按 shell 运算符切成"每段一条命令"的 token 组（`group[0]` 即可执行名）。

    与 `_command_executables` 同源，但**保留每段的完整 token**，供需要看参数的
    校验使用（典型用途：判断 `git` 的子命令是否只读）。

    局限（已知缺口，见 `_validate_read_only_command` 的说明）：只认得出运算符分隔
    的形式。换行分隔（`a\\nb`）在 POSIX 拆词里是普通空白，不会被识别成新命令的
    开头，因此**不能把本函数的识别结果当作安全边界**。
    """
    try:
        tokens = _split_command_tokens(command)
    except ValueError:
        # 拆不开（引号不闭合）时返回空列表：宁可"不识别任何命令"，
        # 也不要让解析失败变成校验通过或误报（调用方会因为没有可执行名而放过，
        # 但真正的执行仍会被 shell 报错）。
        return []
    groups: list[list[str]] = []
    current: list[str] = []
    for token in tokens:
        if token in _SHELL_OPERATOR_TOKENS:
            if current:
                groups.append(current)
            current = []
            continue
        current.append(token)
    if current:
        groups.append(current)
    return groups


def _command_executables(command: str) -> list[str]:
    """从命令字符串里抽出"每次作为命令开头出现的可执行名"。

    只取 `Path(token).name`，于是 `/usr/bin/rm`、`./rm` 都会被识别为 `rm`。
    """
    return [Path(group[0]).name for group in _command_groups(command) if group]


def _reject_newline_command(command: str) -> None:
    """拒绝含换行的命令。

    换行在 `shlex` 拆词里是**普通空白**，因此 `_command_groups` 识别不出换行之后的
    新命令（`"ls\\nrm -rf x"` 只认得出 `ls`）；而整串最终经 `shell=True` 执行，
    换行会被 shell 当成命令分隔符 —— 校验与实际执行就此不一致，构成绕过。

    这里刻意选择"直接拒绝"而不是"把换行当分隔符解析多行命令"：单行命令覆盖了
    绝大多数用法，明确报错能让模型改写成一条命令（本仓库一贯的"声明 + 明确失败
    反馈，由模型自行适配"策略），且不改变既有执行路径的语义。
    """
    if "\n" in command or "\r" in command:
        raise ToolError("命令中不允许包含换行，请一次只提交一条命令。")


# 只读白名单命令里"看似只读、实则可变"的参数。
# 以**参数面**为单位拦截，而不是把命令整体移出白名单 —— `find` / `sed` 的正常
# 只读用法（查找、文本预览）很有价值，不该因少数危险参数而一并失去。
_FIND_MUTATING_FLAGS = frozenset(
    {"-delete", "-exec", "-execdir", "-ok", "-okdir", "-fprint", "-fprint0", "-fls"}
)


def _reject_mutating_flags(executable: str, args: list[str]) -> None:
    """拦截白名单命令中能写文件或执行任意命令的参数（仅用于只读路径）。"""
    for token in args:
        if executable == "find" and token in _FIND_MUTATING_FLAGS:
            raise ToolError(f"只读命令工具不允许 find 的写操作参数：{token}")
        if executable == "sed":
            # `sed` 的原地改写写作 -i / -i.bak / -Ei / --in-place[=SUFFIX]。
            # 单横线形式可能与其他短选项合并（如 -Ei），故按字符判定；
            # 双横线形式只认 --in-place，避免把 --expression 之类误判。
            if token.startswith("--"):
                mutating = token == "--in-place" or token.startswith("--in-place=")
            elif token.startswith("-") and len(token) > 1:
                mutating = "i" in token[1:]
            else:
                mutating = False
            if mutating:
                raise ToolError(f"只读命令工具不允许 sed 的原地改写参数：{token}")


def _validate_read_only_command(command: str) -> None:
    """段级只读校验（供 `_run_read_only_shell` 的每一段使用）。

    与分级器 `_classify_segment` 保持同一套规则**：可执行名必须在
    只读白名单里，且 `git` 只允许 `READ_ONLY_GIT_SUBCOMMANDS` 中的子命令。

    历史说明（2026-09 修复）：本函数原先只校验可执行名、**没有子命令维度**，
    于是 `git commit` / `git push` / `git reset --hard` 这类命令经字符串路径会被
    放行；而当时承接它的 `command_read`（当时的工具名，现已合并为 `command`）
    是 `read_only` 权限、在默认 `tool_policy` 下自动执行，等于绕过了 argv 路径
    已有的子命令限制。
    """
    _reject_newline_command(command)
    for group in _command_groups(command):
        executable = Path(group[0]).name
        if not executable:
            continue
        _reject_python_command(executable)
        if executable not in READ_ONLY_EXECUTABLES:
            raise ToolError(f"只读命令工具不允许执行：{executable}")
        _reject_mutating_flags(executable, group[1:])
        if executable == "git":
            subcommand = group[1] if len(group) > 1 else ""
            if subcommand not in READ_ONLY_GIT_SUBCOMMANDS:
                allowed = " / ".join(sorted(READ_ONLY_GIT_SUBCOMMANDS))
                shown = subcommand or "(缺少子命令)"
                raise ToolError(
                    f"只读命令工具只允许 git 的只读子命令（{allowed}），收到：{shown}"
                )


def _validate_write_command(command: str) -> None:
    """段级写入校验：只挡黑名单里的可执行名（见 `_validate_write_command` 的表）。"""
    _reject_newline_command(command)
    for executable in _command_executables(command):
        if not executable:
            continue
        _reject_python_command(executable)
        if executable in BLOCKED_WRITE_EXECUTABLES:
            raise ToolError(f"写入命令工具阻断该命令：{executable}")


def _validate_destructive_command(command: str) -> None:
    """破坏性档的执行前校验：只挡"任意 shell / 提权"这类彻底失控的动作。

    与旧 `_validate_danger_command` 的差别：不再拒绝 Python 前导——分级器把
    混合链（`cd && python ... && rm ...`）整体送进本档，确认后应原样执行；
    按前导拒绝会复活"建议死循环"（见模块 docstring 第 6 条）。
    """
    _reject_newline_command(command)
    for executable in _command_executables(command):
        if not executable:
            continue
        if executable in BLOCKED_DANGER_EXECUTABLES or executable in _SHELL_SPAWNERS:
            raise ToolError(f"破坏性命令不允许再启动一层 shell 或提权：{executable}")


def _run_read_only_shell(
    command: str,
    arguments: ToolArguments,
    path_guard: WorkspacePathGuard,
) -> ToolResult:
    """把只读命令按 `&&` / `;` 拆段，逐段校验并逐段执行。

    为什么要拆段：白名单是按"可执行名"判定的，`ls && git status` 这样一条复合
    命令必须对**每一段**分别校验，否则第二段就成了未检查的自由执行区。

    汇总语义：
    - `exit_code` 取**最后一段**的退出码（与 shell 的 `$?` 一致，也是模型最关心
      的"整条命令成功了吗"）；
    - `stdout` / `stderr` 按段拼接后一并返回，`content` 则是各段完整输出的拼接；
    - 任一段跑失败也仍然返回 `ToolResult.ok`（失败信息在 exit_code 与 stderr 里），
      因为"命令跑了但报错"是正常观测而非工具故障。
    """
    segments = _split_read_only_segments(command)
    if not segments:
        raise ToolError("命令不能为空。")

    outputs: list[str] = []
    stdout_parts: list[str] = []
    stderr_parts: list[str] = []
    last_exit_code = 0
    for segment, ignore_stderr in segments:
        # 先校验再执行：每一段都独立过白名单。
        _validate_read_only_command(segment)
        result = _run_shell_command(
            segment,
            arguments,
            path_guard,
            # 只读命令的 cwd 用读权限解析：读工具不应因为"cwd 不在写允许根内"而失败。
            cwd_access="read",
            ignore_stderr=ignore_stderr,
        )
        outputs.append(result.content or result.error or "")
        # data 里的 exit_code 一定存在（_run_shell_command 保证），但这里仍做
        # 类型判断，避免将来换成别的执行后端时静默出错。
        if isinstance(result.data, dict) and "exit_code" in result.data:
            last_exit_code = int(result.data["exit_code"])
        if isinstance(result.data, dict):
            if result.data.get("stdout"):
                stdout_parts.append(str(result.data["stdout"]))
            if result.data.get("stderr"):
                stderr_parts.append(str(result.data["stderr"]))
    return ToolResult.ok(
        "\n".join(outputs),
        data={
            "exit_code": last_exit_code,
            "stdout": "\n".join(stdout_parts),
            "stderr": "\n".join(stderr_parts),
        },
    )


def _split_read_only_segments(command: str) -> list[tuple[str, bool]]:
    """把只读命令切成 `(段文本, 是否忽略 stderr)` 列表。

    顺带剥离末尾的空设备重定向（`2>/dev/null`、`>nul`）：模型常用它来"屏蔽噪音"，
    但重定向属于本工具的受限语法，剥离后等价于把该段的 stderr 直接丢弃
    —— 效果相同，但不必把重定向语义交给 shell 解释。
    """
    parts = _SHELL_SEPARATOR_RE.split(command)
    segments: list[tuple[str, bool]] = []
    for part in parts:
        part = part.strip()
        if not part:
            continue
        ignore_stderr = False
        # 空设备跨平台：POSIX 用 /dev/null，Windows（cmd）用 nul。
        if re.search(_NULL_REDIRECT_RE, part, re.IGNORECASE):
            ignore_stderr = True
            part = re.sub(_NULL_REDIRECT_RE, "", part, flags=re.IGNORECASE).strip()
        if part:
            segments.append((part, ignore_stderr))
    return segments


# Python 相关命令的"前导可执行名"：这些名字在不同平台上不一定存在/可用
# （Windows 的 python3.exe 常是 Microsoft Store 占位符，POSIX 上常没有 python），
# 因此统一在本模块归一化到本机真实解释器，避免按平台改代码。
_PYTHON_FRONT_ENDS = {"python", "python3"}
# pip/pytest 系列没有独立可执行文件时的等价写法：`python -m pip` / `python -m pytest`。
_PYTHON_MODULE_FRONT_ENDS = {"pip": "pip", "pip3": "pip", "pytest": "pytest", "py.test": "pytest"}


def _is_store_stub(path: str) -> bool:
    """判断解析结果是否 Windows Store 的伪解释器（`...\\WindowsApps\\python.exe`）。

    这类"可执行文件"存在且 `which` 能命中，但运行后只会弹 Store 或直接返回
    exit 9009，因此必须和"找不到"一样对待。
    """
    return os.name == "nt" and "windowsapps" in str(path).replace("/", "\\").lower()


def _usable_executable(name: str) -> str | None:
    """命令名在本机是否可用（能解析到且不是 Store 占位符）。"""
    found = shutil.which(name)
    if found and not _is_store_stub(found):
        return found
    return None


def _normalize_command_argv(argv: list[str]) -> list[str]:
    """把不可用的 Python 前导换成当前解释器（跨平台）。

    - 显式路径（含分隔符，如 `.venv/bin/python`、`.venv\\Scripts\\python.exe`）原样尊重；
    - `python` / `python3`：本机可用则原样，否则换成 `sys.executable`
      （即跑本 agent 的解释器，天然带正确的依赖环境）；
    - `pip` / `pip3` / `pytest` / `py.test`：可用则原样，否则换成 `python -m pip|pytest`。
    """
    if not argv:
        return argv
    head = argv[0]
    # 含分隔符（`/` 或平台分隔符）说明是显式路径：用户/项目已经指定了解释器，
    # 无论是 `.venv/...` 还是绝对路径，都不该被我们改写。
    if os.sep in head or "/" in head:
        return argv
    name = Path(head).name.lower()
    if name not in _PYTHON_FRONT_ENDS and name not in _PYTHON_MODULE_FRONT_ENDS:
        return argv
    # 本机可用（且不是 Store 占位符）就尊重原写法：用户可能故意要用 PATH 上的
    # 那个解释器（例如已激活的 conda 环境）。
    if _usable_executable(head) is not None:
        return argv
    if name in _PYTHON_FRONT_ENDS:
        return [sys.executable, *argv[1:]]
    # `python -m pip` / `python -m pytest`：用本机真实解释器加模块方式，等价且可用。
    return [sys.executable, "-m", _PYTHON_MODULE_FRONT_ENDS[name], *argv[1:]]


def _validate_python(argv: list[str]) -> None:
    """`python_run` 的准入校验：前导必须是 Python/pip/pytest。"""
    executable = _executable(argv)
    if not _is_python_executable(executable):
        raise ToolError(
            f"python_run 只执行 Python/pip/pytest 相关命令，当前命令为：{executable}。"
            "非 Python 命令请改用 command 工具（shell 通用入口，按内容自动分级）。"
        )


def _reject_python_command(executable: str) -> None:
    """在非 Python 命令工具里拒绝 Python 命令，并把用户/模型引到 `python_run`。

    这条规则的价值不只是"分流"：Python 命令能绕开文件工具的路径守卫与写保护
    （脚本可以写任意路径），因此必须集中在权限更明确、且带虚拟环境约定的
    `python_run` 里，而不是散落在 shell 工具中。
    """
    if _is_python_executable(executable):
        raise ToolError(
            f"命令工具不执行 Python/pip/pytest 相关命令：{executable}。"
            "请改用 python_run 工具；如需创建虚拟环境，可调用 python_run 执行 "
            f"`python -m venv .venv`，之后使用 {_venv_python_hint()}。"
        )


def _is_python_executable(executable: str) -> bool:
    """是否属于 Python 命令（按精确名单 + 前缀判断）。

    前缀判断是为了覆盖带版本号/后缀的解释器名（`python3.12`、`python.exe`）
    与 pip 家族；副作用是 `pipenv`、`pipx` 这类"名字以 pip 开头但语义不同"的
    工具也会被判为 Python 命令，从而被路由到 `python_run`（可接受：
    `python_run` 也确实能跑它们）。
    """
    if executable in PYTHON_EXECUTABLES:
        return True
    return executable.startswith(("python", "pip"))


def _executable(argv: list[str]) -> str:
    """取 argv 的可执行名（去掉目录部分）；空 argv 视为错误。"""
    if not argv:
        raise ToolError("命令不能为空。")
    return Path(argv[0]).name


def _normalize_python_shell_command(command: str) -> tuple[str, bool]:
    """剥离 `python_run` 支持的少量 shell 语法，返回 (归一化命令, 是否被改写)。

    被剥离的三类写法都是"模型从 shell 习惯里带过来的噪音"，且在本工具
    （不经 shell 执行）里完全无效：
    - `2>&1`：合并 stderr —— 我们本来就同时收集 stdout/stderr，无需它；
    - `1>&2`：反向合并 —— 同上；
    - 末尾 `; echo $?` / `; echo EXIT_CODE=$?`：打印退出码 —— 退出码已经在
      `content` 的 `exit_code:` 行里给了。

    剥离后再做一次严格校验（`_reject_remaining_shell_operators`）：**剩下的**
    管道/重定向/命令替换一律拒绝，并提示改用 command 工具（shell 通用入口）。
    这样"允许的语法"是一个明确的小集合，而不是让 shell 语法悄悄生效。
    """
    original = str(command or "").strip()
    if not original:
        raise ToolError("命令不能为空。")
    normalized = original
    normalized = re.sub(r"\s*2>&1\b", "", normalized)
    normalized = re.sub(r"\s*1>&2\b", "", normalized)
    # 只剥末尾的形式（`$?` 必须紧跟在分隔符后、且在结尾）：中间的 echo 是命令本身
    # 的语义，不能动。
    normalized = re.sub(
        r"\s*;\s*echo\s+[\"']?EXIT_CODE=\$\?[\"']?\s*$",
        "",
        normalized,
    )
    normalized = re.sub(
        r"\s*;\s*echo\s+[\"']?\$\?[\"']?\s*$",
        "",
        normalized,
    )
    normalized = normalized.strip()
    _reject_remaining_shell_operators(normalized)
    # 第二个返回值（是否改写）留给调用方做 trace / 提示用；当前 PythonRunTool 忽略它。
    return normalized, normalized != original


def _reject_remaining_shell_operators(command: str) -> None:
    """剥离允许的标记后，拒绝其余 shell 语法（含命令替换与换行）。"""
    # 命令替换单独先挡：`` ` `` 与 `$(` 的内容不会作为 token 出现在拆词结果里，
    # 靠 token 判断会漏（`echo $(rm -rf x)` 的 token 里没有可识别的危险命令）。
    if "`" in command or "$(" in command:
        raise ToolError("python_run 不允许命令替换（反引号或 $()）。")
    # 换行同样是 shell 的命令分隔符，但 shlex 把它当普通空白，因此不会以 token
    # 形式出现 —— 与 `_reject_newline_command` 同一考量，这里单独拦一次。
    _reject_newline_command(command)
    try:
        tokens = shlex.split(command, posix=True)
    except ValueError as exc:
        raise ToolError(f"命令解析失败：{exc}") from exc
    blocked = {"|", "||", "&&", ";", ">", ">>", "<", "&"}
    if any(token in blocked or token.startswith(">") for token in tokens):
        raise ToolError(
            "python_run 仅支持有限的 shell 语法：2>&1、1>&2、末尾 echo EXIT_CODE。"
            "其他管道、重定向或命令分隔符请改用 command 工具（shell 通用入口）。"
        )


def _execute_subprocess(
    target: list[str] | str,
    arguments: ToolArguments,
    path_guard: WorkspacePathGuard,
    *,
    shell: bool,
    cwd_access: str,
    ignore_stderr: bool = False,
    cwd_relative: str | None = None,
) -> ToolResult:
    """两条执行路径的唯一实现（`shell=False` argv 直投 / `shell=True` 命令串）。

    此前 `_run_command` 与 `_run_shell_command` 各写了一份、尾部 25 行逐字相同：
    参数钳制、cwd 守卫、UTF-8 双侧对齐、`child_env()` 凭证清洗、两流独立截断、
    观测拼装 —— 改任一语义都要记得改两处（`tests/test_child_env.py` 的注释里
    已经点出过"二者各自拼过一次 env="）。

    两个路径**唯一**的语义差异是 `FileNotFoundError`：argv 直投时它会真实抛出，
    转成"找不到命令：xxx"（`describe_shell_environment` 那套声明式适配的配套，
    模型据此改写法）；shell 路径下命令不存在由 shell 自己报错（Windows 的 store
    占位符给 exit 9009、POSIX 给 127），因此不捕获。用 `shell` 开关表达这一点。

    `cwd_relative` 来自前导 `cd <目录> &&`（见 `_split_leading_cd`）：它同样要过
    路径守卫，越界 / 受保护目录照旧被拒。
    """
    # 上限 60s：工具调用是同步阻塞的，不设上限会让整个循环卡死在一台卡住的命令上。
    timeout = min(int(arguments.get("timeout", 10)), 60)
    max_output_chars = int(arguments.get("max_output_chars", 8000))
    # cwd 也走路径守卫：命令的相对路径行为完全由它决定，必须落在允许根内。
    cwd = str(path_guard.resolve(cwd_relative or ".", access=cwd_access))
    if cwd_relative and not Path(cwd).is_dir():
        # 提前报清楚，而不是让 subprocess 抛 NotADirectoryError（那会变成工具故障）。
        raise ToolError(f"`cd` 的目录不存在：{cwd_relative}")

    try:
        completed = subprocess.run(
            target,
            cwd=cwd,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL if ignore_stderr else subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            # 双侧钉 UTF-8：读取端按 utf-8 解码，子进程 stdio 也必须对齐——
            # 否则中文 Windows 上 python 子进程默认按 GBK 写 stdout，中文观测
            # 变乱码、混合编码直接炸 reader 线程（2026-10 编排冒烟实测）。
            # env 走 child_env()：**同时**剔除宿主机凭证（.env 的键已经灌进
            # os.environ），此前原样透传等于让模型一行 `os.environ[...]` 读走 key。
            env=child_env(),
            timeout=timeout,
            shell=shell,
            check=False,
        )
    except FileNotFoundError as exc:
        if shell:
            # shell 路径下这个异常意味着连 shell 本身都起不来（"命令不存在"由
            # shell 自己报 exit_code）：原样抛出，不伪装成"找不到命令"。
            # 也避免把字符串 target 的首字符当成命令名（`target[0]` 在 shell
            # 路径下只是一个字符）。
            raise
        raise ToolError(f"找不到命令：{target[0]}") from exc
    except subprocess.TimeoutExpired as exc:
        raise ToolError(f"命令超时：{timeout}s") from exc

    # stdout / stderr 各自独立截断（而不是共用一份预算）：两个流都很长时，
    # 关键报错通常在 stderr，不该被 stdout 挤掉。截断统一走行边界 + 显式标记。
    stdout, stdout_truncated = truncate_for_output(
        completed.stdout, max_output_chars
    )
    stderr = ""
    stderr_truncated = False
    if not ignore_stderr:
        stderr, stderr_truncated = truncate_for_output(
            completed.stderr, max_output_chars
        )
    content_parts = [f"exit_code: {completed.returncode}"]
    if stdout:
        content_parts.extend(["stdout:", stdout])
    if stderr:
        content_parts.extend(["stderr:", stderr])

    data = {
        "exit_code": completed.returncode,
        "stdout": stdout,
        "stderr": stderr,
        "truncated": stdout_truncated or stderr_truncated,
    }
    # 注意：非零退出码仍返回 ok —— 见模块 docstring 的不变量 3。
    return ToolResult.ok("\n".join(content_parts), data=data)


def _run_command(
    argv: list[str],
    arguments: ToolArguments,
    path_guard: WorkspacePathGuard,
    *,
    cwd_access: str,
    ignore_stderr: bool = False,
    cwd_relative: str | None = None,
) -> ToolResult:
    """以 argv 直投方式执行（`shell=False`）；本体见 `_execute_subprocess`。"""
    return _execute_subprocess(
        argv,
        arguments,
        path_guard,
        shell=False,
        cwd_access=cwd_access,
        ignore_stderr=ignore_stderr,
        cwd_relative=cwd_relative,
    )


def _run_shell_command(
    command: str,
    arguments: ToolArguments,
    path_guard: WorkspacePathGuard,
    *,
    cwd_access: str,
    ignore_stderr: bool = False,
    cwd_relative: str | None = None,
) -> ToolResult:
    """以 `shell=True` 执行命令串；本体见 `_execute_subprocess`。

    与 argv 直投的取舍：shell 路径支持引号、glob、变量与管道等写法（模型更习惯），
    代价是多了 shell 这一层解释，且**没有 `FileNotFoundError`** —— 命令不存在时由
    shell 自己报错（Windows 上 store 占位符会给 exit 9009，POSIX 给 127），
    因此改为让模型按 `exit_code` + stderr 判断。
    """
    return _execute_subprocess(
        command,
        arguments,
        path_guard,
        shell=True,
        cwd_access=cwd_access,
        ignore_stderr=ignore_stderr,
        cwd_relative=cwd_relative,
    )


# 前导 `cd <目录> &&`（可重复出现）：目录可带引号，遇 `&&` / `|` / `;` / `>` 即止。
# 用于把模型的"换目录"意图翻译成受校验的 cwd，见 `_split_leading_cd`。
_LEADING_CD_PATTERN = re.compile(
    r"""^\s*cd\s+(?P<dir>"[^"]*"|'[^']*'|[^\s&|;>]+)\s*&&\s*(?P<rest>.*)$""",
    re.DOTALL,
)


def _split_leading_cd(command: str) -> tuple[str | None, str]:
    """剥离**前导**的 `cd <目录> &&` 链，返回 (相对目录或 None, 剩余命令)。

    为什么写/执行档也要支持它（2026-10）：`cd <目录> && <命令>` 是模型表达"在子
    目录里跑"的惯用写法，当时的 `command_read`（当时的工具名，现已合并为 `command`，
    由分级器按命令内容判档）早就把它按分段处理（`cd` 就在只读白名单里），但
    LOCAL_WRITE 档没有出口——`python_run` 直接拒绝 `&&` 并提示"改用
    command_write/command_danger"（同样是当时的工具名，现已合并为 `command`），
    而那两个又会拒绝 Python 命令，构成**建议死循环**，模型只能升级到 DESTRUCTIVE
    档。真跑日志实测：基线 5 轮里 `command_danger` 被调 21 次，其中 19 次就是这种
    良性链式命令（`cd <dir> && <python> -c ...`）。

    这里把 cd 升格为**受路径守卫校验的 cwd**，而不是把 `&&` 交给 shell：语法面与
    执行方式都不放松（`python_run` 仍是 `shell=False` argv 直投）。只吸收**前导**
    的 cd 链，剩余命令里若还有分隔符，照旧走各档原有校验。
    """
    directory: str | None = None
    remaining = str(command or "")
    while True:
        match = _LEADING_CD_PATTERN.match(remaining)
        if match is None:
            break
        piece = match.group("dir").strip().strip('"').strip("'")
        directory = piece if directory is None else f"{directory}/{piece}"
        remaining = match.group("rest")
    return directory, remaining.strip()


def _route_python_command(
    argv: list[str],
    arguments: ToolArguments,
    path_guard: WorkspacePathGuard,
    *,
    cwd_relative: str | None = None,
) -> ToolResult | None:
    """把 command 工具写入路径收到的 Python 命令按 argv 直投方式执行。

    返回 None 表示"这不是 Python 命令"，调用方会抛出写入校验的原始错误
    （即真正的拒绝原因：命中了写入黑名单）。
    """
    try:
        _validate_python(argv)
    except ToolError:
        return None
    return _run_command(
        argv, arguments, path_guard, cwd_access="write", cwd_relative=cwd_relative
    )
