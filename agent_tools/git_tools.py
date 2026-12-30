"""Git 只读工具：status / diff / log / show / branch。

职责：
- 提供 5 个**全部只读**的 git 查询工具，覆盖"我现在的改动是什么、历史长什么样"
  这两类高频需求，替代让模型自己拼 shell 里的 git 命令（后者在 Windows 上还
  要担心下一条不存在的 POSIX 命令）。

关键设计不变量：
1. **cwd 固定为工作区根目录，不暴露 `cwd` 参数**（docs/development-progress.md 明确记录）：
   模型指定 cwd 会带来两个问题 —— 一是它可以借此跑到工作区外去查别人的仓库，
   二是同一句 `git status` 在不同目录下的含义不同，结果难以复现。因此这里一律
   `path_guard.resolve(access="read")` 取工作区根。
2. **权限一律 READ_ONLY**：这 5 个工具不做任何写操作，因此在默认策略
   （`auto_allow_permissions=["read_only"]`）下可自动执行 —— 也就是说这里**不能
   出现任何能间接写盘的参数**（会改写工作区的 git 子命令属于 command 工具的
   黑名单职责，见 `command_tools.BLOCKED_WRITE_GIT_SUBCOMMANDS`）。
3. **`_git()` 的失败语义与命令工具相反**：非零退出码直接抛 `ToolError`，而不是
   把 exit_code 放进结果。因为 git 子命令是固定的（不存在"模型写错命令名"的
   情况），非零退出码基本等同于"这个目录不是仓库 / revision 不存在"，抛异常让
   模型看到明确原因比让它去读 exit_code 更省事。
4. **输出统一走 `base.truncate_for_output` 与字符预算**：git 输出可能极大（几十万行的 diff），
   每个工具都设了默认上限，且 `git_diff` 的未跟踪文件预览与主 diff **共享**同一
   份字符预算（见 `_collect_untracked_diffs` 的 `remaining_chars`）。

相关文档：docs/development-progress.md（Git 工具集与"固定从工作区根目录执行"）、
docs/config-reference.md（`workspace` 边界）。
"""

from __future__ import annotations

import difflib
import subprocess
from pathlib import Path
from typing import Any

from agent_tools.base import (
    BaseTool,
    ToolArguments,
    ToolError,
    ToolPermission,
    ToolResult,
    require_int_range,
    truncate_for_output,
)
from agent_tools.file_tools import WorkspacePathGuard
from agent_tools.registry import ToolRegistry


# 5 个 git 工具共用的参数：只暴露"返回多少字符"。刻意不暴露 cwd / revision 范围
# 之外的执行细节（见模块 docstring 的不变量 1）。
GIT_COMMON_PROPERTIES: dict[str, Any] = {
    "max_output_chars": {
        "type": "integer",
        "description": "最大返回字符数，默认 8000。",
    },
}


class GitStatusTool(BaseTool):
    """查看工作区状态（porcelain + 当前分支）。"""

    name = "git_status"
    description = "查看 Git 工作区状态，返回 porcelain 和简短人类可读摘要。"
    category = "git"
    keywords = ("git status", "状态", "工作区", "变更", "git")
    parameters_schema = {
        "type": "object",
        "properties": GIT_COMMON_PROPERTIES,
        "additionalProperties": False,
    }
    permission = ToolPermission.READ_ONLY

    def __init__(self, path_guard: WorkspacePathGuard | None = None) -> None:
        self.path_guard = path_guard or WorkspacePathGuard()
        super().__init__()

    def run(self, arguments: ToolArguments) -> ToolResult:
        cwd = self.path_guard.resolve(access="read")
        max_chars = require_int_range(
            "max_output_chars", int(arguments.get("max_output_chars", 8000)), minimum=1
        )
        # 用 --short（porcelain）而不是默认的彩色长格式：机器可读、无本地化差异，
        # 也不会因为终端宽度不同而换行。
        porcelain = _git(["status", "--short"], cwd=cwd, max_output_chars=max_chars)
        # 分支名单独查一次（500 字符预算足够，分支名不可能很长）；
        # 不用 `git status -b` 是为了让 status_short 保持"纯文件状态"这一简单语义。
        branch = _git(["branch", "--show-current"], cwd=cwd, max_output_chars=500)
        content = porcelain["stdout"].strip() or "工作区干净。"
        return ToolResult.ok(
            content,
            data={
                "branch": branch["stdout"].strip(),
                "status_short": porcelain["stdout"],
                "stderr": porcelain["stderr"] or branch["stderr"],
                "exit_code": porcelain["exit_code"],
                "truncated": porcelain["truncated"],
            },
        )


class GitDiffTool(BaseTool):
    """查看工作区 diff（可 staged、可按路径过滤、可选未跟踪文件预览）。"""

    name = "git_diff"
    description = "查看 Git 工作区 diff，可按路径过滤，可选择 staged diff，也可包含未跟踪文本文件预览。"
    category = "git"
    keywords = ("git diff", "diff", "变更", "补丁", "staged", "git", "untracked", "未跟踪")
    parameters_schema = {
        "type": "object",
        "properties": {
            **GIT_COMMON_PROPERTIES,
            "path": {
                "type": "string",
                "description": "可选路径过滤，只查看该路径的 diff。",
            },
            "staged": {
                "type": "boolean",
                "description": "是否查看 staged diff，默认 false。",
            },
            "include_untracked": {
                "type": "boolean",
                "description": "是否包含未跟踪文本文件的简化 diff/预览，默认 false。",
            },
            "max_untracked_file_chars": {
                "type": "integer",
                "description": "单个未跟踪文本文件最多读取多少字符，默认 4000。",
            },
            "max_untracked_files": {
                "type": "integer",
                "description": "最多预览多少个未跟踪文件，默认 20。",
            },
        },
        "additionalProperties": False,
    }
    permission = ToolPermission.READ_ONLY

    def __init__(self, path_guard: WorkspacePathGuard | None = None) -> None:
        self.path_guard = path_guard or WorkspacePathGuard()
        super().__init__()

    def run(self, arguments: ToolArguments) -> ToolResult:
        cwd = self.path_guard.resolve(access="read")
        # 默认预算比别的 git 工具大（12000）：diff 是"内容型"输出，
        # 太小会让模型看不到关键改动而反复调用。
        max_chars = require_int_range(
            "max_output_chars", int(arguments.get("max_output_chars", 12000)), minimum=1
        )
        include_untracked = bool(arguments.get("include_untracked", False))
        argv = ["diff"]
        if arguments.get("staged", False):
            argv.append("--staged")
        display_path = None
        path_filter: Path | None = None
        if arguments.get("path"):
            # 路径参数也过守卫：既能挡住工作区外路径，也顺手拿到 POSIX 显示形式。
            path = self.path_guard.resolve(arguments["path"], access="read")
            path_filter = path
            display_path = self.path_guard.display(path)
            # `--` 之后才是路径：避免以 `-` 开头的文件被 git 当成选项
            # （同时 display_path 一定是工作区相对路径，不会引入绝对路径泄露）。
            argv.extend(["--", display_path])
        result = _git(argv, cwd=cwd, max_output_chars=max_chars)
        # 未跟踪文件预览是"加分项"，因此：
        # - 只在显式要求且**没有** --staged 时做（staged 视图加未跟踪文件会自相矛盾）；
        # - 不要求时必须返回同构的空结构，让下游 data 字段形状保持稳定。
        untracked = (
            _collect_untracked_diffs(
                cwd=cwd,
                path_guard=self.path_guard,
                path_filter=path_filter,
                max_file_chars=int(arguments.get("max_untracked_file_chars", 4000)),
                max_files=int(arguments.get("max_untracked_files", 20)),
                # 与主 diff 共享字符预算：主 diff 已占用的部分从预算里扣掉，
                # 保证"总输出"不会因为两块内容各自封顶而翻倍。
                remaining_chars=max(max_chars - len(result["stdout"]), 0),
            )
            if include_untracked and not arguments.get("staged", False)
            else {"diff": "", "files": [], "skipped": [], "truncated": False}
        )
        diff_parts = [part for part in [result["stdout"].strip(), untracked["diff"].strip()] if part]
        # 空结果不再只有一句"无 Git diff。"（2026-11 探针实测无法区分四种原因）：
        # content 说明形态，data.status 给机器可读的原因码。
        has_changes = bool(diff_parts)
        if has_changes:
            content = "\n\n".join(diff_parts)
        elif display_path:
            content = (
                "无 Git diff：该路径相对 HEAD 没有改动"
                + ("（文件也不存在，注意路径是否写错）" if not path_filter.exists() else "")
                + "。"
            )
        else:
            content = "无 Git diff：工作区相对 HEAD 没有任何改动。"
        return ToolResult.ok(
            content,
            data={
                "path": display_path,
                "status": (
                    "has_diff"
                    if has_changes
                    else "no_diff_for_path"
                    if display_path
                    else "no_changes"
                ),
                "has_changes": has_changes,
                "staged": bool(arguments.get("staged", False)),
                "include_untracked": include_untracked,
                # diff / tracked_diff 同值：`diff` 是旧字段名，`tracked_diff` 是
                # 加入未跟踪预览后的新名字，两者都保留以兼容已有调用方。
                "diff": result["stdout"],
                "tracked_diff": result["stdout"],
                "untracked_diff": untracked["diff"],
                "untracked_files": untracked["files"],
                "skipped_untracked_files": untracked["skipped"],
                "stderr": result["stderr"],
                "exit_code": result["exit_code"],
                # 任一来源被截断都算整体截断。
                "truncated": result["truncated"] or untracked["truncated"],
            },
        )


class GitLogTool(BaseTool):
    """查看提交历史（制表符分隔的紧凑格式，便于解析）。"""

    name = "git_log"
    description = "查看 Git 提交历史，返回最近提交摘要。每行格式：短 hash、ISO 日期、作者、主题（制表符分隔）。"
    category = "git"
    keywords = ("git log", "提交历史", "commit history", "历史", "git")
    parameters_schema = {
        "type": "object",
        "properties": {
            **GIT_COMMON_PROPERTIES,
            "limit": {
                "type": "integer",
                "description": "最多返回多少条提交，默认 10，最大 50。",
            },
        },
        "additionalProperties": False,
    }
    permission = ToolPermission.READ_ONLY

    def __init__(self, path_guard: WorkspacePathGuard | None = None) -> None:
        self.path_guard = path_guard or WorkspacePathGuard()
        super().__init__()

    def run(self, arguments: ToolArguments) -> ToolResult:
        cwd = self.path_guard.resolve(access="read")
        # 快速失败（2026-11）：limit 越界直接报错注明 1..50，不再静默钳回边界
        # （旧实现把 0 / -3 / 100 都悄悄改成 1 / 50，模型不知道参数没生效）。
        limit = require_int_range(
            "limit", int(arguments.get("limit", 10)), minimum=1, maximum=50
        )
        max_chars = require_int_range(
            "max_output_chars", int(arguments.get("max_output_chars", 8000)), minimum=1
        )
        result = _git(
            [
                "log",
                f"-n{limit}",
                # 固定 ISO 严格格式：与本地化设置无关，跨机器同样是可解析的。
                "--date=iso-strict",
                # %h 短 hash、%ad 作者日期、%an 作者名、%s 主题；用 %x09（制表符）
                # 分隔而不是空格 —— 作者名与主题里都可能有空格。
                "--pretty=format:%h%x09%ad%x09%an%x09%s",
            ],
            cwd=cwd,
            max_output_chars=max_chars,
        )
        commits = []
        for line in result["stdout"].splitlines():
            # 补齐到 4 段再切片：某行为空或字段缺失时不会 IndexError，
            # 缺的字段落成空串（比让整个工具失败更合适）。
            commit_hash, date, author, subject = (line.split("\t", 3) + ["", "", "", ""])[:4]
            commits.append(
                {
                    "hash": commit_hash,
                    "date": date,
                    "author": author,
                    "subject": subject,
                }
            )
        content = result["stdout"].strip() or "暂无 Git 提交。"
        return ToolResult.ok(
            content,
            data={
                "commits": commits,
                "stderr": result["stderr"],
                "exit_code": result["exit_code"],
                "truncated": result["truncated"],
            },
        )


class GitShowTool(BaseTool):
    """查看某个 revision / 对象的详情。"""

    name = "git_show"
    description = "查看指定 Git revision 或对象内容，默认显示 HEAD 摘要。revision 透传 git show 原生语义（区间 A..B、blob/tree 写法均可），行为可能与直觉不同。"
    category = "git"
    keywords = ("git show", "提交详情", "commit", "revision", "对象", "git")
    parameters_schema = {
        "type": "object",
        "properties": {
            **GIT_COMMON_PROPERTIES,
            "revision": {
                "type": "string",
                "description": "Git revision 或对象，默认 HEAD。",
            },
            "stat_only": {
                "type": "boolean",
                "description": "是否只显示统计摘要，默认 false。",
            },
        },
        "additionalProperties": False,
    }
    permission = ToolPermission.READ_ONLY

    def __init__(self, path_guard: WorkspacePathGuard | None = None) -> None:
        self.path_guard = path_guard or WorkspacePathGuard()
        super().__init__()

    def run(self, arguments: ToolArguments) -> ToolResult:
        cwd = self.path_guard.resolve(access="read")
        revision = str(arguments.get("revision") or "HEAD").strip()
        max_chars = require_int_range(
            "max_output_chars", int(arguments.get("max_output_chars", 12000)), minimum=1
        )
        # --no-ext-diff：禁止用户配置的外部 diff 驱动介入（否则输出格式不可预期，
        # 甚至可能执行外部程序）。
        argv = ["show", "--no-ext-diff"]
        if arguments.get("stat_only", False):
            argv.append("--stat")
        argv.append(revision)
        result = _git(argv, cwd=cwd, max_output_chars=max_chars)
        return ToolResult.ok(
            result["stdout"].strip() or "无输出。",
            data={
                "revision": revision,
                "stat_only": bool(arguments.get("stat_only", False)),
                "content": result["stdout"],
                "stderr": result["stderr"],
                "exit_code": result["exit_code"],
                "truncated": result["truncated"],
            },
        )


class GitBranchTool(BaseTool):
    """查看当前分支与本地分支列表。"""

    name = "git_branch"
    description = "查看当前 Git 分支和本地分支列表。"
    category = "git"
    keywords = ("git branch", "分支", "branch", "当前分支", "git")
    parameters_schema = {
        "type": "object",
        "properties": GIT_COMMON_PROPERTIES,
        "additionalProperties": False,
    }
    permission = ToolPermission.READ_ONLY

    def __init__(self, path_guard: WorkspacePathGuard | None = None) -> None:
        self.path_guard = path_guard or WorkspacePathGuard()
        super().__init__()

    def run(self, arguments: ToolArguments) -> ToolResult:
        cwd = self.path_guard.resolve(access="read")
        max_chars = require_int_range(
            "max_output_chars", int(arguments.get("max_output_chars", 8000)), minimum=1
        )
        current = _git(["branch", "--show-current"], cwd=cwd, max_output_chars=500)
        # --list 只列本地分支（不加 -a/-r）：远端分支列表通常很长，且模型很少需要。
        branches = _git(["branch", "--list"], cwd=cwd, max_output_chars=max_chars)
        branch_items = []
        for line in branches["stdout"].splitlines():
            stripped = line.strip()
            if not stripped:
                continue
            # git 用 "* " 标记当前分支：既要去掉这个前缀拿到干净名字，
            # 也要据此判断 current（而不是拿 500 字符预算的那次查询去比对）。
            branch_items.append(
                {
                    "name": stripped.removeprefix("* ").strip(),
                    "current": stripped.startswith("* "),
                }
            )
        return ToolResult.ok(
            branches["stdout"].strip() or "暂无本地分支。",
            data={
                "current_branch": current["stdout"].strip(),
                "branches": branch_items,
                "stderr": branches["stderr"] or current["stderr"],
                "exit_code": branches["exit_code"],
                "truncated": branches["truncated"],
            },
        )


def register_git_tools(
    registry: ToolRegistry,
    *,
    path_guard: WorkspacePathGuard | None = None,
) -> None:
    """注册 5 个 git 工具（共享同一个路径守卫，用于确定 cwd = 工作区根）。"""
    guard = path_guard or WorkspacePathGuard()
    registry.register(GitStatusTool(guard))
    registry.register(GitDiffTool(guard))
    registry.register(GitLogTool(guard))
    registry.register(GitShowTool(guard))
    registry.register(GitBranchTool(guard))


def _git(
    args: list[str],
    *,
    cwd: Path,
    max_output_chars: int,
) -> dict[str, Any]:
    """执行一条 git 命令并返回 `exit_code / stdout / stderr / truncated`。

    参数化的只有 `args`（各工具自己拼），cwd 由调用方固定为工作区根，
    `timeout=10` 固定（git 本地查询不该更慢；卡住说明仓库异常大或磁盘有问题）。

    失败语义：git 没装 → "找不到 git 命令。"；超时 → "git 命令超时。"；
    **非零退出码 → 抛 ToolError（带 stderr）**。与命令工具"把 exit_code 交给
    模型判读"的做法不同，原因见模块 docstring 的不变量 3。
    """
    try:
        completed = subprocess.run(
            ["git", *args],
            cwd=str(cwd),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",  # git 输出按 UTF-8 惯例解码；坏字节替换不致命
            timeout=10,
            shell=False,
            check=False,
        )
    except FileNotFoundError as exc:
        raise ToolError("找不到 git 命令。") from exc
    except subprocess.TimeoutExpired as exc:
        raise ToolError("git 命令超时。") from exc

    stdout, stdout_truncated = truncate_for_output(completed.stdout, max_output_chars)
    stderr, stderr_truncated = truncate_for_output(completed.stderr, max_output_chars)
    # 先截断再判退出码：错误信息（stderr）同样需要截断后才回灌给模型。
    if completed.returncode != 0:
        raise ToolError(stderr.strip() or f"git 命令失败：exit_code={completed.returncode}")
    return {
        "exit_code": completed.returncode,
        "stdout": stdout,
        "stderr": stderr,
        "truncated": stdout_truncated or stderr_truncated,
    }


def _collect_untracked_diffs(
    *,
    cwd: Path,
    path_guard: WorkspacePathGuard,
    path_filter: Path | None,
    max_file_chars: int,
    max_files: int,
    remaining_chars: int,
) -> dict[str, Any]:
    """为未跟踪文本文件合成 `git diff` 风格的预览（`git diff` 本身不含新文件）。

    为什么需要它：未跟踪文件是模型最需要看的（刚生成的新文件），但 `git diff`
    默认不显示它们。这里用 `git status --short --untracked-files=all` 拿到未跟踪
    清单，再对每个文件合成一份 "从 /dev/null 到该文件" 的 unified diff。

    逐层过滤（每一层被挡下都会在 `skipped` 里留下原因，便于模型理解为什么
    某个文件没出现）：
    - 数量上限（`max_files`）→ "超过未跟踪文件数量上限。"；
    - 目录 → "目录未展开。"（不递归展开未跟踪目录：可能包含海量文件）；
    - 非普通文件 → "不是普通文件。"；
    - 含 NUL 字节 → "疑似二进制文件。"（二进制 diff 没有阅读价值，还可能是
      误把大文件塞进上下文）；
    - 超过单文件上限 → "文件超过单文件预览上限。"；
    - 非 UTF-8 → "不是 UTF-8 文本。"（不做编码猜测，避免乱码污染上下文）；
    - 累计超过总预算 → "超过总输出上限。"。

    注意：`path_guard.resolve(..., access="read")` 会对每个未跟踪文件做守卫检查，
    因此命中读保护路径（如 `.env`）的文件会让整个工具抛 `ToolError` 而不是被跳过
    —— 这是"保护优先"的取舍（宁可整次调用失败，也不泄露受保护内容）。
    """
    # 主 diff 已经用光预算，或调用方明确要求 0 个文件：直接返回空结构。
    if remaining_chars <= 0 or max_files <= 0:
        return {"diff": "", "files": [], "skipped": [], "truncated": bool(max_files <= 0)}

    # --untracked-files=all：展开未跟踪目录里的逐个文件（默认的 "normal" 会把
    # 整个未跟踪目录压成一行 `?? dir/`，那样就无法逐文件预览了）。
    status = _git(
        ["status", "--short", "--untracked-files=all"],
        cwd=cwd,
        max_output_chars=20000,
    )
    files: list[dict[str, Any]] = []
    skipped: list[dict[str, str]] = []
    diff_parts: list[str] = []
    used_chars = 0
    truncated = False

    for relative_path in _untracked_paths(status["stdout"]):
        # 守卫先于一切：受保护路径在这里直接抛错（见 docstring 末尾的说明）。
        absolute_path = path_guard.resolve(relative_path, access="read")
        display_path = path_guard.display(absolute_path)
        # 路径过滤用的是解析后的绝对路径，而不是字符串前缀比较：
        # `docs/a.py` 与 `docs-other/a.py` 用前缀比较会串。
        if path_filter and not _is_within_filter(absolute_path, path_filter):
            continue
        if len(files) >= max_files:
            # 上限之后仍然 continue（而不是 break）：要让模型看到"还有哪些文件
            # 被略过了"，否则它会以为工作区里只有这些改动。
            skipped.append({"path": display_path, "reason": "超过未跟踪文件数量上限。"})
            truncated = True
            continue
        if absolute_path.is_dir():
            skipped.append({"path": display_path, "reason": "目录未展开。"})
            continue
        if not absolute_path.is_file():
            skipped.append({"path": display_path, "reason": "不是普通文件。"})
            continue

        payload = absolute_path.read_bytes()
        if _looks_binary(payload):
            skipped.append({"path": display_path, "reason": "疑似二进制文件。"})
            continue
        # 按字节数判断单文件上限（读进来之后才判，因此这里防的是"内容太长"，
        # 不是"读不动"；文件本身已被 git 判为工作区内的普通文件）。
        if len(payload) > max_file_chars:
            skipped.append({"path": display_path, "reason": "文件超过单文件预览上限。"})
            truncated = True
            continue

        try:
            text = payload.decode("utf-8")
        except UnicodeDecodeError:
            skipped.append({"path": display_path, "reason": "不是 UTF-8 文本。"})
            continue

        patch = _format_untracked_diff(display_path, text)
        if used_chars + len(patch) > remaining_chars:
            skipped.append({"path": display_path, "reason": "超过总输出上限。"})
            truncated = True
            continue

        diff_parts.append(patch)
        used_chars += len(patch)
        files.append(
            {
                "path": display_path,
                "bytes": len(payload),
                "chars": len(text),
                "preview_chars": len(patch),
            }
        )

    return {
        "diff": "\n".join(diff_parts),
        "files": files,
        "skipped": skipped,
        "truncated": truncated,
    }


def _untracked_paths(status_short: str) -> list[str]:
    """从 `git status --short` 输出里挑出未跟踪项（行首 `?? `）。

    只认 `??`：`M`/`A`/`D` 等已跟踪文件的改动由 `git diff` 本身负责，重复处理会
    让同一份改动出现两次。注意 git 对含特殊字符的路径会加引号（core.quotePath），
    这里直接取用原始文本，交给后续的守卫与文件系统解析。
    """
    paths = []
    for line in status_short.splitlines():
        if line.startswith("?? "):
            paths.append(line[3:].strip())
    return paths


def _is_within_filter(path: Path, path_filter: Path) -> bool:
    """路径是否命中 `path` 参数指定的过滤范围（可以是单文件或目录）。"""
    if path == path_filter:
        return True
    if path_filter.is_dir():
        try:
            path.relative_to(path_filter)
            return True
        except ValueError:
            return False
    # path_filter 是文件但不是同一个文件：不命中。
    return False


def _looks_binary(payload: bytes) -> bool:
    """二进制判据：含 NUL 字节（与 `file_search` 的判据一致）。"""
    return b"\x00" in payload


def _format_untracked_diff(display_path: str, text: str) -> str:
    """把一个未跟踪文件渲染成"从空文件到当前内容"的 unified diff。

    `fromfile="/dev/null"` 是 git 自己的约定（新增文件的左侧就是空设备）；
    这里刻意保留这个 POSIX 写法，即使运行在 Windows 上 —— 它只是 diff 头里的
    一个标签，且与 `git diff` 原生输出保持一致，便于模型用同一套经验阅读。
    """
    return "".join(
        difflib.unified_diff(
            [],
            text.splitlines(keepends=True),
            fromfile="/dev/null",
            tofile=display_path,
        )
    )


