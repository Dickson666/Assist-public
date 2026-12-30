"""工作区外部改动检测：给"并发写同一工作区"这件事提供**反馈**（C 类的第 3 层）。

**为什么需要它**：编排与别的写者（主聊天循环、另一个进程）可能同时改同一个工作区，
而这种冲突的失效是**静默**的——别人的改动可能让本次验收侥幸通过（假绿），随后被写进
可续跑的安全点、被 `--resume` 复用；别人的半成品也可能让本次误判成"验收条件不可满足"。
软性约束（提示词里"请避免改这些文件"）能减少冲突，但**失效时没有任何信号**。
本模块的作用就是把"静默失效"变成"可见的未归因改动"。

**做法**：用 git 当锚点，在任务的执行窗口前后各取一次快照（HEAD + `git status --porcelain`
+ 每条目的 mtime/大小），把窗口内出现、且不属于该任务声明产物的改动报出来。

**只做归因提示，不做阻断**。原因：git 只能说明"这些路径变了"，**无法说明是谁改的**——
本任务自己的额外产物同样会出现在里面。因此所有对外文案一律用"未归因改动"，
绝不能说成"另一个会话改了它"。

**已知边界（必须知道，否则会误信）**：

- 只覆盖 git 仓库；非仓库 / 无 git 可执行文件 → `take_snapshot` 返回 `None`（= 不检测，
  与"检测过且干净"必须区分开）；
- 被 gitignore 的文件**完全不可见**（本仓库的 `data/` 就是这种：测试用的临时工作区都在
  它下面，所以检测在测试里天然空转）；
- 未跟踪文件用 `--untracked-files=all` 逐条列出（否则 git 会把整个未跟踪目录折叠成一条
  "目录改动"，那是按目录 mtime 判定的，任何增删都会触发、且说不清改了什么）；条目数超过
  `_MAX_ENTRIES` 时放弃检测（宁可没有检测，也不要一份几百行的噪声或一次长卡顿）；
- 已经处于"已修改"状态的**既有脏文件**靠 mtime/大小兜住（若内容改回原样且 mtime 未变，
  则不可见）——本仓库日常就是脏的，这条边界很现实；
- HEAD 在窗口内移动（有人提交）会让 porcelain 的前后比较失去参照 → 调用方应单独提示
  "该窗口的检测不可靠"，而不是把它当成"有外部改动"；
- `workspace_root` 是仓库子目录时只报告**该子树内**的改动（`git status` 带 pathspec，
  仓库其余部分不在关注范围）。

硬边界：仅标准库（`subprocess` 调 git）+ ``agent.progress``（``ExecutionWindowWatch``
的进度行出口；progress 是纯标准库叶子模块，不构成环）。本模块无全局状态、
无落盘。快照**刻意不落盘**：它只在单个任务的执行窗口内有意义，写进进度文件
只会让状态格式背上不必要的兼容负担。
"""

from __future__ import annotations

import os
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

from agent.progress import emit_progress

__all__ = [
    "GIT_TIMEOUT_SECONDS",
    "MAX_ENTRIES",
    "WorkspaceSnapshot",
    "changed_paths",
    "normalize_relpath",
    "take_snapshot",
    "unattributed_paths",
    "ExecutionWindowWatch",
    "NOTE_PATH_COUNT",
    "to_workspace_relative",
]

# git 调用超时（秒）：检测是"顺带做"的事，不能把编排卡在一次 git 上；超时即当作不检测。
GIT_TIMEOUT_SECONDS = 20.0

# 快照条目上限：超过就放弃检测（`--untracked-files=all` 在大未跟踪目录上会很贵）。
MAX_ENTRIES = 5000


@dataclass(frozen=True)
class WorkspaceSnapshot:
    """一次工作区快照（相对 ``workspace_root`` 的 POSIX 路径 → 状态签名）。

    ``entries`` 的值是 ``(porcelain 状态, 大小, mtime_ns)``：状态能发现"新出现的改动"，
    大小/时间戳让**本来就脏的文件**在窗口内再次被改动时也能被发现（只比状态会漏）。
    """

    # 采集时的工作区根（绝对路径字符串，仅作诊断）。
    root: str
    # HEAD commit（仓库还没有提交时为空串）。
    head: str
    entries: dict[str, tuple[str, int, int]] = field(default_factory=dict)

    @property
    def dirty_count(self) -> int:
        """快照时刻工作区里"不干净"的条目数（诊断用）。"""
        return len(self.entries)


def normalize_relpath(raw: str | Path) -> str:
    """把路径归一成"相对 POSIX 路径"形态（跨平台比较的统一口径）。

    Windows 上 `os.path.relpath` 产出反斜杠，而声明产物按仓库约定一律 POSIX 斜杠
    （AGENTS.md 硬约束），不归一就会出现"同一个文件两种写法、匹配不上"的静默漏报。
    """
    text = str(raw or "").replace("\\", "/").strip()
    while text.startswith("./"):
        text = text[2:]
    return text.strip("/")


def take_snapshot(workspace_root: str | Path) -> WorkspaceSnapshot | None:
    """取一次快照；非 git 工作区 / 没有 git → ``None``（= 不检测）。

    只读操作：不写任何文件、不改 git 状态（`status` 与 `rev-parse` 都是只读命令）。
    """
    try:
        root = Path(workspace_root).resolve()
    except OSError:  # pragma: no cover - 路径异常极端情况
        return None
    if not root.is_dir():
        return None

    # porcelain 的路径相对**仓库根**，而声明产物相对 workspace —— 必须换算，否则子目录
    # 工作区（workspace 是仓库的一部分）会把路径全对错。
    # `rev-parse --show-toplevel HEAD` 一次拿到两者（省一次进程）；仓库还没有提交时
    # 整个命令失败，退回只取 toplevel（HEAD 留空，只是失去"基线是否漂移"的判据）。
    rev = _git_text(root, ["rev-parse", "--show-toplevel", "HEAD"])
    if rev is None:
        top = _git_text(root, ["rev-parse", "--show-toplevel"])
        if top is None:
            return None
        repo_root, head = _resolve_git_path(root, top.strip()), ""
    else:
        lines = rev.splitlines()
        repo_root = _resolve_git_path(root, lines[0].strip() if lines else "")
        head = lines[1].strip() if len(lines) > 1 else ""
    if repo_root is None:
        return None

    # pathspec 限定到工作区子树：既省掉仓库其余部分的枚举，也让"只看这个工作区"成为
    # git 层面的语义（输出路径仍是相对仓库根，下面的换算口径不变）。
    relative_root = _workspace_relative(repo_root, root)
    spec = ["--", relative_root or "."]
    porcelain = _git_text(
        root,
        ["-c", "core.quotepath=false", "status", "--porcelain", "--untracked-files=all", *spec],
    )
    if porcelain is None:
        return None

    parsed = _parse_porcelain(porcelain)
    if len(parsed) > MAX_ENTRIES:
        # 条目太多（例如工作区里躺着一个没被 ignore 的大目录）：放弃检测，不当噪声源。
        return None

    entries: dict[str, tuple[str, int, int]] = {}
    for path, status in parsed:
        relative = _workspace_relative(repo_root / path, root)
        if relative is None:  # 工作区之外的改动不在关注范围
            continue
        size, mtime_ns = _stat_signature(root / relative)
        entries[relative] = (status, size, mtime_ns)
    return WorkspaceSnapshot(root=str(root), head=head, entries=entries)


def changed_paths(
    before: WorkspaceSnapshot, after: WorkspaceSnapshot
) -> tuple[list[str], bool]:
    """两次快照之间变化的路径（排序）+ HEAD 是否移动过。

    状态、大小、mtime 任一变化即算"窗口内动过"。
    """
    keys = set(before.entries) | set(after.entries)
    changed = sorted(
        path
        for path in keys
        if before.entries.get(path) != after.entries.get(path)
    )
    return changed, before.head != after.head


def unattributed_paths(
    changed: list[str],
    *,
    declared: tuple[str, ...] | list[str] = (),
    ignore_prefixes: tuple[str, ...] | list[str] = (),
) -> list[str]:
    """从"窗口内变化的路径"里剔掉本任务声明产物与编排自身账目，剩下的即**未归因改动**。

    两个豁免集合都按"**相等或位于其下**"匹配：

    - ``declared``：声明产物既可能是文件也可能是**目录**（"交付目录存在"是合法契约，
      见 `AGENTS.md` 的产物断言语义）；
    - ``ignore_prefixes``：编排自己的账目既有目录（产物命名空间、分片目录）也有**单个文件**
      （进度索引、它的锁文件、工作区租约文件）——只按目录前缀匹配会把那几个文件漏掉，
      于是每次任务都拿自己的账本告警自己。
    """
    declared_set = {item for item in (normalize_relpath(p) for p in declared) if item}
    ignored = {item for item in (normalize_relpath(p) for p in ignore_prefixes) if item}
    result: list[str] = []
    for path in changed:
        relative = normalize_relpath(path)
        if not relative:
            continue
        if _matches(relative, declared_set) or _matches(relative, ignored):
            continue
        result.append(relative)
    return result


def _matches(relative: str, patterns: set[str]) -> bool:
    """``relative`` 是否等于某个模式，或位于某个模式（目录）之下。"""
    return any(
        relative == item or relative.startswith(f"{item}/") for item in patterns
    )


# ---------------------------------------------------------------------------
# 内部：git 调用与解析
# ---------------------------------------------------------------------------


def _git_text(root: Path, args: list[str]) -> str | None:
    """跑一条只读 git 命令并返回 stdout；失败 / 超时 / 没有 git → ``None``。"""
    try:
        completed = subprocess.run(
            ["git", "-C", str(root), *args],
            capture_output=True,
            timeout=GIT_TIMEOUT_SECONDS,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if completed.returncode != 0:
        return None
    return completed.stdout.decode("utf-8", "replace")


def _resolve_git_path(root: Path, raw: str) -> Path | None:
    """解析 git 给出的路径（可能是相对仓库根的形态）。"""
    if not raw:
        return None
    candidate = Path(raw)
    if not candidate.is_absolute():
        candidate = root / candidate
    try:
        return candidate.resolve()
    except OSError:  # pragma: no cover - 极端路径
        return None


def _workspace_relative(absolute: Path, root: Path) -> str | None:
    """绝对路径 → 相对工作区的 POSIX 路径；在工作区之外返回 ``None``。"""
    try:
        relative = os.path.relpath(absolute, root)
    except ValueError:  # pragma: no cover - 跨盘符（Windows）时 relpath 会抛
        return None
    if relative == os.pardir or relative.startswith(os.pardir + os.sep):
        return None
    return normalize_relpath(relative)


def _parse_porcelain(text: str) -> list[tuple[str, str]]:
    """解析 `git status --porcelain`：返回 ``(路径, 状态)``。

    重命名条目形如 ``R  old -> new``，取**新路径**（改动发生在新路径上）。
    """
    entries: list[tuple[str, str]] = []
    for line in text.splitlines():
        if len(line) < 4:
            continue
        status, path = line[:2], line[3:].strip()
        if " -> " in path:
            path = path.split(" -> ", 1)[1].strip()
        if path:
            entries.append((path, status))
    return entries


def _stat_signature(path: Path) -> tuple[int, int]:
    """(大小, mtime_ns)；取不到（已删除 / 权限）记 ``(0, 0)``。"""
    try:
        stat = path.stat()
    except OSError:
        return 0, 0
    return stat.st_size, stat.st_mtime_ns


# ---------------------------------------------------------------------------
# 单任务执行窗口的检测（2026-10 从编排器拆入，行为不变）
# ---------------------------------------------------------------------------

# 未归因改动在 note 里内联展示的路径条数（其余进 warnings / 结构化字段）。
NOTE_PATH_COUNT = 4


class ExecutionWindowWatch:
    """单任务执行窗口的未归因改动检测（编排器每个任务一个实例）。

    构造即取"窗口前"快照（``enabled=False`` / 非 git 工作区 / 取快照失败 →
    不检测，与"检测过且干净"必须区分开）；``findings()`` **只算一次**（幂等）：
    取"窗口后"快照、算未归因路径、把人读提示写进 warnings 并发一条进度行；
    ``paths`` 是检测结果（``None`` = 未检测 / ``[]`` = 检测过且干净 / 非空 =
    路径），供 ``TaskResultRecord.unattributed_changes`` 使用。

    文案口径与本模块模块级约定一致：git 无法归因是谁改的——本任务自己的
    额外产物同样会落进来；**只提示不阻断**。
    """

    def __init__(
        self,
        *,
        task_id: str,
        workspace_root: str | Path,
        declared_paths: list[str],
        ignore_prefixes: list[str],
        warnings: list[str],
        progress_sink=None,
        enabled: bool = True,
    ) -> None:
        self._task_id = task_id
        self._root = Path(workspace_root)
        self._declared = [str(item) for item in declared_paths]
        self._ignore = [str(item) for item in ignore_prefixes]
        self._warnings = warnings
        self._progress_sink = progress_sink
        self._before = take_snapshot(self._root) if enabled else None
        self._done = False
        self._note = ""
        # None = 未检测（构造时就不检测）；[] / 非空由 findings() 首次调用后写入。
        self.paths: list[str] | None = None

    def findings(self) -> str:
        """窗口检测结果的一句话提示（不检测 / 干净时返回空串；只算一次）。"""
        if self._done:
            return self._note
        self._done = True
        if self._before is None:
            return ""
        after = take_snapshot(self._root)
        if after is None:
            return ""
        changed, baseline_moved = changed_paths(self._before, after)
        paths = unattributed_paths(
            changed, declared=self._declared, ignore_prefixes=self._ignore
        )
        self.paths = paths
        if baseline_moved:
            # HEAD 动了 → porcelain 的前后比较失去参照，这个窗口的检测**不可靠**。
            # 单独作为告警说清（不并进"有外部改动"里，那是两件事）。
            self._warnings.append(
                f"任务 {self._task_id}：执行窗口内 HEAD 发生了移动（有人提交），"
                "该窗口的工作区改动检测不可靠（改动可能已随提交从 porcelain 里消失）。"
            )
        if not paths:
            return ""
        shown = "、".join(paths[:NOTE_PATH_COUNT])
        more = (
            f"（另有 {len(paths) - NOTE_PATH_COUNT} 处，见 warnings）"
            if len(paths) > NOTE_PATH_COUNT
            else ""
        )
        self._warnings.append(
            f"任务 {self._task_id}：执行窗口内检测到 {len(paths)} 处未归因的工作区改动"
            f"（{shown}{'…' if len(paths) > NOTE_PATH_COUNT else ''}）。"
            "git 只能说明这些路径变了，无法说明是谁改的——可能是本任务的额外产物，"
            "也可能是另一个写者（主会话 / 另一进程）；若确有外部改动，"
            "本次验收的结论可能失真。"
        )
        emit_progress(
            self._progress_sink,
            "task",
            f"任务 {self._task_id}：执行窗口内有 {len(paths)} 处未归因改动"
            "（不在该任务声明产物内），验收结论可能失真。",
            {"task_id": self._task_id, "unattributed_changes": paths},
        )
        self._note = (
            f"注意：执行窗口内工作区出现 {len(paths)} 处「不属于本阶段声明产物」的改动"
            f"（{shown}）{more}。git 无法归因是谁改的（可能是本阶段的额外产物，"
            "也可能是主会话/另一进程同时在写），因此本次「验收通过」未必等于"
            "这些改动出自本阶段——需要人判断。"
        )
        return self._note


def to_workspace_relative(raw: str | Path, root: str | Path) -> str:
    """把（可能是相对进程 cwd 的）路径换算成相对工作区的 POSIX 路径。

    工作区之外 / 极端路径返回空串（调用方直接跳过即可）。
    ``state_path`` / ``artifacts_dir`` 等配置路径按进程 cwd 解析，而快照里的
    路径是**相对工作区根**的——不换算就会出现"忽略前缀对不上、自己人告警
    自己人"（2026-10 从编排器拆入；与 ``_workspace_relative`` 的区别见其调用）。
    """
    try:
        path = Path(raw)
        if not path.is_absolute():
            path = Path.cwd() / path
        relative = _workspace_relative(path.resolve(), Path(root).resolve())
    except (OSError, ValueError):  # pragma: no cover - 跨盘符 / 极端路径
        return ""
    return relative or ""
