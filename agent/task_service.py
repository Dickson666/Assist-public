"""任务编排服务层：编排器装配与运行的**唯一**入口（供 CLI 入口与 `task` 工具共用）。

**为什么需要它**：构造一个 `TaskOrchestrator` 要十来个参数（llm / 工具注册表 /
工作区 / 产物目录 / 两处修复轮上限 / 返工分流阈值 / 命令超时 / 权限策略 / 计划器
环境事实 / 进度落盘路径 / 进度出口）。此前只有 `chat.py` 的 `/task` 入口一处装配；
引入模型可调工具后若各写一份，两边必然漂移（其中"权限策略漏传"已经真发生过一次：
`TaskSession` 退回保守缺省门禁，执行 agent 写不了文件、跑不了命令，见
`AGENTS.md` 的「权限门禁接线」）。本模块把装配收敛成一处，
并把"目标长度上限"这个共享常量也搬到这里（`chat.py` 从本模块导入，既有引用路径不变）。

**后台运行**（`background=True`）：`/task` 是同步阻塞的，一次编排几分钟到几十分钟，
模型调一次就得干等。`start_background` 把编排放进后台线程并立即返回；结束时向
`progress_sink` 发一条提示（"只在结束时提示"），运行中的状态由 `background_snapshot()`
提供给 `task(action="status")`。

**同一时刻只允许一次编排（含后台）**——理由有三条：① **索引是共享文件**
（每个安全点都要 upsert 一次，两个编排并发写会互相覆盖条目与临时文件）；② 一次编排本身
已是几分钟到几十分钟的 LLM + 命令负载，叠起来既不可控也难观测；③ 进度行与成本归属会
交错，事后无法归因。因此 `run()` 与 `start_background()` 在已有编排时抛 `TaskBusyError`。

**这条不变量分两层实现（2026-10 三补；机制层已拆到 `agent/task_slots.py`）**：

- **进程内**：`_busy_reason` + `RLock`（同一实例的并发调用，文案最完整）；
- **进程间 / 同进程多实例**：`agent/process_lock.py::ProcessFileLock`，三把锁按固定顺序非阻塞获取：
  ① **进度索引槽位** `<索引文件>.lock`；② **本次编排的专属锁** `<stem>.d/<编排 id>.lock`；
  ③ **工作区租约** `<workspace.root>/data/task_workspace.lock`（`task.workspace_lock`，
  默认开）。**没有它们，`/task` 入口与 `task` 工具互不设防**：两处各自 `new` 一个
  `TaskOrchestrationService`（见 `chat.py` 的 `_run_task_goal` 与 `build_mode_runtimes`），
  进程内那把标志各算各的，"模型先起一个后台编排、用户随后敲 `/task`"就会真的并跑；
  两个 CLI 会话（两个进程）同理。
  锁由内核在进程退出时释放，不依赖 pid 存活探测或时间戳阈值；`state_path` 未配置时
  前两把为 `None`（库 / 测试口径不落盘，自然也不加锁），工作区租约则由
  `task.workspace_lock` 单独控制。**锁哪些文件**（路径与开关的派生，`_slot_targets`）
  仍是本服务的配置知识，经注入交给机制层。

**为什么需要第三把（工作区租约）**：前两把的 key 都是 `state_path`，而那只是**账本**。
`task.state_path` 与 `workspace.root` 是两个独立配置键，两个会话完全可能"账本不同、
工作区相同"——此时按账本串行等于没串行，而真正会被写坏的是工作区里的源码树：两次编排
同时改同一批文件，**双方的验收都会失真**（假绿会被写进可续跑的安全点并被 `resume` 复用；
假红会让本次误判成"验收条件不可满足"）。它**不覆盖主聊天循环**：主循环的写工具不经过
本模块、也不拿租约，所以"后台编排与主会话同时改工作区"仍是敞开的（那是另一件事）。

**多编排寻址（2026-10）**：`load_index()` / `resolve()` 供上层列出与选中某一次编排；
`run` / `start_background` / `load_state` 都接受可选 `orchestration_id`。id 由本层在
**编排开始前**定下来（未给就现生成）并作为产物目录命名空间下传——这样"后台编排正在跑"
时也能报出它属于哪一次。

**线程安全**：LLM 客户端每次调用自己 `urlopen`（无共享 session），工具注册表只读，
`ProgressSink` 的约定是"快速返回、不做 IO 阻塞"；唯一需要自己护住的就是上面的
单编排不变量（机制在 `agent/task_slots.py`：busy 标志管进程内、`ProcessFileLock`
管进程外）。后台线程里显式用
`llm_call_scope(..., user_visible=False)` 标注成本归属，避免"后台编排的花费被记成主
会话那一轮"或落成 unclassified。

硬边界：仅标准库 + `agent.task_*` / `agent.progress` / `cost`（只为一个语境标注
工具函数，`cost` 不反向依赖 `agent`）。
"""

from __future__ import annotations

import threading
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from time import monotonic
from typing import Any, Callable, Iterator

from agent.process_lock import ProcessFileLock
from agent.progress import ProgressSink, emit_progress
from agent.task_orchestrator import OrchestrationResult, TaskOrchestrator
from agent.task_planner import describe_planning_environment
from agent.task_slots import TaskSlotManager
from agent.task_state import (
    IndexLoadResult,
    OrchestrationIndexEntry,
    OrchestrationState,
    OrchestrationStateStore,
    new_orchestration_id,
)
from cost import llm_call_scope

__all__ = [
    "TASK_GOAL_MAX_CHARS",
    "TASK_PROGRESS_STAGE",
    "TaskServiceError",
    "TaskBusyError",
    "TaskGoalError",
    "TaskBackgroundJob",
    "TaskBackgroundStatus",
    "TaskOrchestrationService",
    "compact_text",
    "format_duration",
]

# /task 目标长度上限：防止把大文件整段误贴进目标（超出直接拒绝）。工具与 CLI 共用。
TASK_GOAL_MAX_CHARS = 20000

# 进度事件的阶段名：与 TaskOrchestrator 自己发的进度行同属 "task" 分组，
# 便于 CLI / GUI 把"编排层"的进度与工具循环进度分开看。
TASK_PROGRESS_STAGE = "task"

# LLM 成本归属标签（`llm_call_scope` 的 kind）。
_SCOPE_KIND = "task_orchestration"


class TaskServiceError(RuntimeError):
    """服务层可预期失败的根类型：调用方（工具）据此转成失败观测而非崩溃。"""


class TaskBusyError(TaskServiceError):
    """已有编排在跑（前台阻塞中 / 后台线程活跃中）。"""


class TaskGoalError(TaskServiceError):
    """目标本身不合法（空 / 超长）。"""


def compact_text(text: object, limit: int) -> str:
    """把任意文本压成单行紧凑片段（超长截断并标注原文长度）。

    用途是**面向模型的紧凑视图**（工具 content / 进度行）：多行内容在这两处只会
    占预算，所以换行折叠成空格；需要保留原格式的场景（`task action=detail` 的正文）
    走 `_clip` 那种保留换行的路径。
    """
    raw = " ".join(str(text or "").split())
    if len(raw) <= limit:
        return raw
    return raw[:limit] + f"…（已截断，原文 {len(raw)} 字符）"


def format_duration(seconds: float) -> str:
    """秒数转人读时长（后台编排动辄几分钟，报"2 分 10 秒"比"130.4 秒"好读）。"""
    total = max(0, int(seconds))
    if total < 60:
        return f"{total} 秒"
    minutes, rest = divmod(total, 60)
    if minutes < 60:
        return f"{minutes} 分 {rest} 秒"
    hours, minutes = divmod(minutes, 60)
    return f"{hours} 小时 {minutes} 分"


@dataclass
class TaskBackgroundJob:
    """一次后台编排的现场（进程内，不落盘；落盘的是编排进度本身）。

    字段刻意都是"可读快照"形态：`started_at` 用 `monotonic()` 而不是墙上时间，
    因为它的唯一用途是算"跑了多久"，不受系统时间调整影响。
    """

    job_id: int
    goal: str
    resume: bool
    started_at: float
    # 本次编排 id（多编排寻址；恢复路径下可能在结束前为空、由结果回填）。
    orchestration_id: str = ""
    thread: threading.Thread | None = None
    finished_at: float | None = None
    result: OrchestrationResult | None = None
    error: str = ""
    # 本次编排占用的跨进程锁（槽位 + 本次 id）。由**工作线程**在结束时释放：
    # 前台路径在 `run()` 的 `finally` 里放，后台路径没有那个调用栈，只能把锁交给 job。
    locks: tuple[ProcessFileLock, ...] = ()

    @property
    def running(self) -> bool:
        """线程是否仍活跃（未启动线程视为未运行）。"""
        return self.thread is not None and self.thread.is_alive()

    def elapsed_seconds(self) -> float:
        """已运行秒数（已结束则取结束时刻，不再增长）。"""
        end = self.finished_at if self.finished_at is not None else monotonic()
        return max(0.0, end - self.started_at)


@dataclass(frozen=True)
class TaskBackgroundStatus:
    """后台编排的只读快照（`task action=status` 的输入）。"""

    job_id: int
    goal: str
    resume: bool
    running: bool
    elapsed_seconds: float
    orchestration_id: str = ""
    result: OrchestrationResult | None = None
    error: str = ""


class TaskOrchestrationService:
    """编排器装配 + 同步/后台运行 + 进度读取。

    用法（`chat.py` 启动期构造一次，注入 `task` 工具；测试可注入
    `orchestrator_factory` 替身绕过真实编排）：

        service = TaskOrchestrationService(
            llm=primary_llm_client, tool_registry=tool_registry,
            task_config=app_config.task, workspace_root=app_config.workspace.root,
            permission_policy=tool_permission_policy,
            python_command=python_command, progress_sink=progress_sink,
        )
    """

    def __init__(
        self,
        *,
        llm,
        task_config,
        tool_registry=None,
        workspace_root: str | Path = ".",
        permission_policy=None,
        python_command: str = "",
        progress_sink: ProgressSink | None = None,
        orchestrator_factory: Callable[[], Any] | None = None,
        session_factory: Callable[[Any], Any] | None = None,
    ) -> None:
        """``task_config`` 为 `config.TaskConfig`（`chat.py` 传 `app_config.task`）。

        ``orchestrator_factory`` 优先于真实装配（测试替身，与 `chat.py` 里
        `_run_task_goal` 的注入口同一约定）；``session_factory`` 透传给
        `TaskOrchestrator` 用于脚本化假会话。

        早失败：既没有 ``orchestrator_factory`` 也没有 ``tool_registry`` /
        ``session_factory`` 时直接抛 ``ValueError`` —— 否则要等到第一次
        `action=run` 才在 `TaskOrchestrator` 构造处炸，排查成本高得多。
        """
        if (
            orchestrator_factory is None
            and tool_registry is None
            and session_factory is None
        ):
            raise ValueError(
                "TaskOrchestrationService 需要 tool_registry 或 session_factory "
                "至少其一（真实 TaskSession 需要工具注册表）。"
            )
        self._llm = llm
        self._task_config = task_config
        self._tool_registry = tool_registry
        self._workspace_root = Path(workspace_root)
        self._permission_policy = permission_policy
        self._python_command = python_command
        self._progress_sink = progress_sink
        self._orchestrator_factory = orchestrator_factory
        self._session_factory = session_factory
        # 单编排不变量的机制层（进程内 busy 标志 + 三把跨进程文件锁）：
        # "锁哪些文件"（_slot_targets）、异常类型与紧凑视图是本服务的知识，
        # 注入给管理器——机制细节见 agent/task_slots.py。
        self._slots = TaskSlotManager(
            targets=self._slot_targets,
            busy_error=TaskBusyError,
            note_compact=compact_text,
        )
        self._background: TaskBackgroundJob | None = None
        self._job_seq = 0

    # ---- 只读属性 --------------------------------------------------------

    @property
    def max_depth(self) -> int:
        """任务工具允许的最大嵌套深度（`task.max_depth`，缺省 1）。

        `1` = 主对话层可派发、任务会话内部不可再派发；`0` = 全层关闭。
        """
        return max(0, int(getattr(self._task_config, "max_depth", 1)))

    @property
    def max_orchestrations(self) -> int:
        """保留的历史编排上限（`task.max_orchestrations`，缺省 20；`0` = 不限）。"""
        return max(0, int(getattr(self._task_config, "max_orchestrations", 20)))

    @property
    def state_path(self) -> str:
        """**索引**文件路径（空串 = 不落盘，库 / 测试口径）。进度按编排分片存在同目录
        `<stem>.d/` 下，见 `agent/task_state.py`。"""
        return str(getattr(self._task_config, "state_path", "") or "")

    @property
    def artifacts_dir(self) -> str:
        """产物（交接物 / 简报）落盘目录。"""
        return str(getattr(self._task_config, "artifacts_dir", "artifacts"))

    @property
    def slot_lock_path(self) -> Path | None:
        """跨进程**编排槽位**锁文件（`<索引文件>.lock`；未配置 `state_path` 时为 None）。

        由索引路径派生而不是新增配置键——锁与它保护的索引必须同生共死，各配一处迟早漂移。
        """
        if not self.state_path:
            return None
        return Path(self.state_path).with_name(Path(self.state_path).name + ".lock")

    def orchestration_lock_path(self, orchestration_id: str) -> Path | None:
        """**某一次编排**专属的锁文件（分片目录下 `<编排 id>.lock`）。

        防止两个调用方同时操作同一次编排（最典型是两个会话都去 resume 同一个 id：它们会
        写同一个分片、同一个产物命名空间，互相覆盖）。新起编排的 id 是现生成的、不与任何人
        相同，所以这条锁平时不冲突——它是"槽位不变量一旦放开就到位的第二道闸"。
        """
        if not self.state_path or not orchestration_id:
            return None
        store = OrchestrationStateStore(self.state_path)
        return store.shard_dir / f"{orchestration_id}.lock"

    @property
    def workspace_lock_enabled(self) -> bool:
        """是否启用工作区租约（`task.workspace_lock`，缺省 True）。"""
        return bool(getattr(self._task_config, "workspace_lock", True))

    @property
    def workspace_watch_enabled(self) -> bool:
        """是否启用工作区外部改动检测（`task.workspace_watch`，缺省 True）。"""
        return bool(getattr(self._task_config, "workspace_watch", True))

    @property
    def plan_editing_enabled(self) -> bool:
        """是否启用计划编辑功能（`task.plan_editing`，缺省 False）。"""
        return bool(getattr(self._task_config, "plan_editing", False))

    @property
    def research_then_replan_enabled(self) -> bool:
        """是否启用先调研再规划（`task.research_then_replan`，缺省 False）。

        打开后，准入拒绝但 Planner 附带 research_goal 的目标会先派有界调研探针、
        读回结论再重新规划一次；失败回落为原拒绝（关闭时拒绝行为与从前一致）。
        """
        return bool(getattr(self._task_config, "research_then_replan", False))

    @property
    def workspace_lease_path(self) -> Path | None:
        """**工作区租约**锁文件（`<workspace_root>/data/task_workspace.lock`）。

        为什么需要它、以及为什么不能只靠 `state_path`：`task.state_path` 与
        `workspace.root` 是两个**独立**配置键，两个会话完全可能"账本不同、工作区相同"
        （相对 `state_path` 按各进程 cwd 解析，或两份配置指向同一棵树）。那时按
        `state_path` 串行等于没串行——而真正会被写坏的不是账本，是**工作区里的源码树**。

        路径语义：固定名（**刻意不带 `state_path` 的 stem**，否则又退回按账本串行的耦合），
        放在 `<workspace_root>/data/` 下——`data/` 是本仓既有的状态目录（默认索引就在
        `data/task_state.json`），不属于源码树；放在工作区**内部**而不是系统临时目录，
        是为了让"同一棵树 ⇒ 同一个锁文件"由文件系统自己保证：Windows 路径大小写不敏感、
        `resolve()` 收敛相对路径与 `..`，因此不需要另做 key 归一（用哈希 key 才需要，
        而那正是会把"同一棵树"算成两把锁的坑）。关闭开关（`task.workspace_lock=false`）
        时返回 None，退回"只按 `state_path` 串行"。
        """
        if not self.workspace_lock_enabled:
            return None
        return Path(self._workspace_root).resolve() / "data" / "task_workspace.lock"

    @property
    def workspace_root(self) -> Path:
        """工作区根（detail 读交接物文件时按它解析相对路径）。"""
        return self._workspace_root

    @property
    def progress_sink(self) -> ProgressSink | None:
        """进度出口（可为 None：观测缺失是合法状态）。"""
        return self._progress_sink

    # ---- 装配 -----------------------------------------------------------

    def build_orchestrator(self, orchestration_id: str = "") -> TaskOrchestrator:
        """构造一个编排器（参数口径与 `chat.py` 的 `/task` 路径逐项对齐）。

        ``orchestration_id`` 非空即固定本次编排的 id（恢复指定编排 / 后台运行预先定 id）；
        为空时由编排器在新起编排时现生成。
        """
        if self._orchestrator_factory is not None:
            return self._orchestrator_factory()
        config = self._task_config
        return TaskOrchestrator(
            llm=self._llm,
            tool_registry=self._tool_registry,
            session_factory=self._session_factory,
            workspace_root=self._workspace_root,
            artifacts_dir=config.artifacts_dir,
            planner_max_repair_rounds=config.planner_max_repair_rounds,
            max_repair_rounds=config.max_repair_rounds,
            resume_max_context_chars=config.resume_max_context_chars,
            command_timeout_seconds=config.command_timeout_seconds,
            permission_policy=self._permission_policy,
            planner_env_facts=describe_planning_environment(self._python_command),
            state_path=self.state_path,
            progress_sink=self._progress_sink,
            orchestration_id=orchestration_id,
            max_orchestrations=self.max_orchestrations,
            workspace_watch=self.workspace_watch_enabled,
            plan_editing_enabled=self.plan_editing_enabled,
            research_then_replan_enabled=self.research_then_replan_enabled,
        )

    def state_store(self) -> OrchestrationStateStore | None:
        """进度存储（未配置 `state_path` 时为 None，与编排器口径一致）。"""
        return OrchestrationStateStore(self.state_path) if self.state_path else None

    # ---- 多编排寻址（2026-10） ------------------------------------------

    def load_index(self) -> IndexLoadResult:
        """列出全部编排（新 → 旧）+ 自愈告警；未配置 `state_path` 时为空表。"""
        store = self.state_store()
        if store is None:
            return IndexLoadResult()
        return store.load_index()

    def list_entries(self) -> list[OrchestrationIndexEntry]:
        """全部编排条目（便捷入口，丢弃告警）。"""
        return self.load_index().entries

    def resolve(self, orchestration_id: str = "", *, resumable_only: bool = False) -> str:
        """把"要操作哪一次编排"解析成 id：给了就用它，否则取最近一次（可续跑）的。

        返回空串 = 没有可用的编排（调用方据此给"没有进度"的可行动提示）。
        """
        if orchestration_id:
            return orchestration_id
        store = self.state_store()
        if store is None:
            return ""
        return store.latest_id(resumable_only=resumable_only)

    def load_state(self, orchestration_id: str = "") -> OrchestrationState | None:
        """读回某次编排的进度（``orchestration_id`` 为空 = 最近一次）。

        不存在 / 格式不符 / 未配置 → None。
        """
        store = self.state_store()
        if store is None:
            return None
        return store.load(orchestration_id)

    # ---- 运行（同步） ---------------------------------------------------

    def run(
        self,
        goal: str,
        *,
        resume: bool = False,
        orchestration_id: str = "",
    ) -> OrchestrationResult:
        """同步跑完一次编排（阻塞至结束）；已有编排在跑时抛 ``TaskBusyError``。

        ``orchestration_id`` 非空 = 恢复/操作指定的那一次；为空时新起编排现生成 id
        （恢复则取最近一次可续跑的，由编排器给"没有可续跑"的说明）。
        """
        self._check_goal(goal, resume=resume)
        target = self._target_id(orchestration_id, resume=resume)
        with self._slots.orchestration_slot(
            target,
            f"同步编排 {target or '（待定）'}："
            f"{compact_text(goal, 80) or '（从落盘进度恢复）'}",
        ):
            orchestrator = self.build_orchestrator(orchestration_id=target)
            with self._llm_scope(background=False, resume=resume):
                return orchestrator.run(goal, resume=resume)

    def _target_id(self, orchestration_id: str, *, resume: bool) -> str:
        """定下本次要操作的编排 id（新起时现生成，恢复时取最近一次可续跑的）。"""
        if orchestration_id:
            return orchestration_id
        if resume:
            # 交给编排器处理"没有可续跑"的情况（它有最完整的说明文案）。
            return self.resolve(resumable_only=True)
        return new_orchestration_id()

    # ---- 运行（后台） ---------------------------------------------------

    def start_background(
        self,
        goal: str,
        *,
        resume: bool = False,
        orchestration_id: str = "",
    ) -> TaskBackgroundJob:
        """把一次编排放进后台线程并立即返回；结束时向进度出口发一条提示。

        ``orchestration_id`` 语义同 `run`（空 = 新起一次并现生成 id）。id 在这里就定下来
        并记进 job，因此"后台编排正在跑"时 `status` 也能报出它属于哪一次。

        返回的 job 是**现场快照对象**（同一实例由 `background_snapshot()` 复用），
        调用方只应读它，不要改。线程设为 daemon：进程退出时不该被一条后台编排
        拖住（代价是这次编排被中断，但安全点已落盘，可用 resume 续跑）。
        """
        self._check_goal(goal, resume=resume)
        target = self._target_id(orchestration_id, resume=resume)
        locks = self._slots.acquire(
            target,
            f"后台编排（准备中）{target or '（恢复）'}：{compact_text(goal, 80)}",
        )
        try:
            self._job_seq += 1
            job = TaskBackgroundJob(
                job_id=self._job_seq,
                goal=goal,
                resume=resume,
                started_at=monotonic(),
                orchestration_id=target,
                locks=locks,
            )
            self._background = job
            # 先占位（`_slots.acquire` 里已设"准备中"），拿到 job 号后换成可读的
            # 现场描述（只有过了 reserve 的那一个线程会走到这里，无需再加锁）。
            self._slots.update_reason(
                f"后台编排 #{job.job_id} {job.orchestration_id or '（恢复）'}："
                f"{compact_text(goal, 80)}"
            )
            thread = threading.Thread(
                target=self._background_worker,
                args=(job,),
                name=f"task-orchestration-{job.job_id}",
                daemon=True,
            )
            job.thread = thread
            # 提示先发再启动线程：让"已启动"一定先于编排自己的进度行出现（顺序稳定，
            # 也便于测试断言）。
            emit_progress(
                self._progress_sink,
                TASK_PROGRESS_STAGE,
                f"后台任务编排 #{job.job_id} 已启动："
                f"{compact_text(goal, 120) or '（从落盘进度恢复）'}"
                "（不阻塞主会话；进度用 task action=status 查看）",
                {
                    "job_id": job.job_id,
                    "resume": job.resume,
                    "background": True,
                    "orchestration_id": job.orchestration_id,
                },
            )
            thread.start()
        except BaseException:
            # 线程没起来 / 发提示失败：不能把槽位漏在手里（否则后续编排全被自己挡住）。
            self._slots.release_slot(locks)
            raise
        return job

    def _background_worker(self, job: TaskBackgroundJob) -> None:
        """后台线程主体：跑编排 → 记结果 → 发结束提示 → 释放单编排占用。

        异常一律收敛进 ``job.error``（不让线程静默死掉）：后台运行的失败没有
        返回值通道，`task action=status` 与这条进度行是**唯一**的暴露面。
        """
        result: OrchestrationResult | None = None
        try:
            orchestrator = self.build_orchestrator(
                orchestration_id=job.orchestration_id
            )
            with self._llm_scope(background=True, resume=job.resume):
                result = orchestrator.run(job.goal, resume=job.resume)
        except Exception as error:  # noqa: BLE001 —— 后台线程必须自己兜住一切
            job.error = f"{type(error).__name__}: {error}"
        finally:
            job.result = result
            if result is not None and result.orchestration_id:
                # 恢复路径下 id 可能由编排器解析而来（job 里那个可能是空的），以结果为准。
                job.orchestration_id = result.orchestration_id
            job.finished_at = monotonic()
            # 跨进程锁只能在这里放：后台路径没有前台那样的调用栈 finally。
            self._slots.release_slot(job.locks)
            emit_progress(
                self._progress_sink,
                TASK_PROGRESS_STAGE,
                self._completion_message(job),
                {
                    "job_id": job.job_id,
                    "background": True,
                    "finished": True,
                    "mode": result.mode if result is not None else "",
                    "error": job.error,
                    "orchestration_id": job.orchestration_id,
                },
            )

    def _completion_message(self, job: TaskBackgroundJob) -> str:
        """后台结束提示（"只在结束时提示"的那一条）。"""
        elapsed = format_duration(job.elapsed_seconds())
        label = f"后台任务编排 #{job.job_id}"
        if job.orchestration_id:
            label += f"（{job.orchestration_id}）"
        if job.error:
            return (
                f"{label} 异常结束（用时 {elapsed}）：{job.error}"
                "——可用 task action=status 查看落盘进度。"
            )
        result = job.result
        if result is None:  # 理论上不可达（有 result 或 error），防御性兜底
            return f"{label} 已结束（用时 {elapsed}），无结果。"
        if result.mode == "completed":
            return (
                f"{label} 已完成（用时 {elapsed}）："
                f"{compact_text(result.user_message, 200)}"
            )
        return (
            f"{label} 未完成（mode={result.mode}，用时 {elapsed}）："
            f"{compact_text(result.user_message or '；'.join(result.errors), 200)}"
            "——可用 task action=status / detail 查看。"
        )

    def background_snapshot(self) -> TaskBackgroundStatus | None:
        """后台编排的只读快照（无后台编排时 None）。

        已结束的 job **保留**到下一次启动：它承载"结束时提示"的落点，也让
        `action=status` 能报"上次后台编排的结局"，不必依赖模型记住那条进度行。

        无锁说明（2026-10 拆分槽位层时厘清）：旧实现这里持 `_lock`，但那把锁
        同步的只是 `start_background` 里的赋值段——job 引用的赋值本身原子，
        而 worker 对 job 字段的变动**从来就不在锁内**。busy 状态已随机制层
        移到 `agent/task_slots.py`，这里读单个引用 + job 字段，无需再加锁。
        """
        job = self._background
        if job is None:
            return None
        return TaskBackgroundStatus(
            job_id=job.job_id,
            goal=job.goal,
            resume=job.resume,
            running=job.running,
            elapsed_seconds=job.elapsed_seconds(),
            orchestration_id=job.orchestration_id,
            result=job.result,
            error=job.error,
        )

    # ---- 内部：参数校验 ---------------------------------------------------

    def _check_goal(self, goal: str, *, resume: bool) -> None:
        """目标校验：恢复路径不看 goal（续跑的目标取落盘进度里的原文）。"""
        if resume:
            return
        if not str(goal or "").strip():
            raise TaskGoalError(
                "缺少 goal：action=run 必须给出要编排的宏观目标"
                "（要从中断点续跑请用 action=resume）。"
            )
        if len(goal) > TASK_GOAL_MAX_CHARS:
            raise TaskGoalError(
                f"目标过长（{len(goal)} 字符 > 上限 {TASK_GOAL_MAX_CHARS}），已拒绝；"
                "请把目标拆小后重试。"
            )

    # ---- 内部：槽位目标派生（机制层在 agent/task_slots.py） --------------

    def _slot_targets(self, orchestration_id: str) -> list[tuple[str, Path, str]]:
        """本次编排要占用的锁：``(种类, 路径, 人读说明)``——注入给 ``TaskSlotManager``。

        顺序固定为 **进度索引槽位 → 本次 id → 工作区租约**。因为三把锁都是**非阻塞**获取
        （抢不到就立刻抛），顺序只决定"先报哪种冲突"，不构成死锁条件。

        路径与开关的派生是本服务的配置知识（``state_path`` / ``workspace_lock`` /
        工作区根），所以这一小段留在服务层；获取 / 释放 / 冲突文案在机制层。
        """
        targets: list[tuple[str, Path, str]] = []
        slot = self.slot_lock_path
        if slot is not None:
            # 措辞要与事实一致：槽位锁就是**本会话这份** state_path 的锁，占用者与你共用
            # 同一份索引——所以下文的 `task action=status` 确实看得到它（与工作区租约相反）。
            targets.append(("slot", slot, "本会话这份进度索引（task.state_path）上的另一次编排"))
        per_id = self.orchestration_lock_path(orchestration_id)
        if per_id is not None:
            targets.append(("orchestration", per_id, f"编排 {orchestration_id} 的另一次运行"))
        lease = self.workspace_lease_path
        if lease is not None:
            targets.append(("workspace", lease, f"工作区 {lease.parent.parent}"))
        return targets

    @contextmanager
    def _llm_scope(self, *, background: bool, resume: bool) -> Iterator[None]:
        """给本次编排的 LLM 调用打成本标签。

        `user_visible` 用三态语义：后台编排显式 `False`（它是后台开销，不该混进
        主会话那一轮的账），前台编排留 `None`（由外层上下文继承——它确实发生在
        用户那一轮里）。不给标签的话，前台会继承主循环的 kind 而错记成对话轮次，
        后台会落成 `unclassified`。
        """
        with llm_call_scope(
            self._llm,
            _SCOPE_KIND,
            labels={
                "mode": "background" if background else "foreground",
                "resume": "1" if resume else "0",
            },
            user_visible=False if background else None,
        ):
            yield
