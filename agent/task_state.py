"""编排进度的多编排存储：索引 + 分片（AGENTS.md「恢复」）。

**为什么需要它**：编排一次要跑 3~5 个宏观任务、花几分钟到几十分钟。原实现把全部进度
写进**单个文件**（`task.state_path` 全量重写），于是：① 同一时刻只保留一次编排的进度，
新起一次就覆盖上一次，"历史与多编排并存"根本没有落点；② 想按 id 寻址（查看/恢复某一次）
也无从下手——状态里**连一个编排 id 都没有**。

**存储布局**：`task.state_path` 是**索引文件**，真正的进度按编排**分片**存放：

    data/task_state.json            ← 索引：条目 = {id, goal, mode, 计数, 时间戳, state_file}
    data/task_state.d/<orch_id>.json ← 分片：单次编排的全量进度（含 plan 与逐任务记录）

选这个布局而不是"单文件 id-keyed"（`harness/pending.py::LoopStateStore` 那套范式）的理由：
分片后**写放大有界**（安全点只重写自己那一次，不必把所有历史一起重写，而 `task_results`
里含验收命令输出，体量会随历史增长）、**损坏隔离**（一个分片坏掉只毁一次编排）、
**列表 O(1)**（索引里就有摘要，不必解析全部分片）。

**写序**：先写分片、再 upsert 索引 —— 索引因此**永不**指向不存在的分片。两处都用
`<name>.<pid>.<rand>.tmp` + `os.replace` 原子替换（进程可能在任意时刻死掉，半截 JSON
比不落盘更糟）。tmp 名带 pid + 随机后缀而不是固定的 `<name>.tmp`：修它的时候编排槽位
不变量**还只在进程内生效**（2026-10 三补前），两个 CLI 会话各自持有一个存储实例、会写
同一个索引文件，固定 tmp 名让它们撞同一个临时文件（半截 JSON，或一方 `os.replace` 时
tmp 已被对方搬走）。**现在虽然有了跨进程锁（见下），带 pid + 随机的临时名仍然要留着**：
锁会降级（无锁原语 / 锁文件建不出来时退回只是"进程内互斥"），而原子写的正确性不该依赖
另一套机制是否可用。

**自愈（只读期，不改盘）**：加载索引时做两向核对——索引有项但分片缺失 → 剔除该项；
`*.d/` 里有索引未登记的分片 → 从分片内容补出条目。两向都记 warning 交给调用方呈现。
不在这里写回：读操作不该有副作用，"下次 save 顺手把索引写正"已经足够。

**保留策略**：`prune(max_entries, protect=…)` 按创建时间最旧优先淘汰（`protect` 用来
保护正在跑的编排）。上限 `0` = 不限；淘汰是**软上限**（受保护的条目可以超出）。

**旧文件**：旧版单槽文件是 `{"format": "task_orchestration_state", "version": 1, "state": …}`，
而索引的 `format` 是 `task_orchestration_index` —— 不匹配即当"没有索引"忽略（与
`LoopStateStore` 同一处置口径：宁可让用户重跑，也不按猜测的旧结构继续派发）。

**跨进程互斥**：`ProcessFileLock`（OS 级文件锁 + `LockBusyError`）已按职责拆到
`agent/process_lock.py`（2026-10：通用原语、零 task 依赖；"锁哪些文件"的三层
槽位策略在 `agent/task_slots.py` 与服务层）——本模块**重导出**这些名字，
既有导入路径（服务层 / 测试 / 子进程脚本字面量 `from agent.task_state import
ProcessFileLock`）全部不变。锁文件与分片同目录且是 `<名字>.lock`（分片列目录
只 glob `*.json`，因此不会被误当分片）。

**硬边界**：仅标准库 + `agent.task_plan`（纯数据层）+ `agent.process_lock`
（重导出）。**刻意不 import
`agent.task_orchestrator`**（那会造成循环依赖）：`task_results` 以 JSON dict 形态存储，
类型化还原（`TaskResultRecord.from_dict`）由编排层负责。
"""

from __future__ import annotations

import json
import os
import uuid
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

from agent.process_lock import (  # noqa: F401 —— 兼容重导出（归属与理由见上）
    LOCK_PRIMITIVE_AVAILABLE,
    LockBusyError,
    ProcessFileLock,
)
from agent.task_plan import TaskPlan

__all__ = [
    "STORAGE_FORMAT",
    "STORAGE_VERSION",
    "INDEX_FORMAT",
    "INDEX_VERSION",
    "MODE_RUNNING",
    "ACCEPTED_STATUSES",
    "LOCK_PRIMITIVE_AVAILABLE",
    "LockBusyError",
    "ProcessFileLock",
    "new_orchestration_id",
    "OrchestrationState",
    "OrchestrationIndexEntry",
    "IndexLoadResult",
    "OrchestrationStateStore",
]

# 分片文件格式标记（v2：加入 orchestration_id / created_at；v1 单槽文件不再被读）。
STORAGE_FORMAT = "task_orchestration_state"
STORAGE_VERSION = 2
# 索引文件格式标记：与分片**必须不同**，否则旧单槽文件会被误当索引。
INDEX_FORMAT = "task_orchestration_index"
INDEX_VERSION = 1

# 运行中标记：编排尚未走到结局，是最常见的"可恢复"状态。终态由编排层写入
# （"completed" / "failed" / "rejected"），恢复与否由**逐任务记录**决定，不由它决定。
MODE_RUNNING = "running"

# 被计划层接受的阶段状态（与编排层的 TaskResultRecord.status 口径一致）。
ACCEPTED_STATUSES = frozenset({"accepted", "rework_accepted"})


def _now() -> str:
    """当前 UTC 时间（ISO 8601，人读 + 可比较 + 字典序即时间序）。"""
    return datetime.now(timezone.utc).isoformat()


def new_orchestration_id() -> str:
    """生成编排 id：``orch-<UTC 紧凑时间戳>-<4 hex>``。

    形态理由：**时间戳在前**使字典序即创建序（"最近一次"不需要额外字段）；
    人可读（排查时一眼看出是哪天哪一刻）；文件名安全（无冒号等 Windows 非法字符）；
    后缀随机避免同秒并发撞号；不含任何机器路径信息。
    """
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"orch-{stamp}-{uuid.uuid4().hex[:4]}"


@dataclass(frozen=True)
class OrchestrationState:
    """一次编排的可落盘进度快照（JSON 往返无损）。

    ``task_results`` 是 ``TaskResultRecord.to_dict()`` 的列表，按拓扑序 / 跳过顺序；
    ``warnings`` 累积（恢复时把上次运行的告警一并带回，避免"警告只在中断前那一次
    可见"）。``mode`` 为 ``MODE_RUNNING`` 时表示还有任务没走完。
    """

    # 用户目标原文（恢复时用它核对"这次要续跑的是不是同一个目标"）。
    goal: str
    # 计划（契约 DAG）；规划期就失败 / 被拒时不会有落盘，故正常进度里它非空。
    plan: TaskPlan | None = None
    # 进度状态：running（未走完）/ completed / failed / rejected。
    mode: str = MODE_RUNNING
    # 已完成任务的结果记录（dict 形态，类型化还原由编排层做）。
    task_results: list[dict] = field(default_factory=list)
    # 增量告警（把控评估非法默认接受、简报不可读、交接物缺失等）。
    warnings: list[str] = field(default_factory=list)
    # 规划阶段错误（非空时通常只有 running 之外的终态才有意义）。
    errors: list[str] = field(default_factory=list)
    # 准入拒绝原因（mode="rejected" 时非空）。
    rejection_reason: str = ""
    # 终态时面向用户的一句话汇总（恢复已完成编排时原样呈现）。
    user_message: str = ""
    # 编排 id（多编排寻址的句柄；空串时由 save 补一个，见 OrchestrationStateStore.save）。
    orchestration_id: str = ""
    # 首次落盘时间（由 save 盖戳一次，此后不变——保留策略按它淘汰最旧）。
    created_at: str = ""
    # 最后一次落盘时间（由 save 每次盖戳）。
    updated_at: str = ""

    def to_dict(self) -> dict:
        """转成可 JSON 序列化的 dict（嵌套 TaskPlan 一并转换）。"""
        return {
            "goal": self.goal,
            "plan": self.plan.to_dict() if self.plan is not None else None,
            "mode": self.mode,
            "task_results": [dict(item) for item in self.task_results],
            "warnings": list(self.warnings),
            "errors": list(self.errors),
            "rejection_reason": self.rejection_reason,
            "user_message": self.user_message,
            "orchestration_id": self.orchestration_id,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }

    @classmethod
    def from_dict(cls, payload: dict) -> "OrchestrationState":
        """从 dict 重建（缺失字段取默认值，JSON 往返无损）。"""
        plan_payload = payload.get("plan")
        return cls(
            goal=payload.get("goal", ""),
            plan=TaskPlan.from_dict(plan_payload) if isinstance(plan_payload, dict) else None,
            mode=payload.get("mode", MODE_RUNNING),
            task_results=[
                dict(item) for item in (payload.get("task_results") or []) if isinstance(item, dict)
            ],
            warnings=[str(item) for item in (payload.get("warnings") or [])],
            errors=[str(item) for item in (payload.get("errors") or [])],
            rejection_reason=payload.get("rejection_reason", ""),
            user_message=payload.get("user_message", ""),
            orchestration_id=payload.get("orchestration_id", ""),
            created_at=payload.get("created_at", ""),
            updated_at=payload.get("updated_at", ""),
        )

    # ---- 派生视图（索引与寻址用，不落盘） --------------------------------

    def planned_count(self) -> int:
        """计划里的阶段数（plan 缺失时退化为已落记录的条数）。"""
        if self.plan is not None and self.plan.contracts:
            return len(self.plan.contracts)
        return len(self.task_results)

    def accepted_count(self) -> int:
        """已被计划层接受的阶段数。"""
        return sum(
            1
            for item in self.task_results
            if str(item.get("status") or "") in ACCEPTED_STATUSES
        )


@dataclass(frozen=True)
class OrchestrationIndexEntry:
    """索引里的一条编排摘要（列表视图与寻址只需它，不必打开分片）。"""

    orchestration_id: str
    goal: str = ""
    mode: str = MODE_RUNNING
    created_at: str = ""
    updated_at: str = ""
    planned_count: int = 0
    accepted_count: int = 0

    @property
    def resumable(self) -> bool:
        """是否还有可续跑的余地（未走完，或存在未被接受的阶段）。"""
        return self.mode == MODE_RUNNING or self.accepted_count < self.planned_count

    def to_dict(self) -> dict:
        """转成可 JSON 序列化的 dict。"""
        return {
            "orchestration_id": self.orchestration_id,
            "goal": self.goal,
            "mode": self.mode,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "planned_count": self.planned_count,
            "accepted_count": self.accepted_count,
        }

    @classmethod
    def from_dict(cls, payload: dict) -> "OrchestrationIndexEntry":
        """从 dict 重建（缺失字段取默认值）。"""
        return cls(
            orchestration_id=str(payload.get("orchestration_id") or ""),
            goal=str(payload.get("goal") or ""),
            mode=str(payload.get("mode") or MODE_RUNNING),
            created_at=str(payload.get("created_at") or ""),
            updated_at=str(payload.get("updated_at") or ""),
            planned_count=int(payload.get("planned_count") or 0),
            accepted_count=int(payload.get("accepted_count") or 0),
        )


@dataclass(frozen=True)
class IndexLoadResult:
    """一次索引读取的结果：条目（新→旧）+ 自愈告警。

    把 warning 作为返回值而不是打印 / 回写：数据层保持无副作用，是否呈现、是否
    写回由调用方（编排器 / 服务层 / 工具）决定。
    """

    entries: list[OrchestrationIndexEntry] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def _entry_from_state(state: OrchestrationState) -> OrchestrationIndexEntry:
    """由分片内容构造索引条目（自愈补入与 save 共用同一口径）。"""
    return OrchestrationIndexEntry(
        orchestration_id=state.orchestration_id,
        goal=state.goal,
        mode=state.mode,
        created_at=state.created_at,
        updated_at=state.updated_at,
        planned_count=state.planned_count(),
        accepted_count=state.accepted_count(),
    )


class OrchestrationStateStore:
    """编排进度的落盘存储：**索引文件 + 每编排一个分片**（原子替换）。

    与 `LoopStateStore` 的差别：那边构造时全量读入内存、之后读写走内存；这边**不做
    内存缓存**——每次 `save` 只写自己那一个分片与索引，`load` / `load_index` 按需读盘。
    进度文件体量小、跨进程恢复才是唯一目的，缓存只会带来"内存与磁盘不一致"的风险。

    类名刻意**不叫** `TaskStateStore`：那是 2026-09 随旧任务子系统删除的
    `agent_tools/task_tools.py` 里的类名（AGENTS.md 以"全仓零命中"作为"已删除"的
    判据），重名会让后续排查据此得出错误结论。
    """

    def __init__(self, state_path: str | Path) -> None:
        """``state_path`` 为**索引文件**路径（相对路径按当前工作目录解析）。

        分片目录由它派生：同目录下 `<stem>.d/`（如 `data/task_state.json` →
        `data/task_state.d/`）。派生而不是新增配置键，是为了不改 `task` 配置段的形状。
        """
        self.path = Path(state_path)

    # ---- 路径 -----------------------------------------------------------

    @property
    def shard_dir(self) -> Path:
        """分片目录（同目录、`<stem>.d`）。"""
        return self.path.parent / f"{self.path.stem}.d"

    def shard_path(self, orchestration_id: str) -> Path:
        """某个编排的分片路径。"""
        return self.shard_dir / f"{orchestration_id}.json"

    # ---- 读 -------------------------------------------------------------

    def exists(self) -> bool:
        """索引文件是否存在（不判断内容是否可用）。"""
        return self.path.is_file()

    def load_index(self) -> IndexLoadResult:
        """读索引（含两向自愈）；索引缺失 / 格式不符 / 坏 JSON → 空条目 + 告警。

        自愈规则见模块 docstring：只读期不写回，因此不会因为一次读取就把磁盘改掉。
        """
        entries, warnings = self._read_index()
        known = {entry.orchestration_id: entry for entry in entries}
        healed: list[OrchestrationIndexEntry] = []
        dropped: list[str] = []

        # 方向一：索引有项、分片没了 → 剔除（否则列表里会一直挂着读不到的条目）。
        for entry in entries:
            if self.shard_path(entry.orchestration_id).is_file():
                healed.append(entry)
            else:
                dropped.append(entry.orchestration_id)
        if dropped:
            warnings.append(
                "索引里有 "
                + "、".join(repr(item) for item in sorted(dropped))
                + " 条编排找不到对应的进度分片，已从列表中剔除。"
            )

        # 方向二：分片在、索引没登记 → 从分片补出条目（索引写失败 / 手工删除索引时保命）。
        if self.shard_dir.is_dir():
            for shard in sorted(self.shard_dir.glob("*.json")):
                orchestration_id = shard.stem
                if orchestration_id in known and shard.is_file():
                    continue
                state = self._read_shard(shard)
                if state is None:
                    warnings.append(
                        f"进度分片 {shard.name} 不可读（坏 JSON / 格式或版本不符），已忽略。"
                    )
                    continue
                healed.append(
                    replace(_entry_from_state(state), orchestration_id=orchestration_id)
                )
                warnings.append(
                    f"索引里没有登记编排 {orchestration_id!r}，已按它的进度分片补入列表"
                    "（下次落盘时会写正索引）。"
                )

        return IndexLoadResult(entries=_sorted_entries(healed), warnings=warnings)

    def load(self, orchestration_id: str = "") -> OrchestrationState | None:
        """读回某次编排的进度；``orchestration_id`` 为空时取**最近一次**。

        文件不存在 / 不可读 / 格式或版本不符 → None（当没有进度）。
        """
        target = orchestration_id or self.latest_id()
        if not target:
            return None
        return self._read_shard(self.shard_path(target))

    def latest_id(self, *, resumable_only: bool = False) -> str:
        """最近一次编排的 id（``resumable_only`` 时取最近一次**可续跑**的）。

        无可用条目时返回空串——调用方据此给"没有进度"的可行动提示。
        """
        entries = self.load_index().entries
        for entry in entries:
            if not resumable_only or entry.resumable:
                return entry.orchestration_id
        return ""

    # ---- 写 -------------------------------------------------------------

    def save(self, state: OrchestrationState) -> OrchestrationState:
        """原子写分片 + upsert 索引项，返回盖好 id 与时间戳的状态。

        - ``orchestration_id`` 为空时**补一个**（本方法是唯一写入口；宁可在这里补，
          也不要让编排跑到一半因为缺 id 而崩）；
        - ``created_at`` 只在**首次**落盘时盖戳：入参为空且分片已存在时，沿用分片里
          原有的创建时间。这一条是必要的——编排每个安全点都会新建一个
          ``OrchestrationState`` 传进来，若每次都重新盖戳，"创建时间"就退化成"最后
          落盘时间"，按它排序与淘汰最旧会整体失准；
        - 失败时抛 ``OSError``（磁盘满 / 只读目录 / 父路径是文件等）——是否降级为
          告警由调用方决定：落盘失败不该让已经跑起来的编排白跑。
        """
        stamped = state
        if not stamped.orchestration_id:
            stamped = replace(stamped, orchestration_id=new_orchestration_id())
        if not stamped.created_at:
            existing = self._read_shard(self.shard_path(stamped.orchestration_id))
            stamped = replace(
                stamped,
                created_at=(existing.created_at if existing else "") or _now(),
            )
        stamped = replace(stamped, updated_at=_now())

        # 写序：先分片、后索引（索引永不指向不存在的分片）。
        self.shard_dir.mkdir(parents=True, exist_ok=True)
        _atomic_write_json(
            self.shard_path(stamped.orchestration_id),
            {
                "format": STORAGE_FORMAT,
                "version": STORAGE_VERSION,
                "state": stamped.to_dict(),
            },
        )
        entry = _entry_from_state(stamped)
        entries = [
            item
            for item in self.load_index().entries
            if item.orchestration_id != stamped.orchestration_id
        ]
        entries.append(entry)
        self._write_index(entries)
        return stamped

    def prune(self, max_entries: int, *, protect: Iterable[str] = ()) -> list[str]:
        """按上限淘汰最旧编排，返回被删掉的 id 列表（``max_entries <= 0`` 不淘汰）。

        ``protect`` 用来保护**正在跑**的编排：上限因此是**软**的——受保护条目宁可超出
        也不删（删掉正在写的分片比多留几条历史糟得多）。
        """
        if max_entries <= 0:
            return []
        protected = set(protect)
        entries = self.load_index().entries
        keep: list[OrchestrationIndexEntry] = []
        removed: list[str] = []
        # entries 已按新→旧排序：从头保留到上限，其余淘汰；受保护的一律保留。
        for index, entry in enumerate(entries):
            if index < max_entries or entry.orchestration_id in protected:
                keep.append(entry)
                continue
            try:
                self.shard_path(entry.orchestration_id).unlink()
            except FileNotFoundError:
                pass  # 分片本就不在：索引收口即可。
            except OSError:
                # 分片删不掉（被占用 / 权限）：**保留索引项**，下次 prune 再试——
                # 只删索引会让分片变成"索引未登记的孤儿"，下次读取又被自愈捡回来。
                keep.append(entry)
                continue
            removed.append(entry.orchestration_id)
        if not removed:
            return []
        self._write_index(keep)
        return removed

    def clear(self, orchestration_id: str) -> bool:
        """删除**一次**编排（分片 + 索引项）；返回是否真的删掉了。"""
        if not orchestration_id:
            return False
        shard = self.shard_path(orchestration_id)
        removed_file = False
        try:
            shard.unlink()
            removed_file = True
        except FileNotFoundError:
            pass
        except OSError:
            return False
        entries = [
            item
            for item in self.load_index().entries
            if item.orchestration_id != orchestration_id
        ]
        had_entry = len(entries) != len(self.load_index().entries)
        if had_entry or removed_file:
            self._write_index(entries)
        return had_entry or removed_file

    def clear_all(self) -> int:
        """删除全部编排（分片目录 + 索引），返回被清掉的条目数。"""
        entries = self.load_index().entries
        for entry in entries:
            try:
                self.shard_path(entry.orchestration_id).unlink()
            except OSError:
                pass
        try:
            self.path.unlink()
        except FileNotFoundError:
            pass
        except OSError:
            pass
        # 清掉未被索引登记、但仍留在盘上的孤儿分片（否则下次自愈会把它们捡回来）。
        if self.shard_dir.is_dir():
            for shard in self.shard_dir.glob("*.json"):
                try:
                    shard.unlink()
                except OSError:
                    continue
        return len(entries)

    # ---- 内部：读写原语 -------------------------------------------------

    def _read_index(self) -> tuple[list[OrchestrationIndexEntry], list[str]]:
        """读索引文件本身（不含分片核对）；不可用时给空表 + 告警。"""
        try:
            payload = json.loads(self.path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return [], []
        except (OSError, ValueError) as error:
            return [], [
                f"编排索引不可读（{self.path.as_posix()}）：{type(error).__name__}: {error}"
                "——已按「没有索引」继续，分片仍会被逐个捡回。"
            ]
        if not isinstance(payload, dict) or payload.get("format") != INDEX_FORMAT:
            return [], [
                f"编排索引格式不符（{self.path.as_posix()}），已按「没有索引」继续"
                "（旧版单槽进度文件不会被读取）。"
            ]
        if payload.get("version") != INDEX_VERSION:
            return [], [
                f"编排索引版本不符（{self.path.as_posix()}），已按「没有索引」继续。"
            ]
        raw = payload.get("orchestrations")
        if not isinstance(raw, list):
            return [], []
        entries: list[OrchestrationIndexEntry] = []
        skipped = 0
        for item in raw:
            if not isinstance(item, dict):
                skipped += 1
                continue
            entry = OrchestrationIndexEntry.from_dict(item)
            if not entry.orchestration_id:
                skipped += 1
                continue
            entries.append(entry)
        warnings = []
        if skipped:
            warnings.append(f"编排索引里有 {skipped} 条条目结构不合法，已忽略。")
        return entries, warnings

    def _write_index(self, entries: list[OrchestrationIndexEntry]) -> None:
        """整份重写索引（先排序，保证盘上顺序即列表顺序）。"""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        _atomic_write_json(
            self.path,
            {
                "format": INDEX_FORMAT,
                "version": INDEX_VERSION,
                "updated_at": _now(),
                "orchestrations": [
                    entry.to_dict() for entry in _sorted_entries(entries)
                ],
            },
        )

    def _read_shard(self, path: Path) -> OrchestrationState | None:
        """读一个分片（格式 / 版本不符或坏 JSON → None）。"""
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        if not isinstance(payload, dict):
            return None
        if payload.get("format") != STORAGE_FORMAT:
            return None
        if payload.get("version") != STORAGE_VERSION:
            return None
        raw_state = payload.get("state")
        if not isinstance(raw_state, dict):
            return None
        try:
            return OrchestrationState.from_dict(raw_state)
        except (TypeError, ValueError):
            return None


def _sorted_entries(
    entries: Iterable[OrchestrationIndexEntry],
) -> list[OrchestrationIndexEntry]:
    """按"新 → 旧"排序（创建时间字典序即时间序；同刻用 id 兜底，保证确定性）。"""
    return sorted(
        entries,
        key=lambda item: (item.created_at, item.orchestration_id),
        reverse=True,
    )


def _atomic_write_json(path: Path, payload: dict) -> None:
    """同目录 tmp + ``os.replace`` 原子写（半截 JSON 比不落盘更糟）。

    tmp 名带 pid + 随机后缀（不是固定的 ``<name>.tmp``）：两个进程写同一目标时——最典型
    的是两个 CLI 会话各跑自己的编排，都会 upsert 同一个索引文件——固定名会让它们撞同一个
    临时文件，出现半截 JSON，或一方 ``os.replace`` 时 tmp 已被对方搬走而抛
    ``FileNotFoundError``。改名后各写各的 tmp，``os.replace`` 本身仍是原子的。
    跨进程锁（`ProcessFileLock`）现在通常会让这种并发根本发生不了，但**锁会降级**，
    原子写的正确性不该依赖另一套机制是否可用——所以这里的 pid + 随机后缀要一直留着。
    """
    temp_path = path.with_name(
        f"{path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp"
    )
    temp_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    os.replace(temp_path, path)
