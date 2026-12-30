"""编排进度的**多编排**存储测试（agent/task_state.py：索引 + 分片）。

覆盖：
- `OrchestrationState` / `OrchestrationIndexEntry` 的构造默认值与 JSON 往返无损
  （含 2026-10 新增的 `orchestration_id` / `created_at`）；
- `save`：父目录自动创建、盖 id 与时间戳、**`created_at` 只在首次落盘时定**
  （后续安全点沿用分片里的原值）、入参不被 mutate、原子写不留 `.tmp`；
- 索引与分片的**格式标记各自独立**（旧单槽文件 format 是 state，索引是 index，
  因此旧文件不会被误当索引读取）；
- `load` / `latest_id` / `resolve` 的寻址语义：按 id、缺省取最近一次、可续跑筛选；
- **自愈两向**：索引有项但分片缺失 → 剔除；分片在但索引未登记 → 补入（都不写盘）；
- `prune`：按创建时间淘汰最旧、`protect` 保护在跑的、上限 0 = 不限、软上限；
- `clear` / `clear_all` 的返回值与幂等；
- `load` 的"当没有进度"路径：索引坏 JSON / 格式或版本不符 / 结构不对，
  以及分片层的同样四种拒绝；
- **跨进程互斥原语** `ProcessFileLock`（2026-10 三补）：同进程不同实例互斥、同实例重入、
  持有者信息与 `note` 可读、锁文件建不出来时降级，以及**持有者进程被强杀后锁由内核释放**
  （真起子进程验证，不靠陈旧阈值）；
- **接口边界**：`OrchestrationStateStore` 只认 dict 形态的 task_results（类型化还原留给
  编排层），因此模块刻意不 import `agent.task_orchestrator`（防循环依赖）。

临时文件只写 `data/_t11_scratch/`，teardown 整体清理。
"""

from __future__ import annotations

import json
import os
import pathlib
import shutil
import subprocess
import sys
import time
import unittest

from agent.task_plan import TaskContract, TaskPlan, VerifySpec
from agent.task_state import (
    INDEX_FORMAT,
    INDEX_VERSION,
    LOCK_PRIMITIVE_AVAILABLE,
    MODE_RUNNING,
    STORAGE_FORMAT,
    STORAGE_VERSION,
    LockBusyError,
    OrchestrationIndexEntry,
    OrchestrationState,
    OrchestrationStateStore,
    ProcessFileLock,
    new_orchestration_id,
)

SCRATCH = pathlib.Path("data") / "_t11_scratch"


def wait_until(predicate, timeout: float = 5.0) -> bool:
    """有界轮询等待（不固定 sleep 拖慢套件，也不无限等）。"""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.02)
    return predicate()


def make_plan() -> TaskPlan:
    """两阶段计划（a → b），字段带非默认值以便往返断言。"""
    return TaskPlan(
        goal="交付示例服务",
        contracts=[
            TaskContract(id="a", title="实现数据层", verify=VerifySpec(commands=["ls"])),
            TaskContract(id="b", title="实现接口层", depends_on=["a"]),
        ],
    )


def make_record(task_id: str = "a", *, status: str = "accepted") -> dict:
    """一条任务结果记录（dict 形态，与 TaskResultRecord.to_dict() 同构）。"""
    return {
        "task_id": task_id,
        "status": status,
        "redispatch_count": 0,
        "reports": [{"contract_id": task_id, "success": True, "handoff_path": "artifacts/a.handoff.json"}],
        "briefs": [{"task_id": task_id, "summary": f"完成 {task_id}"}],
        "note": "简报把控通过。",
    }


def make_state(goal: str = "目标", *, mode: str = MODE_RUNNING, records=None) -> OrchestrationState:
    """一次编排的进度快照（默认带 plan 与一条 accepted 记录）。"""
    return OrchestrationState(
        goal=goal,
        plan=make_plan(),
        mode=mode,
        task_results=[make_record("a")] if records is None else records,
    )


class StateCase(unittest.TestCase):
    def setUp(self) -> None:
        SCRATCH.mkdir(parents=True, exist_ok=True)
        self.path = SCRATCH / "task_state.json"
        self.store = OrchestrationStateStore(self.path)

    def tearDown(self) -> None:
        shutil.rmtree(SCRATCH, ignore_errors=True)

    def write_raw(self, payload) -> None:
        """写**索引**文件（可以给字符串以构造坏 JSON）。"""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(payload, str):
            self.path.write_text(payload, encoding="utf-8")
        else:
            self.path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

    def write_shard_raw(self, orchestration_id: str, payload) -> None:
        """写**分片**文件（同样支持坏 JSON）。"""
        self.store.shard_dir.mkdir(parents=True, exist_ok=True)
        target = self.store.shard_path(orchestration_id)
        if isinstance(payload, str):
            target.write_text(payload, encoding="utf-8")
        else:
            target.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

    def shard_payload(self, snapshot: OrchestrationState, **overrides) -> dict:
        """分片文件的标准外壳（可覆盖 format / version / state 以构造坏数据）。"""
        payload = {
            "format": STORAGE_FORMAT,
            "version": STORAGE_VERSION,
            "state": snapshot.to_dict(),
        }
        payload.update(overrides)
        return payload


class RoundTripTests(StateCase):
    """OrchestrationState 的构造默认值与 JSON 往返。"""

    def test_defaults_and_round_trip(self):
        state = OrchestrationState(
            goal="交付示例服务",
            plan=make_plan(),
            task_results=[make_record("a")],
            warnings=["w1"],
            errors=[],
            user_message="编排完成。",
            mode="completed",
            orchestration_id="orch-20260101T000000Z-aaaa",
            created_at="2026-01-01T00:00:00+00:00",
            updated_at="2026-01-01T00:01:00+00:00",
        )

        rebuilt = OrchestrationState.from_dict(state.to_dict())

        self.assertEqual(rebuilt, state)
        # 嵌套计划被真正还原成类型化对象（否则恢复时拿不到契约）。
        self.assertIsInstance(rebuilt.plan, TaskPlan)
        self.assertEqual([c.id for c in rebuilt.plan.contracts], ["a", "b"])

    def test_missing_fields_fall_back_to_defaults(self):
        state = OrchestrationState.from_dict({"goal": "只有目标"})

        self.assertEqual(state.mode, MODE_RUNNING)
        self.assertIsNone(state.plan)
        self.assertEqual(state.task_results, [])
        self.assertEqual(state.warnings, [])
        self.assertEqual(state.orchestration_id, "")
        self.assertEqual(state.created_at, "")
        self.assertEqual(state.updated_at, "")

    def test_derived_counts(self):
        state = OrchestrationState(
            goal="g",
            plan=make_plan(),
            task_results=[make_record("a"), make_record("b", status="skipped")],
        )

        # 计划里 2 个阶段、只有 1 个被接受 → 仍可续跑。
        self.assertEqual(state.planned_count(), 2)
        self.assertEqual(state.accepted_count(), 1)

    def test_plan_payload_of_wrong_type_is_ignored(self):
        self.assertIsNone(OrchestrationState.from_dict({"goal": "g", "plan": "坏数据"}).plan)

    def test_non_dict_task_results_are_dropped(self):
        state = OrchestrationState.from_dict(
            {"goal": "g", "task_results": [make_record("a"), "坏记录", 7]}
        )

        self.assertEqual([item["task_id"] for item in state.task_results], ["a"])


class IndexEntryTests(StateCase):
    """索引条目的往返与 `resumable` 判定。"""

    def test_round_trip(self):
        entry = OrchestrationIndexEntry(
            orchestration_id="orch-1",
            goal="g",
            mode="failed",
            created_at="c",
            updated_at="u",
            planned_count=3,
            accepted_count=2,
        )

        self.assertEqual(OrchestrationIndexEntry.from_dict(entry.to_dict()), entry)

    def test_resumable_semantics(self):
        base = dict(orchestration_id="orch-1", planned_count=2, accepted_count=2)
        # 全部接受 + 终态 → 不可续跑
        self.assertFalse(OrchestrationIndexEntry(mode="completed", **base).resumable)
        # 仍有未被接受的阶段 → 可续跑
        self.assertTrue(
            OrchestrationIndexEntry(mode="failed", **{**base, "accepted_count": 1}).resumable
        )
        # running 一律可续跑（哪怕计数已齐）
        self.assertTrue(OrchestrationIndexEntry(mode=MODE_RUNNING, **base).resumable)


class SaveLoadTests(StateCase):
    """save / load / clear 的正常路径、原子性与寻址。"""

    def test_save_creates_parent_dirs_and_load_reads_back(self):
        self.assertFalse(self.path.exists())
        store = OrchestrationStateStore(SCRATCH / "nested" / "deeper" / "state.json")
        plan = make_plan()
        state = OrchestrationState(goal="目标", plan=plan, task_results=[make_record("a")])

        saved = store.save(state)
        loaded = store.load(saved.orchestration_id)

        self.assertTrue(store.exists())
        self.assertEqual(loaded.goal, "目标")
        self.assertEqual(loaded.plan, plan)  # 嵌套计划逐字段还原
        self.assertEqual(loaded.task_results, [make_record("a")])
        self.assertEqual(loaded.orchestration_id, saved.orchestration_id)
        self.assertTrue(loaded.updated_at)  # 盖过戳
        self.assertTrue(store.shard_path(saved.orchestration_id).is_file())

    def test_save_generates_id_when_missing(self):
        saved = self.store.save(OrchestrationState(goal="目标"))

        self.assertTrue(saved.orchestration_id)
        self.assertTrue(saved.orchestration_id.startswith("orch-"))
        self.assertEqual(self.store.load().orchestration_id, saved.orchestration_id)

    def test_new_orchestration_id_is_sortable_and_unique(self):
        first = new_orchestration_id()
        second = new_orchestration_id()

        self.assertNotEqual(first, second)
        # 时间戳在前：同前缀可比较（"最近一次"靠它排序）
        self.assertTrue(first.startswith("orch-"))
        self.assertEqual(len(first.split("-")), 3)

    def test_save_stamps_updated_at_without_mutating_input(self):
        state = OrchestrationState(goal="目标")

        returned = self.store.save(state)

        self.assertTrue(returned.updated_at)
        self.assertEqual(state.updated_at, "")  # frozen dataclass：入参不被改写
        self.assertEqual(self.store.load().updated_at, returned.updated_at)

    def test_created_at_is_stamped_once_and_reused(self):
        """每个安全点都会新建状态对象 —— `created_at` 必须沿用首次的值。"""
        first = self.store.save(make_state("一"))
        second = self.store.save(
            OrchestrationState(
                goal="一",  # 同一次编排的后续安全点：id 相同、created_at 留空
                plan=make_plan(),
                orchestration_id=first.orchestration_id,
                task_results=[make_record("a"), make_record("b")],
            )
        )

        self.assertEqual(second.created_at, first.created_at)
        self.assertGreaterEqual(second.updated_at, first.updated_at)
        self.assertEqual(self.store.load().created_at, first.created_at)

    def test_save_is_atomic_and_leaves_no_temp_file(self):
        first = self.store.save(make_state("一"))
        self.store.save(
            OrchestrationState(
                goal="二", plan=make_plan(), orchestration_id=first.orchestration_id
            )
        )

        leftovers = [item.name for item in SCRATCH.rglob("*.tmp")]
        self.assertEqual(leftovers, [])
        self.assertEqual(self.store.load().goal, "二")

    def test_index_carries_format_and_version_markers(self):
        self.store.save(make_state("目标"))

        payload = json.loads(self.path.read_text(encoding="utf-8"))
        self.assertEqual(payload["format"], INDEX_FORMAT)
        self.assertEqual(payload["version"], INDEX_VERSION)
        self.assertIsInstance(payload["orchestrations"], list)
        self.assertEqual(len(payload["orchestrations"]), 1)

    def test_shard_carries_format_and_version_markers(self):
        saved = self.store.save(make_state("目标"))

        payload = json.loads(
            self.store.shard_path(saved.orchestration_id).read_text(encoding="utf-8")
        )
        self.assertEqual(payload["format"], STORAGE_FORMAT)
        self.assertEqual(payload["version"], STORAGE_VERSION)
        self.assertEqual(payload["state"]["orchestration_id"], saved.orchestration_id)

    def test_clear_removes_one_orchestration_and_is_idempotent(self):
        saved = self.store.save(make_state("目标"))

        self.assertTrue(self.store.clear(saved.orchestration_id))
        self.assertFalse(self.store.shard_path(saved.orchestration_id).exists())
        self.assertEqual(self.store.load_index().entries, [])
        self.assertFalse(self.store.clear(saved.orchestration_id))
        # 索引文件本身仍在（只是没有条目）——"有没有进度"由条目决定。
        self.assertTrue(self.store.exists())

    def test_clear_requires_explicit_id(self):
        self.store.save(make_state("目标"))

        self.assertFalse(self.store.clear(""))

    def test_clear_all_removes_index_and_shards(self):
        self.store.save(make_state("一"))
        self.store.save(make_state("二"))

        self.assertEqual(self.store.clear_all(), 2)

        self.assertEqual(self.store.load_index().entries, [])
        self.assertFalse(self.path.exists())
        self.assertEqual(list(self.store.shard_dir.glob("*.json")), [])


class MultiOrchestrationTests(StateCase):
    """多编排并存：寻址、隔离、自愈、淘汰。"""

    def test_latest_and_resumable_selection(self):
        first = self.store.save(make_state("旧的可续跑"))
        second = self.store.save(
            make_state("新的已完成", mode="completed", records=[make_record("a"), make_record("b")])
        )

        self.assertEqual(self.store.latest_id(), second.orchestration_id)
        # 最近的已完成 → 可续跑的那条是更早的那个
        self.assertEqual(self.store.latest_id(resumable_only=True), first.orchestration_id)

    def test_same_task_ids_live_in_separate_shards(self):
        """两次编排可以有同名阶段：分片与索引项必须各自独立（不互相覆盖）。"""
        first = self.store.save(make_state("第一次"))
        second = self.store.save(make_state("第二次"))

        self.assertNotEqual(first.orchestration_id, second.orchestration_id)
        self.assertEqual(self.store.load(first.orchestration_id).goal, "第一次")
        self.assertEqual(self.store.load(second.orchestration_id).goal, "第二次")
        self.assertEqual(len(list(self.store.shard_dir.glob("*.json"))), 2)

    def test_unknown_id_loads_nothing(self):
        self.store.save(make_state("目标"))

        self.assertIsNone(self.store.load("orch-nope-0000"))

    def test_index_entry_dropped_when_shard_missing(self):
        saved = self.store.save(make_state("目标"))
        self.store.shard_path(saved.orchestration_id).unlink()

        result = self.store.load_index()

        self.assertEqual(result.entries, [])
        self.assertTrue(any("找不到对应的进度分片" in item for item in result.warnings))

    def test_unregistered_shard_is_adopted(self):
        """索引丢了（或被手工删掉）也要能靠分片把编排捡回来。"""
        saved = self.store.save(make_state("目标"))
        index_payload = json.loads(self.path.read_text(encoding="utf-8"))
        index_payload["orchestrations"] = []
        self.write_raw(index_payload)

        result = self.store.load_index()

        self.assertEqual([e.orchestration_id for e in result.entries], [saved.orchestration_id])
        self.assertEqual(result.entries[0].goal, "目标")
        self.assertTrue(any("没有登记编排" in item for item in result.warnings))

    def test_corrupt_index_still_recovers_shards(self):
        saved = self.store.save(make_state("目标"))
        self.write_raw("{ 这不是 JSON")

        result = self.store.load_index()

        self.assertEqual([e.orchestration_id for e in result.entries], [saved.orchestration_id])
        self.assertTrue(any("索引不可读" in item for item in result.warnings))

    def test_unreadable_shard_is_reported_and_skipped(self):
        self.write_shard_raw("orch-bad-0001", "{ 坏 JSON")

        result = self.store.load_index()

        self.assertEqual(result.entries, [])
        self.assertTrue(any("不可读" in item for item in result.warnings))

    def test_prune_removes_oldest_beyond_cap(self):
        ids = [self.store.save(make_state(f"第 {index} 次")).orchestration_id for index in range(4)]

        removed = self.store.prune(2)

        self.assertEqual(sorted(removed), sorted(ids[:2]))
        self.assertEqual(
            [entry.orchestration_id for entry in self.store.load_index().entries],
            list(reversed(ids[2:])),
        )
        self.assertEqual(len(list(self.store.shard_dir.glob("*.json"))), 2)

    def test_prune_protects_running_orchestration(self):
        """被保护的（正在跑的）编排不被淘汰 —— 上限因此是**软**上限。"""
        ids = [self.store.save(make_state(f"第 {index} 次")).orchestration_id for index in range(3)]
        oldest = self.store.load_index().entries[-1].orchestration_id
        self.assertEqual(oldest, ids[0])

        removed = self.store.prune(1, protect=[ids[0]])

        # 上限 1：只按位置保留最新的那条；最旧的那条本该被淘汰，但它被保护 → 留下。
        self.assertEqual(removed, [ids[1]])
        remaining = sorted(entry.orchestration_id for entry in self.store.load_index().entries)
        self.assertEqual(remaining, sorted([ids[0], ids[2]]))
        self.assertTrue(self.store.shard_path(ids[0]).is_file())

    def test_prune_zero_means_unlimited(self):
        self.store.save(make_state("一"))
        self.store.save(make_state("二"))

        self.assertEqual(self.store.prune(0), [])
        self.assertEqual(len(self.store.load_index().entries), 2)


class LoadRejectionTests(StateCase):
    """索引与分片的"当没有进度"路径：任何不可信内容都不能被当成可续跑的进度。"""

    def test_missing_files(self):
        self.assertIsNone(self.store.load())
        self.assertEqual(self.store.load_index().entries, [])
        self.assertEqual(self.store.latest_id(), "")

    def test_legacy_single_slot_file_is_ignored(self):
        """旧版单槽文件（format=state）落在索引路径上 → 当没有索引用，绝不误读。"""
        self.write_raw({"format": STORAGE_FORMAT, "version": STORAGE_VERSION, "state": {"goal": "g"}})

        result = self.store.load_index()

        self.assertEqual(result.entries, [])
        self.assertTrue(any("格式不符" in item for item in result.warnings))

    def test_unknown_index_version(self):
        self.write_raw({"format": INDEX_FORMAT, "version": INDEX_VERSION + 99, "orchestrations": []})

        result = self.store.load_index()

        self.assertEqual(result.entries, [])
        self.assertTrue(any("版本不符" in item for item in result.warnings))

    def test_wrong_orchestrations_section(self):
        self.write_raw({"format": INDEX_FORMAT, "version": INDEX_VERSION, "orchestrations": "nope"})

        self.assertEqual(self.store.load_index().entries, [])

    def test_bad_entries_are_skipped_with_warning(self):
        self.write_raw(
            {
                "format": INDEX_FORMAT,
                "version": INDEX_VERSION,
                "orchestrations": ["坏条目", {"goal": "没有 id"}, {"orchestration_id": "orch-1"}],
            }
        )
        self.write_shard_raw("orch-1", self.shard_payload(make_state("目标")))

        result = self.store.load_index()

        self.assertEqual([entry.orchestration_id for entry in result.entries], ["orch-1"])
        self.assertTrue(any("结构不合法" in item for item in result.warnings))

    def test_shard_rejections(self):
        cases = {
            "坏 JSON": "{ nope",
            "顶层不是对象": [1, 2, 3],
            "format 不符": self.shard_payload(make_state("g"), format="something_else"),
            "version 不符": self.shard_payload(make_state("g"), version=STORAGE_VERSION + 99),
            "state 段缺失": {"format": STORAGE_FORMAT, "version": STORAGE_VERSION},
            "state 段类型不对": self.shard_payload(make_state("g"), state=[]),
        }
        for label, payload in cases.items():
            with self.subTest(case=label):
                orchestration_id = "orch-bad-0001"
                self.write_shard_raw(orchestration_id, payload)
                self.assertIsNone(self.store.load(orchestration_id))
                self.store.shard_path(orchestration_id).unlink()


class ProcessFileLockTests(unittest.TestCase):
    """跨进程互斥原语（编排槽位"进程外"那一层的机制）。

    这里测的是**原语**；服务层把"-同一时刻只允许一次编排"接到它上面的用例在
    `tests/test_task_tools.py::OrchestrationSlotLockTest`。
    """

    def setUp(self) -> None:
        shutil.rmtree(SCRATCH, ignore_errors=True)
        SCRATCH.mkdir(parents=True, exist_ok=True)
        self.path = SCRATCH / "task_state.json.lock"

    def tearDown(self) -> None:
        shutil.rmtree(SCRATCH, ignore_errors=True)

    def test_second_instance_is_refused_then_usable_after_release(self):
        """同进程的**另一个实例**也必须互斥——`/task` 入口与 `task` 工具各 new 一个服务。"""
        first, second = ProcessFileLock(self.path), ProcessFileLock(self.path)
        first.acquire()
        try:
            with self.assertRaises(LockBusyError):
                second.acquire()
        finally:
            first.release()
        second.acquire()
        second.release()

    def test_reentrant_for_same_instance(self):
        """同一实例重复 acquire 是重入（计数），不是冲突；别的实例仍被挡住。"""
        lock = ProcessFileLock(self.path)
        lock.acquire()
        lock.acquire()
        lock.release()
        other = ProcessFileLock(self.path)
        with self.assertRaises(LockBusyError):
            other.acquire()
        lock.release()
        other.acquire()
        other.release()

    def test_owner_description_is_readable_while_held(self):
        """锁文件里记着持有者——"已有编排正在运行"的文案要能说清是谁占着。"""
        lock = ProcessFileLock(self.path)
        lock.acquire()
        try:
            owner = lock.owner_description()
            self.assertIn(str(os.getpid()), owner)
        finally:
            lock.release()

    def test_owner_note_is_visible_to_the_blocked_side(self):
        """`acquire(note=…)` 留下的说明要能被**被挡住的那一方**读到。

        用途：工作区租约的占用者可能属于另一个会话 / 另一份 `state_path`，那边的进度被挡的
        一方根本查不到，只能靠锁文件里这句说明，否则它只知道"有人在跑"。
        """
        holder = ProcessFileLock(self.path)
        holder.acquire(note="编排 orch-held-0001 目标：交付示例服务")
        try:
            self.assertIn(
                "orch-held-0001", ProcessFileLock(self.path).owner_description()
            )
        finally:
            holder.release()

    def test_context_manager_releases_on_exception(self):
        with self.assertRaises(RuntimeError):
            with ProcessFileLock(self.path):
                raise RuntimeError("编排炸了")
        check = ProcessFileLock(self.path)
        check.acquire()  # 未释放的话这里会抛 LockBusyError
        check.release()

    def test_unwritable_lock_path_degrades_instead_of_failing(self):
        """锁文件建不出来（这里用"父路径是个文件"制造）→ 降级为不加锁，不阻断编排。"""
        blocker = SCRATCH / "not_a_dir"
        blocker.write_text("x", encoding="utf-8")
        lock = ProcessFileLock(blocker / "task_state.json.lock")
        lock.acquire()
        try:
            self.assertTrue(lock.degraded)
        finally:
            lock.release()

    def test_unreadable_owner_info_is_not_fatal(self):
        """信息区是垃圾（或锁文件还不存在）时返回空串而不是抛异常。"""
        self.assertEqual(ProcessFileLock(self.path).owner_description(), "")
        self.path.write_text(" " * 8 + "{ 不是 JSON", encoding="utf-8")
        self.assertEqual(ProcessFileLock(self.path).owner_description(), "")

    @unittest.skipUnless(LOCK_PRIMITIVE_AVAILABLE, "本平台没有可用的文件锁原语")
    def test_lock_is_released_when_holder_process_dies(self):
        """**跨进程**互斥 + 持有者被强杀后由内核释放（不需要 pid 探测或陈旧阈值）。

        真起一个子进程抢锁并写 ready 文件：父进程必须被拒；`kill()` 之后必须能拿到锁。
        这条正是"用文件锁而不是锁文件 + 时间戳"的理由所在。
        """
        ready = SCRATCH / "ready"
        script = (
            "import sys, time\n"
            "from pathlib import Path\n"
            "from agent.task_state import ProcessFileLock\n"
            f"lock = ProcessFileLock(r'{self.path}')\n"
            "lock.acquire()\n"
            f"Path(r'{ready}').write_text('1', encoding='utf-8')\n"
            "time.sleep(60)\n"
        )
        child = subprocess.Popen(
            [sys.executable, "-c", script],
            cwd=str(pathlib.Path.cwd()),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        try:
            self.assertTrue(wait_until(ready.is_file), "子进程未在 5 秒内拿到锁")
            with self.assertRaises(LockBusyError):
                ProcessFileLock(self.path).acquire()
        finally:
            child.kill()
            child.wait(timeout=30)

        def acquirable() -> bool:
            lock = ProcessFileLock(self.path)
            try:
                lock.acquire()
            except LockBusyError:
                return False
            lock.release()
            return True

        self.assertTrue(wait_until(acquirable), "持有者进程已死，锁却仍被占着")


class ModuleBoundaryTests(unittest.TestCase):
    """数据层边界：只依赖 task_plan，不依赖编排层（否则会是循环 import）。"""

    def test_imports_do_not_include_orchestrator(self):
        import ast

        import agent.task_state as module

        tree = ast.parse(pathlib.Path(module.__file__).read_text(encoding="utf-8"))
        imported: list[str] = []
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                imported.append(node.module or "")
            elif isinstance(node, ast.Import):
                imported.extend(alias.name for alias in node.names)

        self.assertEqual([name for name in imported if "orchestrator" in name], [])


if __name__ == "__main__":
    unittest.main()
