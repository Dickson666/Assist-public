"""T6：`/task`、`/run-file` 命令入口与 `task` 配置段解析的定向测试。

约定（本仓库 T6 任务纪律）：临时文件一律放 `data/_t6_scratch/`（按仓库根定位，
不用系统 tempfile），tearDown 只清理自己创建的文件。
"""

import io
import json
import os
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from agent.task_orchestrator import OrchestrationResult
from agent.task_service import TaskServiceError
from chat import (
    TASK_GOAL_MAX_CHARS,
    CliRuntime,
    _CliModeContext,
    handle_message,
    handle_run_file_command,
    handle_task_command,
)
from agent_modes import ModeDefinition, ModeRuntime
from config import RetryConfig, TaskConfig, load_config

SCRATCH_DIR = Path(__file__).resolve().parent.parent / "data" / "_t6_scratch"


def make_result(**overrides) -> OrchestrationResult:
    """构造 canned OrchestrationResult（plan=None，字段按需覆盖）。"""
    payload = {
        "mode": "completed",
        "goal": "goal",
        "plan": None,
        "rejection_reason": "",
        "errors": [],
        "warnings": [],
        "user_message": "",
    }
    payload.update(overrides)
    return OrchestrationResult(**payload)


class FakeOrchestrator:
    """最小假编排器：记录收到的 goal / resume 开关，返回 canned 结果。"""

    def __init__(self, result: OrchestrationResult):
        self.result = result
        self.goals: list[str] = []
        self.resume_flags: list[bool] = []

    def run(self, goal: str, *, resume: bool = False) -> OrchestrationResult:
        self.goals.append(goal)
        self.resume_flags.append(resume)
        return self.result


class ScratchFileTest(unittest.TestCase):
    """共用脚手架：data/_t6_scratch 下的临时文件（只清理自己创建的）。"""

    def setUp(self):
        SCRATCH_DIR.mkdir(parents=True, exist_ok=True)
        self._scratch_files: list[Path] = []

    def tearDown(self):
        for path in self._scratch_files:
            path.unlink(missing_ok=True)

    def scratch_file(self, name: str, content: str = "") -> Path:
        path = SCRATCH_DIR / name
        path.write_text(content, encoding="utf-8")
        self._scratch_files.append(path)
        return path

    def capture(self, fn, *args, **kwargs) -> str:
        buffer = io.StringIO()
        with redirect_stdout(buffer):
            fn(*args, **kwargs)
        return buffer.getvalue()


class TaskCommandTest(ScratchFileTest):
    """handle_task_command / handle_run_file_command：注入假编排器测呈现与分发。"""

    def test_bare_task_and_blank_goal_print_usage(self):
        bare = self.capture(handle_task_command, "/task")
        blank = self.capture(handle_task_command, "/task    ")
        self.assertIn("用法：/task <目标>", bare)
        self.assertIn("用法：/task <目标>", blank)
        self.assertIn("/task --resume", bare)  # 恢复入口必须在用法里可见

    def test_resume_flag_runs_orchestrator_in_resume_mode(self):
        """`/task --resume`：目标为空串（目标取落盘进度里的原文）+ resume=True。"""
        fake = FakeOrchestrator(make_result(mode="completed", user_message="编排完成。"))

        output = self.capture(
            handle_task_command,
            "/task --resume",
            llm_client=None,
            tool_registry=None,
            task_config=TaskConfig(state_path="data/_t6_scratch/state.json"),
            orchestrator_factory=lambda: fake,
        )

        self.assertEqual(fake.goals, [""])
        self.assertEqual(fake.resume_flags, [True])
        self.assertIn("恢复", output)

    def test_resume_flag_with_goal_is_rejected_without_running(self):
        """`/task --resume <目标>` 是误用：恢复不接受新目标，直接给用法提示。"""
        fake = FakeOrchestrator(make_result(user_message="不应执行"))

        output = self.capture(
            handle_task_command,
            "/task --resume 另一个目标",
            llm_client=None,
            tool_registry=None,
            task_config=TaskConfig(state_path="data/_t6_scratch/state.json"),
            orchestrator_factory=lambda: fake,
        )

        self.assertIn("恢复不接受新目标", output)
        self.assertEqual(fake.goals, [])

    def test_normal_goal_runs_without_resume(self):
        """普通目标必须 resume=False（否则会去读别人的落盘进度）。"""
        fake = FakeOrchestrator(make_result(mode="completed", user_message="编排完成。"))

        self.capture(
            handle_task_command,
            "/task 整理 docs",
            llm_client=None,
            tool_registry=None,
            task_config=TaskConfig(state_path="data/_t6_scratch/state.json"),
            orchestrator_factory=lambda: fake,
        )

        self.assertEqual(fake.goals, ["整理 docs"])
        self.assertEqual(fake.resume_flags, [False])

    def test_completed_result_prints_user_message_and_goal(self):
        fake = FakeOrchestrator(
            make_result(
                mode="completed",
                goal="整理 docs 并跑测试",
                user_message="编排完成：2 个任务全部通过计划层把控。",
            )
        )

        output = self.capture(
            handle_task_command,
            "/task 整理 docs 并跑测试",
            llm_client=None,
            tool_registry=None,
            task_config=TaskConfig(state_path="data/_t6_scratch/state.json"),
            orchestrator_factory=lambda: fake,
        )

        self.assertIn("编排完成：2 个任务全部通过计划层把控。", output)
        self.assertEqual(fake.goals, ["整理 docs 并跑测试"])

    def test_rejected_result_prints_reason_and_fallback_hint(self):
        fake = FakeOrchestrator(
            make_result(
                mode="rejected",
                rejection_reason="目标偏探索型，前置确定性不足",
            )
        )

        output = self.capture(
            handle_task_command,
            "/task 帮我探索一下这个仓库",
            llm_client=None,
            tool_registry=None,
            task_config=TaskConfig(state_path="data/_t6_scratch/state.json"),
            orchestrator_factory=lambda: fake,
        )

        self.assertIn(
            "该目标不适合任务编排（前置确定性不足）：目标偏探索型，前置确定性不足",
            output,
        )
        self.assertIn("可直接以普通模式输入该目标执行", output)

    def test_failed_result_prints_user_message_and_warnings(self):
        fake = FakeOrchestrator(
            make_result(
                mode="failed",
                errors=["规划失败：模型输出不是合法 JSON"],
                user_message="规划失败：模型输出不是合法 JSON",
                warnings=["完成简报不可读，把控默认接受（见 warnings）。"],
            )
        )

        output = self.capture(
            handle_task_command,
            "/task 会失败的目标",
            llm_client=None,
            tool_registry=None,
            task_config=TaskConfig(state_path="data/_t6_scratch/state.json"),
            orchestrator_factory=lambda: fake,
        )

        self.assertIn("规划失败：模型输出不是合法 JSON", output)
        self.assertIn("警告：完成简报不可读，把控默认接受（见 warnings）。", output)

    def test_failed_result_without_user_message_falls_back_to_errors(self):
        fake = FakeOrchestrator(
            make_result(mode="failed", errors=["错误一", "错误二"], user_message="")
        )

        output = self.capture(
            handle_task_command,
            "/task 会失败的目标",
            llm_client=None,
            tool_registry=None,
            task_config=TaskConfig(state_path="data/_t6_scratch/state.json"),
            orchestrator_factory=lambda: fake,
        )

        self.assertIn("错误一", output)
        self.assertIn("错误二", output)

    def test_overlong_goal_is_rejected_without_running(self):
        fake = FakeOrchestrator(make_result())
        goal = "x" * (TASK_GOAL_MAX_CHARS + 1)

        output = self.capture(
            handle_task_command,
            f"/task {goal}",
            llm_client=None,
            tool_registry=None,
            task_config=TaskConfig(state_path="data/_t6_scratch/state.json"),
            orchestrator_factory=lambda: fake,
        )

        self.assertIn("目标过长", output)
        self.assertEqual(fake.goals, [])

    def test_missing_injection_reports_unavailable(self):
        """历史调用方未注入 llm_client / task_config：给提示而不是崩溃。"""
        output = self.capture(handle_task_command, "/task 试试")

        self.assertIn("任务编排不可用", output)


class RunFileCommandTest(ScratchFileTest):
    """/run-file：读文件内容作为目标走同一编排路径。"""

    def _task_kwargs(self):
        return {
            "llm_client": None,
            "tool_registry": None,
            "task_config": TaskConfig(state_path="data/_t6_scratch/state.json"),
        }

    def test_run_file_passes_file_content_as_goal(self):
        fake = FakeOrchestrator(
            make_result(mode="completed", user_message="编排完成：1 个任务通过。")
        )
        path = self.scratch_file("run_file_goal.txt", "整理 docs 目录索引\n")

        output = self.capture(
            handle_run_file_command,
            f"/run-file {path}",
            orchestrator_factory=lambda: fake,
            **self._task_kwargs(),
        )

        self.assertIn("编排完成：1 个任务通过。", output)
        self.assertEqual(fake.goals, ["整理 docs 目录索引"])

    def test_run_file_missing_file_reports_friendly_error(self):
        fake = FakeOrchestrator(make_result())
        missing = SCRATCH_DIR / "no_such_goal.txt"

        output = self.capture(
            handle_run_file_command,
            f"/run-file {missing}",
            orchestrator_factory=lambda: fake,
            **self._task_kwargs(),
        )

        self.assertIn("无法读取文件", output)
        self.assertIn("no_such_goal.txt", output)
        self.assertEqual(fake.goals, [])

    def test_run_file_empty_file_prints_hint(self):
        fake = FakeOrchestrator(make_result())
        path = self.scratch_file("empty_goal.txt", "   \n")

        output = self.capture(
            handle_run_file_command,
            f"/run-file {path}",
            orchestrator_factory=lambda: fake,
            **self._task_kwargs(),
        )

        self.assertIn("为空", output)
        self.assertEqual(fake.goals, [])

    def test_run_file_bare_command_prints_usage(self):
        output = self.capture(handle_run_file_command, "/run-file")
        self.assertIn("用法：/run-file <路径>", output)


class HandleMessageTaskRouteTest(ScratchFileTest):
    """handle_message 的 /task 分发接线：依赖透传给命令函数。"""

    def _message(self, text, *, progress_sink=None, **kwargs):
        # /task 分支在触碰 session 等对象前就返回，占位 None 足够；两个入参对象
        # 只需带上 /task 分支真正读的那几个字段。
        return self.capture(
            handle_message,
            text,
            _CliModeContext(
                runtime=ModeRuntime(
                    name="default",
                    definition=ModeDefinition(
                        name="default",
                        system_prompt="system",
                        tool_use_prompt="tool prompt",
                    ),
                    prefix_profile=None,
                    persona=None,
                    tool_count=0,
                    permission_policy=None,
                    agent_run_config=None,
                    max_prompt_characters=None,
                ),
                memory=None,
                conversation_log=None,
                session=None,
            ),
            CliRuntime(
                cost_tracker=None,
                trace_logger=None,
                important_memory_store=None,
                loop_state_store=None,
                tool_registry=None,
                # /task 分支要把它透传给编排器
                progress_sink=progress_sink,
                skill_provider=None,
                retry_config=RetryConfig(max_json_repair_retries=1),
                **kwargs,
            ),
        )

    def test_handle_message_routes_task_to_orchestrator(self):
        """handle_message 的 /task 分支把 message 与运行依赖透传给命令函数。

        handle_message 不持有编排器工厂（那是命令函数的测试注入口），这里用
        stub 捕获调用参数验证接线；执行路径已由 TaskCommandTest 覆盖。
        """
        with patch("chat.handle_task_command") as stub:
            self._message(
                "/task 冒烟目标",
                llm_client=None,
                task_config=TaskConfig(state_path="data/_t6_scratch/state.json"),
            )

        stub.assert_called_once()
        self.assertEqual(stub.call_args.args, ("/task 冒烟目标",))
        kwargs = stub.call_args.kwargs
        self.assertEqual(
            kwargs["task_config"].state_path, "data/_t6_scratch/state.json"
        )
        # 依赖集合齐备：/task 分支必须透传这七项（后三项是新增接线——权限策略与
        # 解释器命令 P0/P1，进度出口是进度观测；漏传会让 /task 静默残废或全程无进度）。
        # 注：handle_message 侧的形参名是 tool_permission_policy，转发给命令函数
        # 时叫 permission_policy（命令函数只看后者）。
        self.assertIn("llm_client", kwargs)
        self.assertIn("tool_registry", kwargs)
        self.assertIn("workspace_root", kwargs)
        self.assertIn("permission_policy", kwargs)
        self.assertIn("python_command", kwargs)
        self.assertIn("progress_sink", kwargs)

    def test_handle_message_forwards_progress_sink_to_task_command(self):
        """进度出口透传（进度观测接线）：/task 分支把 progress_sink 交给命令函数。"""
        sink = object()
        with patch("chat.handle_task_command") as stub:
            self._message(
                "/task 冒烟目标",
                progress_sink=sink,
                llm_client=None,
                task_config=TaskConfig(state_path="data/_t6_scratch/state.json"),
            )

        self.assertIs(stub.call_args.kwargs["progress_sink"], sink)

    def test_handle_message_forwards_progress_sink_to_run_file_command(self):
        """/run-file 分支同样透传（两条命令共用一个编排执行路径）。"""
        sink = object()
        with patch("chat.handle_run_file_command") as stub:
            self._message(
                "/run-file prompt.md",
                progress_sink=sink,
                llm_client=None,
                task_config=TaskConfig(state_path="data/_t6_scratch/state.json"),
            )

        self.assertIs(stub.call_args.kwargs["progress_sink"], sink)

    def test_handle_message_routes_permission_policy_and_python_command(self):
        """handle_message 把权限策略与解释器命令透传到命令函数（P0/P1 接线）。"""
        policy = object()
        with patch("chat.handle_task_command") as stub:
            self._message(
                "/task 冒烟目标",
                llm_client=None,
                task_config=TaskConfig(state_path="data/_t6_scratch/state.json"),
                tool_permission_policy=policy,
                python_command=r"C:\Py312\python.exe",
            )

        kwargs = stub.call_args.kwargs
        self.assertIs(kwargs["permission_policy"], policy)
        self.assertEqual(kwargs["python_command"], r"C:\Py312\python.exe")

    def test_handle_message_without_task_injection_reports_unavailable(self):
        output = self._message("/task 冒烟目标")
        self.assertIn("任务编排不可用", output)


class RecordingOrchestrator:
    """假编排器：记录构造 kwargs 与 run 目标 / resume 开关。

    2026-10 起 CLI **不再**直接构造编排器（改经 `TaskOrchestrationService`），
    本类仅由 `orchestrator_factory` 测试旁路使用（那条路径不经服务层）。
    """

    def __init__(self, **kwargs) -> None:
        self.kwargs = kwargs
        self.goals: list[str] = []
        self.resume_flags: list[bool] = []

    def run(self, goal: str, *, resume: bool = False) -> OrchestrationResult:
        self.goals.append(goal)
        self.resume_flags.append(resume)
        return make_result(mode="completed", goal=goal, user_message="编排完成。")


class RecordingService:
    """假编排服务：记录构造 kwargs 与 run 目标 / resume 开关（验证入口接线的第一跳）。

    形状与 `agent/task_service.py::TaskOrchestrationService` 的公开面一致：`run` /
    `resolve`（入口在 resume 时会先 `resolve(resumable_only=True)`）。
    """

    def __init__(self, **kwargs) -> None:
        self.kwargs = kwargs
        self.goals: list[str] = []
        self.resume_flags: list[bool] = []

    def run(
        self, goal: str, *, resume: bool = False, orchestration_id: str = ""
    ) -> OrchestrationResult:
        self.goals.append(goal)
        self.resume_flags.append(resume)
        return make_result(mode="completed", goal=goal, user_message="编排完成。")

    def resolve(self, orchestration_id: str = "", *, resumable_only: bool = False) -> str:
        """默认"没有可续跑的编排"（空串）——测试关心的是接线，不是寻址结果。"""
        return orchestration_id


class _BusyService(RecordingService):
    """已有编排在跑的服务：run 抛 `TaskServiceError`，验证入口的呈现而非崩栈。"""

    def run(
        self, goal: str, *, resume: bool = False, orchestration_id: str = ""
    ) -> OrchestrationResult:
        raise TaskServiceError("已有编排正在运行（后台编排 #1）：请先等它结束。")


class TaskGoalWiringTest(ScratchFileTest):
    """`_run_task_goal` 真实构造路径的接线：权限策略（P0）、环境事实（P1）、超时、寻址。

    用 patch 替换 `chat.TaskOrchestrationService` 捕获构造 kwargs：注入的
    `orchestrator_factory` 是测试专用旁路，**走不到这条生产构造路径**，因此必须单独
    验证，否则"/task 执行 agent 写不了文件"这类接线缺口不会红。

    2026-10 起 CLI 不再自己拼 `TaskOrchestrator`，而是与 `task` 工具共用
    `TaskOrchestrationService`（顺带让"同一时刻只允许一次编排"覆盖 CLI 路径）。因此本
    类验的是 **入口 → 服务层** 这一跳；**服务层 → 编排器** 那一跳由
    `tests/test_task_tools.py::TaskOrchestrationServiceTest` 断言（两跳各测一次，
    中间任何一跳丢参数都会红）。
    """

    def _run(self, task_config: TaskConfig | None = None, **kwargs):
        """跑一次 /task 真实构造路径，返回（假服务实例, stdout 文本）。

        `llm_client` / `tool_registry` / `task_config` 给默认值但可被 kwargs 覆盖。
        """
        created: list[RecordingService] = []

        def factory(**service_kwargs):
            instance = RecordingService(**service_kwargs)
            created.append(instance)
            return instance

        kwargs.setdefault("llm_client", object())
        kwargs.setdefault("tool_registry", object())
        kwargs.setdefault(
            "task_config",
            task_config or TaskConfig(state_path="data/_t6_scratch/state.json"),
        )
        with patch("chat.TaskOrchestrationService", factory):
            output = self.capture(
                handle_task_command, "/task 冒烟目标", **kwargs
            )
        self.assertEqual(len(created), 1)
        instance = created[0]
        self.assertEqual(instance.goals, ["冒烟目标"])
        self.assertEqual(instance.resume_flags, [False])
        return instance, output

    def test_permission_policy_and_env_facts_reach_service(self):
        """注入的策略与解释器命令进入服务层；有策略时不打警告。"""
        policy = object()

        instance, output = self._run(
            permission_policy=policy, python_command=r"C:\Py312\python.exe"
        )

        self.assertIs(instance.kwargs["permission_policy"], policy)
        self.assertEqual(instance.kwargs["python_command"], r"C:\Py312\python.exe")
        self.assertNotIn("警告", output)

    def test_missing_policy_warns_and_omits_env_facts(self):
        """未注入策略 → 显式警告（把"静默残废"变成可见问题）+ 空解释器命令。"""
        instance, output = self._run()

        self.assertIn("警告", output)
        self.assertIn("权限策略", output)
        self.assertIsNone(instance.kwargs["permission_policy"])
        # python_command 为空 → 服务层不注入环境事实（system 与提示词文件字节一致）。
        self.assertEqual(instance.kwargs["python_command"], "")

    def test_task_config_reaches_service(self):
        """task 配置段原样进服务层（超时 / state_path / 保留上限都从这里取）。"""
        task_config = TaskConfig(
            state_path="data/_t6_scratch/custom_state.json",
            command_timeout_seconds=45.5,
            max_orchestrations=7,
        )

        instance, _ = self._run(task_config=task_config, permission_policy=object())

        self.assertIs(instance.kwargs["task_config"], task_config)
        self.assertEqual(instance.kwargs["task_config"].state_path, "data/_t6_scratch/custom_state.json")
        self.assertEqual(instance.kwargs["task_config"].command_timeout_seconds, 45.5)
        self.assertEqual(instance.kwargs["task_config"].max_orchestrations, 7)

    def test_workspace_and_registry_reach_service(self):
        """工作区与工具注册表进服务层（产物路径与任务会话都依赖它们）。"""
        registry = object()

        instance, _ = self._run(
            permission_policy=object(), tool_registry=registry, workspace_root="tmp/ws"
        )

        self.assertIs(instance.kwargs["tool_registry"], registry)
        self.assertEqual(instance.kwargs["workspace_root"], "tmp/ws")

    def test_progress_sink_reaches_service(self):
        """注入的 progress_sink 进服务层（此前 /task 完全没接进度出口）。"""
        sink = object()

        instance, _ = self._run(permission_policy=object(), progress_sink=sink)

        self.assertIs(instance.kwargs["progress_sink"], sink)

    def test_missing_progress_sink_is_none(self):
        """不注入进度出口 → 传 None（编排侧整体空转，不改变行为）。"""
        instance, _ = self._run(permission_policy=object())

        self.assertIsNone(instance.kwargs["progress_sink"])

    def test_resume_flag_reaches_service_without_goal(self):
        """`/task --resume`：goal 为空、resume=True（服务层据此取最近一次可续跑）。"""
        task_config = TaskConfig(state_path="data/_t6_scratch/state.json")
        created: list[RecordingService] = []

        def factory(**service_kwargs):
            instance = RecordingService(**service_kwargs)
            created.append(instance)
            return instance

        with patch("chat.TaskOrchestrationService", factory):
            output = self.capture(
                handle_task_command,
                "/task --resume",
                llm_client=object(),
                tool_registry=object(),
                task_config=task_config,
                permission_policy=object(),
            )

        self.assertEqual(len(created), 1)
        self.assertEqual(created[0].kwargs["task_config"].state_path, "data/_t6_scratch/state.json")
        self.assertEqual(created[0].goals, [""])
        self.assertEqual(created[0].resume_flags, [True])
        self.assertIn("恢复", output)

    def test_busy_service_failure_is_reported_not_raised(self):
        """服务层报"已有编排在跑" → 入口打印原因而不是崩栈。"""
        with patch("chat.TaskOrchestrationService", _BusyService):
            output = self.capture(
                handle_task_command,
                "/task 冒烟目标",
                llm_client=object(),
                tool_registry=object(),
                task_config=TaskConfig(state_path="data/_t6_scratch/state.json"),
                permission_policy=object(),
            )

        self.assertIn("任务编排未启动", output)
        self.assertIn("已有编排正在运行", output)


class TaskConfigParsingTest(ScratchFileTest):
    """task 段新键解析：缺键取默认、坏值回落默认、路径展开。"""

    def _load(self, task_section) -> TaskConfig:
        config_path = SCRATCH_DIR / "config_task.json"
        payload = {"llm_provider": "deepseek", "llm_model": "m"}
        if task_section is not None:
            payload["task"] = task_section
        config_path.write_text(json.dumps(payload), encoding="utf-8")
        self._scratch_files.append(config_path)
        return load_config(str(config_path)).task

    def test_missing_task_section_uses_defaults(self):
        task = self._load(None)

        self.assertEqual(task.state_path, "data/task_state.json")
        self.assertEqual(task.artifacts_dir, "artifacts")
        self.assertEqual(task.planner_max_repair_rounds, 1)
        self.assertEqual(task.max_repair_rounds, 2)
        self.assertEqual(task.resume_max_context_chars, 30000)
        self.assertEqual(task.command_timeout_seconds, 120.0)
        self.assertEqual(task.max_depth, 1)
        self.assertEqual(task.max_orchestrations, 20)

    def test_task_section_reads_and_coerces_values(self):
        task = self._load(
            {
                "state_path": "tmp/state.json",
                "artifacts_dir": "tmp/artifacts",
                "planner_max_repair_rounds": 3,
                "max_repair_rounds": "2",
                "resume_max_context_chars": 12345,
                "command_timeout_seconds": 30,
                "max_depth": 2,
                "max_orchestrations": 5,
            }
        )

        self.assertEqual(task.state_path, "tmp/state.json")
        self.assertEqual(task.artifacts_dir, "tmp/artifacts")
        self.assertEqual(task.planner_max_repair_rounds, 3)
        self.assertEqual(task.max_repair_rounds, 2)
        self.assertEqual(task.resume_max_context_chars, 12345)
        self.assertEqual(task.command_timeout_seconds, 30.0)
        self.assertEqual(task.max_depth, 2)
        self.assertEqual(task.max_orchestrations, 5)

    def test_task_section_invalid_values_fall_back_to_defaults(self):
        task = self._load(
            {
                "state_path": "tmp/state.json",
                "planner_max_repair_rounds": "abc",
                "max_repair_rounds": None,
                "resume_max_context_chars": [1],
                "command_timeout_seconds": "fast",
            }
        )

        self.assertEqual(task.state_path, "tmp/state.json")
        self.assertEqual(task.planner_max_repair_rounds, 1)
        self.assertEqual(task.max_repair_rounds, 2)
        self.assertEqual(task.resume_max_context_chars, 30000)
        self.assertEqual(task.command_timeout_seconds, 120.0)
        self.assertEqual(task.max_depth, 1)
        self.assertEqual(task.max_orchestrations, 20)

    def test_task_section_artifacts_dir_expands_env_var(self):
        os.environ["T6_TASK_ARTIFACTS_DIR"] = str(SCRATCH_DIR / "arti")
        try:
            task = self._load({"artifacts_dir": "${T6_TASK_ARTIFACTS_DIR}"})
            self.assertEqual(task.artifacts_dir, str(SCRATCH_DIR / "arti"))
        finally:
            os.environ.pop("T6_TASK_ARTIFACTS_DIR", None)


if __name__ == "__main__":
    unittest.main()
