"""TaskSession 定向测试（M3 T3 + T3b，AGENTS.md §6 / §7 / §8）。

覆盖：
1. 快乐路径：工具调用一次 → 自然 final → 验收通过 → 交接物 / 简报落盘；
2. 验收失败一次 → 任务内修复轮（第二轮输入 tail 含第一轮失败文案与观测）
   → 二轮通过；
3. 验收连续失败耗尽修复轮 → failed、无交接落盘；
4. Loop 步数耗尽（非自然 final）→ 直接 failed、不跑验收（verify_reports 为空）；
5. HandoffGenerationError → verified=True 但 success=False、handoff_error 非空；
6. TaskRunReport JSON 往返（嵌套 VerifyReport 自动还原）；
7.（T3b）resume 返工续跑：run 失败 → resume(correction) → 通过落盘，
   repair_rounds_used 实例生命周期累计；
8.（T3b）resume 后 context_chars 增长，且 to_dict/from_dict 往返含新字段；
9.（2026-10）收尾协议遗忘宽容（lenient_final）：裸 Markdown final 在修复
   重试耗尽后按 final 收尾进入验收，不再判 invalid 终局；（同月补）解析层
   对无协议标记 JSON / 损坏终答信封直接降级为 final_response，"typeless
   JSON 收尾"不再消耗修复重试。

约定：临时文件只写 data/_t3_scratch/，teardown 用
shutil.rmtree(..., ignore_errors=True) 清理；不跑全量套件（沙箱 tempfile
PermissionError 环境限制，与代码无关）。
"""

import json
import pathlib
import shutil
import sys
import unittest
from types import SimpleNamespace

from agent.task_plan import HandoffSpec, TaskBudget, TaskContract, VerifySpec
from agent.task_session import TaskRunReport, TaskSession, _context_chars
from agent.task_verify import CommandResult, VerifyReport
from harness.context import HarnessContext
from harness.protocol import EVENT_TOOL_START, STOP_FINAL_RESPONSE, STOP_LOOP_EXHAUSTED
from llm import BaseLLM, LLMResponse

SCRATCH = pathlib.Path("data") / "_t3_scratch"

# 验收命令统一用真实解释器拼（与 tests/test_task_verify.py 同一引用模式）。
OK_COMMAND = f'"{sys.executable}" -c "print(\'ok\')"'
FAIL_COMMAND = f'"{sys.executable}" -c "import sys; sys.exit(1)"'
# 自翻轮命令：第一次执行 exit 1（验收失败）并落标记文件；第二次读到标记 exit 0。
# 用于驱动"同一 VerifySpec，两轮验收结果不同"的修复轮场景。
FLIP_COMMAND = (
    f'"{sys.executable}" -c "import pathlib, sys; '
    f"marker = pathlib.Path('flip_marker.txt'); "
    f"seen = marker.exists(); "
    f"marker.write_text('1', encoding='utf-8'); "
    f'sys.exit(0 if seen else 1)"'
)
# 计数翻轮命令：第 N 次执行（N<3）exit 1 并把计数 +1 落盘；第 3 次起 exit 0。
# 用于驱动"run 消耗 1 个修复轮仍失败 → resume 后通过"的返工续跑场景。
COUNT_COMMAND = (
    f'"{sys.executable}" -c "import pathlib, sys; '
    f"marker = pathlib.Path('count_marker.txt'); "
    f"count = int(marker.read_text(encoding='utf-8')) if marker.exists() else 0; "
    f"count += 1; "
    f"marker.write_text(str(count), encoding='utf-8'); "
    f'sys.exit(0 if count >= 3 else 1)"'
)

# 退出码漂移命令：每轮 exit 1 / 2 / 3……（命令失败文案含退出码，故每轮失败签名不同）。
# 用于驱动"验收持续失败但不重复同一签名 → 真的耗尽修复轮"的场景；恒定失败的命令
# 现在会被"无进展即停"提前拦下（见 test_identical_failure_stops_after_one_repair）。
EXIT_DRIFT_COMMAND = (
    f'"{sys.executable}" -c "import pathlib, sys; '
    f"marker = pathlib.Path('exit_drift.txt'); "
    f"count = int(marker.read_text(encoding='utf-8')) if marker.exists() else 0; "
    f"marker.write_text(str(count + 1), encoding='utf-8'); "
    f'sys.exit(count + 1)"'
)

TOOL_NAME = "task_note_write"


def text_tool(tool_name: str = TOOL_NAME, arguments: dict | None = None) -> LLMResponse:
    """文本协议工具调用响应（与 test_harness_loop 的 text_tool 同构）。"""
    payload = {
        "type": "tool_call",
        "tool_name": tool_name,
        "reason": "执行任务需要",
        "intent": f"调用{tool_name}",
        "arguments": arguments or {},
    }
    return LLMResponse(content=json.dumps(payload, ensure_ascii=False))


def text_final(content: str = "任务完成") -> LLMResponse:
    """文本协议 final 响应。"""
    return LLMResponse(
        content=json.dumps(
            {"type": "final_response", "content": content},
            ensure_ascii=False,
        )
    )


def handoff_payload_text() -> str:
    """合法交接生成输出（键与契约 handoff.items 对齐）。"""
    payload = {
        "handoff": {
            "变更文件清单": "notes/t3.md（本次新增，含示例实现）",
            "测试结论": "定向验收命令 exit 0，全部通过",
        },
        "brief": {
            "summary": "完成 T3 示例任务并自测通过",
            "produced": ["notes/t3.md"],
            "conclusions": "确定性验收通过",
            "risks": "无",
            "deviations": "无",
        },
    }
    return json.dumps(payload, ensure_ascii=False)


class FakeRegistry:
    """鸭子类型工具注册表：满足 RegistrySpecProvider / RegistryToolExecutor /
    默认 ToolPermissionPolicy（read_only 自动放行）的最小接口。"""

    def __init__(self, outcomes: list | None = None) -> None:
        self.invoked: list[tuple[str, dict]] = []
        self.outcomes = list(outcomes or [])

    def list(self):
        return [
            SimpleNamespace(
                name=TOOL_NAME,
                permission=SimpleNamespace(value="read_only"),
            )
        ]

    def get(self, name: str):
        if name == TOOL_NAME:
            return self.list()[0]
        raise KeyError(f"未注册工具：{name}")

    def specs_for_names(self, names):
        return [
            {
                "name": name,
                "description": "测试用写入工具",
                "parameters": {
                    "type": "object",
                    "properties": {"path": {"type": "string"}},
                },
            }
            for name in names
        ]

    def invoke(self, tool_name, arguments=None):
        self.invoked.append((tool_name, dict(arguments or {})))
        if self.outcomes:
            return self.outcomes.pop(0)
        return SimpleNamespace(
            success=True, content="写入完成", error="", data=None
        )


class FakeChatLLM(BaseLLM):
    """同时服务两条路径的假模型，响应池严格分开：

    - 引擎路径（chat_with_tools / chat_with_metadata）→ LLMResponse 按序弹出；
    - 交接生成路径（.chat）→ chat_responses 按序弹出，耗尽后回合法交接 JSON。
    """

    def __init__(self, engine_responses=None, *, chat_responses=None) -> None:
        self.engine_responses = list(engine_responses or [])
        self.chat_responses = list(chat_responses or [])
        self.engine_calls: list[list[dict]] = []
        self.chat_calls: list[list[dict]] = []

    def chat(self, messages) -> str:
        self.chat_calls.append([dict(message) for message in messages])
        if self.chat_responses:
            return self.chat_responses.pop(0)
        return handoff_payload_text()

    def chat_with_metadata(self, messages) -> LLMResponse:
        return LLMResponse(content=self.chat(messages))

    def chat_with_tools(self, messages, tools) -> LLMResponse:
        self.engine_calls.append([dict(message) for message in messages])
        if not self.engine_responses:
            raise AssertionError("FakeChatLLM 引擎响应已耗尽。")
        return self.engine_responses.pop(0)


def make_contract(task_id: str = "t3", *, commands=None, max_steps: int = 5) -> TaskContract:
    return TaskContract(
        id=task_id,
        title="实现示例模块并自测",
        input="上游交接：无",
        verify=VerifySpec(commands=commands if commands is not None else [OK_COMMAND]),
        handoff=HandoffSpec(items=["变更文件清单", "测试结论"]),
        budget=TaskBudget(max_steps=max_steps),
    )


class TaskSessionTestCase(unittest.TestCase):
    def setUp(self) -> None:
        # run_verify 的 cwd 与交接落盘都指向 scratch，目录必须先存在。
        SCRATCH.mkdir(parents=True, exist_ok=True)

    def tearDown(self) -> None:
        shutil.rmtree(SCRATCH, ignore_errors=True)

    def make_session(
        self,
        contract: TaskContract,
        llm: FakeChatLLM,
        *,
        registry: FakeRegistry | None = None,
        **kwargs,
    ) -> TaskSession:
        kwargs.setdefault("workspace_root", str(SCRATCH))
        kwargs.setdefault("artifacts_dir", "artifacts")
        return TaskSession(
            contract,
            llm=llm,
            tool_registry=registry or FakeRegistry(),
            **kwargs,
        )

    # ---------- 1b. 收尾协议遗忘宽容（lenient_final + 解析层既有宽容） ----------

    def test_typeless_json_final_treated_as_final_and_verified(self):
        """player 实测死法回归（2026-10 编排冒烟）。

        模型收尾输出**可解析但缺 type 字段的 JSON**（如 {"summary": ...}，或
        Markdown 中的花括号块被 JSON 修复器提取）。旧解析判 invalid（"工具协议
        type 无效：<empty>"），修复重试耗尽后旧语义直接判死——已完成的全部
        工作作废。2026-10 起解析层按"模型直接说话"直接降级为 final_response
        （无协议标记的 JSON 不再判协议无效），单次引擎调用即收尾，进入确定性
        验收；验收通过则任务照常成功落盘。
        """
        typeless = '{"summary": "决策树与行为日志已实现，33 个测试全部通过"}'
        llm = FakeChatLLM([LLMResponse(content=typeless)])
        session = self.make_session(make_contract(), llm)

        report = session.run()

        self.assertTrue(report.success)
        self.assertTrue(report.verified)
        self.assertEqual(report.stop_reason, STOP_FINAL_RESPONSE)
        # 输出原文原样成为 final_response（回传编排层 / 落报告）。
        self.assertEqual(report.final_response, typeless)
        # 解析层直接降级：单次引擎调用，不再消耗协议修复重试。
        self.assertEqual(len(llm.engine_calls), 1)
        # 验收真实执行且通过（OK_COMMAND exit 0）。
        self.assertEqual(len(report.verify_reports), 1)
        self.assertTrue(report.verify_reports[0].ok)

    def test_bare_markdown_final_verified_via_parser_leniency(self):
        """纯文本收尾（完全没有 JSON）→ 解析层既有宽容直接判 final → 验收通过。

        覆盖 parse_tool_decision 的 NoJSONObjectError 分支在完整任务会话中的
        端到端行为：模型直接说话视为 final（单次引擎调用，无协议重试）。
        """
        markdown_final = (
            "## 最终交付总结\n\n- 已实现 player 决策树与行为日志\n"
            "- 全部 33 个测试通过"
        )
        llm = FakeChatLLM([LLMResponse(content=markdown_final)])
        session = self.make_session(make_contract(), llm)

        report = session.run()

        self.assertTrue(report.success)
        self.assertTrue(report.verified)
        self.assertEqual(report.stop_reason, STOP_FINAL_RESPONSE)
        self.assertEqual(report.final_response, markdown_final)
        self.assertEqual(len(llm.engine_calls), 1)
        self.assertTrue(report.verify_reports[0].ok)

    # ---------- 1. 快乐路径 ----------

    def test_happy_path_tool_then_final_then_handoff(self):
        registry = FakeRegistry()
        events: list = []
        llm = FakeChatLLM(
            [
                text_tool(TOOL_NAME, {"path": "notes/t3.md", "content": "hello"}),
                text_final("任务完成：已写入示例模块"),
            ]
        )
        session = self.make_session(
            make_contract(), llm, registry=registry, event_sink=events.append
        )

        report = session.run()

        self.assertTrue(report.success)
        self.assertTrue(report.verified)
        self.assertEqual(report.repair_rounds_used, 0)
        self.assertEqual(report.stop_reason, STOP_FINAL_RESPONSE)
        self.assertEqual(report.handoff_error, "")
        self.assertEqual(registry.invoked, [(TOOL_NAME, {"path": "notes/t3.md", "content": "hello"})])
        # 事件经 event_sink 透传（tool_start 至少出现一次）。
        self.assertTrue(any(event.kind == EVENT_TOOL_START for event in events))
        # 验收真实跑过一次且通过。
        self.assertEqual(len(report.verify_reports), 1)
        self.assertTrue(report.verify_reports[0].ok)
        # 交接物 + 简报落盘（引擎 2 次调用；交接生成 1 次调用，路径互不串扰）。
        self.assertEqual(len(llm.engine_calls), 2)
        self.assertEqual(len(llm.chat_calls), 1)
        handoff_file = SCRATCH / "artifacts" / "t3.handoff.json"
        brief_file = SCRATCH / "artifacts" / "t3.brief.json"
        self.assertTrue(handoff_file.is_file())
        self.assertTrue(brief_file.is_file())
        handoff_data = json.loads(handoff_file.read_text(encoding="utf-8"))
        self.assertEqual(handoff_data["task_id"], "t3")
        self.assertIn("变更文件清单", handoff_data["items"])
        brief_data = json.loads(brief_file.read_text(encoding="utf-8"))
        self.assertEqual(brief_data["summary"], "完成 T3 示例任务并自测通过")
        # 报告里的落盘路径与实际文件一致（POSIX 斜杠形态）。
        self.assertEqual(report.handoff_path, handoff_file.as_posix())
        self.assertEqual(report.brief_path, brief_file.as_posix())
        self.assertIn("完成", report.message)

    # ---------- 2. 验收失败一次 → 修复轮 ----------

    def test_verify_failure_triggers_one_repair_round(self):
        llm = FakeChatLLM(
            [
                text_tool(TOOL_NAME, {"path": "notes/t3.md"}),
                text_final("第一轮结束"),
                text_final("修复后完成"),
            ]
        )
        session = self.make_session(make_contract(commands=[FLIP_COMMAND]), llm)

        report = session.run()

        self.assertTrue(report.success)
        self.assertTrue(report.verified)
        self.assertEqual(report.repair_rounds_used, 1)
        self.assertEqual(len(report.verify_reports), 2)
        self.assertFalse(report.verify_reports[0].ok)
        self.assertTrue(report.verify_reports[1].ok)
        self.assertEqual(report.handoff_error, "")
        # 上下文连续性：第二轮首次模型调用的输入 = 同一 Context 的
        # prefix + tail，既含第一轮工具观测，也含第一轮验收失败文案。
        self.assertEqual(len(llm.engine_calls), 3)
        repair_input = llm.engine_calls[2]
        joined = "\n".join(str(message.get("content") or "") for message in repair_input)
        self.assertIn("写入完成", joined)  # 第一轮观测仍在 tail
        self.assertIn("命令退出码非 0", joined)  # VerifyReport.failures 文案
        self.assertIn("请修正后重试", joined)
        # 修复输入是追加进 tail 的最后一条 user 消息。
        self.assertEqual(repair_input[-1]["role"], "user")
        self.assertIn("请修正后重试", repair_input[-1]["content"])
        # 退出通道（2026-10）：允许模型声明"该断言与事实不符"并停止，而不是空转。
        self.assertIn("与事实不符", repair_input[-1]["content"])

    # ---------- 3. 验收连续失败耗尽轮次 ----------

    def test_verify_always_fails_exhausts_repair_rounds(self):
        """失败签名每轮都变 → 仍会按 max_repair_rounds 耗尽（未被无进展判据拦下）。"""
        llm = FakeChatLLM([text_final("r1"), text_final("r2"), text_final("r3")])
        session = self.make_session(make_contract(commands=[EXIT_DRIFT_COMMAND]), llm)

        report = session.run()

        self.assertFalse(report.success)
        self.assertFalse(report.verified)
        self.assertEqual(report.repair_rounds_used, 2)  # 默认 max_repair_rounds=2
        self.assertEqual(len(report.verify_reports), 3)  # 1 + 修复轮数
        self.assertTrue(all(not item.ok for item in report.verify_reports))
        # 三次失败文案各不相同（退出码 1/2/3），确证走的是耗尽路径而非无进展早停。
        self.assertEqual(
            len({tuple(item.failures) for item in report.verify_reports}), 3
        )
        self.assertEqual(report.stop_reason, STOP_FINAL_RESPONSE)
        self.assertEqual(report.handoff_path, "")
        self.assertEqual(report.brief_path, "")
        # 未走到交接生成：交接路径零调用、无落盘。
        self.assertEqual(llm.chat_calls, [])
        self.assertFalse((SCRATCH / "artifacts").exists())

    def test_identical_failure_stops_after_one_repair(self):
        """无进展即停（2026-10）：失败项逐字未变时不再开新周期烧预算。

        恒定失败的命令每轮失败文案完全一致，说明修复没有产生任何效果——继续按
        max_repair_rounds 开新周期只会重复消耗（每个周期都有独立步数预算）。
        """
        llm = FakeChatLLM([text_final("r1"), text_final("r2"), text_final("r3")])
        session = self.make_session(make_contract(commands=[FAIL_COMMAND]), llm)

        report = session.run()

        self.assertFalse(report.success)
        self.assertFalse(report.verified)
        # 只用了 1 轮修复就停（默认上限是 2），验收跑了 2 次。
        self.assertEqual(report.repair_rounds_used, 1)
        self.assertEqual(len(report.verify_reports), 2)
        self.assertIn("逐字未变", report.message)
        # 第 3 个 final 从未被消耗：确实停在了第二轮验收之后。
        self.assertEqual(len(llm.engine_calls), 2)

    def test_max_repair_rounds_zero_runs_verify_once(self):
        llm = FakeChatLLM([text_final("r1")])
        session = self.make_session(
            make_contract("t3_zero", commands=[FAIL_COMMAND]), llm, max_repair_rounds=0
        )

        report = session.run()

        self.assertFalse(report.success)
        self.assertFalse(report.verified)
        self.assertEqual(report.repair_rounds_used, 0)
        self.assertEqual(len(report.verify_reports), 1)

    # ---------- 4. Loop 步数耗尽 ----------

    def test_loop_exhausted_fails_with_diagnostic_verify(self):
        """步数耗尽仍按完成定义判失败，但会附**诊断性**验收结果（2026-10）。

        诊断验收不改变判定（success/verified 仍为 False，且**不触发修复**），只为
        让报告能区分"活没干完"与"产物/断言有问题"——此前这里连验收都不跑，真跑中
        "活已干完、验收命令全绿"的失败因此完全不可见。
        """
        llm = FakeChatLLM(
            [
                text_tool(TOOL_NAME, {"path": "notes/t3.md"}),
                # 收尾调用（步数耗尽后补的那一次）给出的回答：它只是"这一轮说了什么"，
                # 判定仍按完成定义走（stop_reason 仍是 loop_exhausted → failed）。
                text_final("步数用完了，我只完成了写笔记。"),
            ]
        )
        # budget.max_steps=1：模型永不 final，一步工具后即耗尽。
        # 默认验收命令 OK_COMMAND：诊断验收应当**通过**。
        session = self.make_session(make_contract(max_steps=1), llm)

        report = session.run()

        self.assertFalse(report.success)
        self.assertFalse(report.verified)  # 判定未变：仍未通过
        self.assertEqual(report.stop_reason, STOP_LOOP_EXHAUSTED)
        self.assertEqual(report.repair_rounds_used, 0)  # 不触发修复
        # 收尾回答来自模型自己（不是 harness 的提示文本）。
        self.assertEqual(report.final_response, "步数用完了，我只完成了写笔记。")
        # 诊断性验收跑了 1 次，且它通过了（失败原因在循环收尾，不在产物）。
        self.assertEqual(len(report.verify_reports), 1)
        self.assertTrue(report.verify_reports[0].ok)
        self.assertIn("诊断性验收", report.message)
        self.assertIn("已通过", report.message)
        self.assertEqual(report.handoff_path, "")
        self.assertEqual(report.brief_path, "")
        self.assertEqual(report.handoff_error, "")
        self.assertTrue(report.message)
        # 未走到交接：交接路径零调用。
        self.assertEqual(llm.chat_calls, [])

    def test_loop_exhausted_reports_failing_diagnostic_verify(self):
        """诊断验收失败时的文案要与"已通过"区分开。"""
        llm = FakeChatLLM(
            [
                text_tool(TOOL_NAME, {"path": "notes/t3.md"}),
                text_final("步数用完了。"),
            ]
        )
        session = self.make_session(
            make_contract("t3_diag_fail", commands=[FAIL_COMMAND], max_steps=1), llm
        )

        report = session.run()

        self.assertFalse(report.success)
        self.assertEqual(report.stop_reason, STOP_LOOP_EXHAUSTED)
        self.assertEqual(len(report.verify_reports), 1)
        self.assertFalse(report.verify_reports[0].ok)
        self.assertIn("诊断性验收", report.message)
        self.assertIn("同样未通过", report.message)

    # ---------- 5. HandoffGenerationError ----------

    def test_handoff_generation_error_marks_failure_but_verified(self):
        llm = FakeChatLLM(
            [
                text_tool(TOOL_NAME, {"path": "notes/t3.md"}),
                text_final("完成"),
            ],
            chat_responses=["这不是 JSON", "还不是 JSON"],
        )
        session = self.make_session(make_contract(), llm)

        report = session.run()

        self.assertFalse(report.success)
        self.assertTrue(report.verified)
        self.assertTrue(report.handoff_error)
        self.assertEqual(report.stop_reason, STOP_FINAL_RESPONSE)
        self.assertEqual(len(report.verify_reports), 1)
        self.assertTrue(report.verify_reports[0].ok)
        self.assertEqual(report.handoff_path, "")
        self.assertEqual(report.brief_path, "")
        # 生成器内部最多重试 1 次：交接路径恰好 2 次调用，且无落盘。
        self.assertEqual(len(llm.chat_calls), 2)
        self.assertFalse((SCRATCH / "artifacts" / "t3.handoff.json").exists())

    # ---------- 6. TaskRunReport JSON 往返 ----------

    def test_task_run_report_json_roundtrip(self):
        report = TaskRunReport(
            contract_id="t3",
            success=True,
            verified=True,
            stop_reason=STOP_FINAL_RESPONSE,
            repair_rounds_used=1,
            verify_reports=[
                VerifyReport(
                    ok=False,
                    command_results=[
                        CommandResult(
                            command="x",
                            exit_code=1,
                            passed=False,
                            output_tail="boom",
                            duration_ms=5,
                        )
                    ],
                    failures=["命令 1/1 命令退出码非 0（exit=1）：x。"],
                    duration_ms=5,
                ),
                VerifyReport(ok=True),
            ],
            final_response="完成",
            handoff_path="data/_t3_scratch/artifacts/t3.handoff.json",
            brief_path="data/_t3_scratch/artifacts/t3.brief.json",
            handoff_error="",
            message="任务完成",
        )

        payload = json.loads(json.dumps(report.to_dict(), ensure_ascii=False))
        restored = TaskRunReport.from_dict(payload)

        self.assertEqual(restored, report)
        self.assertIsInstance(restored.verify_reports[0], VerifyReport)
        self.assertIsInstance(restored.verify_reports[0].command_results[0], CommandResult)
        # 缺失键宽松还原（对齐 task_plan/task_verify 的 from_dict 约定）。
        minimal = TaskRunReport.from_dict({"contract_id": "x"})
        self.assertEqual(minimal.contract_id, "x")
        self.assertEqual(minimal.verify_reports, [])
        self.assertFalse(minimal.success)

    # ---------- 7.（T3b）resume 返工续跑 ----------

    def test_resume_after_failed_run_completes_with_accumulated_repair_rounds(self):
        llm = FakeChatLLM(
            [text_final("r1"), text_final("r2"), text_final("更正后完成")]
        )
        session = self.make_session(
            make_contract("t3_resume", commands=[COUNT_COMMAND]),
            llm,
            max_repair_rounds=1,
        )

        # 首轮：验收失败两次（第 1 个修复轮耗尽）→ run 失败返回。
        first = session.run()

        self.assertFalse(first.success)
        self.assertFalse(first.verified)
        self.assertEqual(first.repair_rounds_used, 1)
        self.assertEqual(len(first.verify_reports), 2)  # 1 + 本次周期修复轮数
        self.assertTrue(all(not item.ok for item in first.verify_reports))
        self.assertEqual(first.handoff_path, "")
        self.assertGreater(first.context_chars, 0)
        self.assertEqual(llm.chat_calls, [])

        # 计划层返工重派（续跑修复）：验收第 3 次执行通过。
        correction = "计划层更正：实现偏离契约，请按交付要求重做后重试。"
        second = session.resume(correction=correction)

        self.assertTrue(second.success)
        self.assertTrue(second.verified)
        # repair_rounds_used 实例生命周期累计：correction 本身不计修复轮。
        self.assertEqual(second.repair_rounds_used, 1)
        self.assertEqual(second.stop_reason, STOP_FINAL_RESPONSE)
        self.assertEqual(len(second.verify_reports), 1)  # 仅本次周期
        self.assertTrue(second.verify_reports[0].ok)
        handoff_file = SCRATCH / "artifacts" / "t3_resume.handoff.json"
        brief_file = SCRATCH / "artifacts" / "t3_resume.brief.json"
        self.assertTrue(handoff_file.is_file())
        self.assertTrue(brief_file.is_file())
        self.assertEqual(second.handoff_path, handoff_file.as_posix())
        self.assertEqual(len(llm.chat_calls), 1)
        # 上下文连续性：resume 周期首次模型调用的输入 = 同一 Context，
        # 最后一条 user 消息是更正说明，且此前修复文案与失败明细仍在。
        resume_input = llm.engine_calls[2]
        self.assertEqual(resume_input[-1]["role"], "user")
        self.assertIn(correction, resume_input[-1]["content"])
        joined = "\n".join(
            str(message.get("content") or "") for message in resume_input
        )
        self.assertIn("命令退出码非 0", joined)
        self.assertIn("请修正后重试", joined)

    # ---------- 8.（T3b）resume 后 context_chars 增长 + 往返含新字段 ----------

    def test_resume_grows_context_chars_and_roundtrip_keeps_field(self):
        llm = FakeChatLLM([text_final("第一轮完成"), text_final("更正后完成")])
        session = self.make_session(make_contract("t3_chars"), llm)

        # 验收一次通过后计划层仍可凭简报把控返工（§8：验收通过但语义偏离）。
        first = session.run()
        self.assertTrue(first.success)
        self.assertGreater(first.context_chars, 0)

        second = session.resume(correction="计划层更正：补充接口文档后再次交付。")

        self.assertTrue(second.success)
        self.assertTrue(second.verified)
        self.assertGreater(second.context_chars, first.context_chars)
        # 两次周期各生成一次交接（chat 路径 2 次，引擎路径 2 次）。
        self.assertEqual(len(llm.chat_calls), 2)
        self.assertEqual(len(llm.engine_calls), 2)

        payload = json.loads(json.dumps(second.to_dict(), ensure_ascii=False))
        self.assertEqual(payload["context_chars"], second.context_chars)
        restored = TaskRunReport.from_dict(payload)
        self.assertEqual(restored, second)
        self.assertEqual(restored.context_chars, second.context_chars)

    # ---------- 8b. context_chars 的统计口径 ----------

    def test_context_chars_counts_tool_call_arguments(self):
        """工具参数必须计入上下文规模（2026-10 口径修正）。

        背景：循环回灌的助手消息 content 刻意留空（避免同一份参数被计费两次，见
        `harness/loop.py`），工具参数只存在于 tool_calls 里。若只数 content，
        整份写入文件的正文（实测单次 10k~22k 字符）就完全不进这个度量，而它正是
        返工分流阈值 `resume_max_context_chars` 所量的"上下文规模"，会导致分流
        系统性偏向"续跑修复"。
        """
        context = HarnessContext(stable_prefix=[{"role": "system", "content": "S" * 100}])
        context.append({"role": "user", "content": "U" * 50})
        context.append(
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "file_write", "arguments": "A" * 300},
                    }
                ],
            }
        )
        context.append({"role": "tool", "tool_call_id": "call_1", "content": "T" * 20})

        # 100 + 50 + (0 + len("file_write") + 300) + 20 = 480
        self.assertEqual(_context_chars(context), 480)

    def test_context_chars_supports_flat_tool_call_shape(self):
        """扁平结构（决策层的 name/arguments）同样计入，避免口径随结构分叉。"""
        context = HarnessContext()
        context.append(
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [{"name": "echo", "arguments": "X" * 10}],
            }
        )

        self.assertEqual(_context_chars(context), len("echo") + 10)


if __name__ == "__main__":
    unittest.main()
