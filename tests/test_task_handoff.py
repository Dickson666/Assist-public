"""交接物 / 完成简报生成器测试（M3 T2，agent/task_handoff.py）。

覆盖：
- 正常解析 + 双文件落盘（含 ```json 围栏容忍、POSIX 路径归一、
  ensure_ascii=False 中文可读）；
- 首轮非法 JSON → 重试 1 次后成功（断言 LLM 被调 2 次、重试 prompt
  附解析错误与上轮原文）；
- 结构不完整（handoff 非 dict）同样计入可重试失败；
- 连续非法 → HandoffGenerationError；
- 字段语义：summary ≤200 字截断、契约条目缺失补占位、extra_context 入 prompt；
- 两个文档 dataclass 的 to_dict → from_dict JSON 往返无损。

FakeLLM 内联定义，风格对齐 tests.helpers.SequenceLLM（记录 calls、按序
弹出 responses）。临时目录固定在工作区内 data/_t2_scratch/，不用 tempfile。
"""

import json
import shutil
import unittest
from pathlib import Path

from agent.task_plan import HandoffSpec, TaskContract, VerifySpec
from agent.task_handoff import (
    SUMMARY_MAX_CHARS,
    CompletionBrief,
    HandoffDocument,
    HandoffGenerationError,
    HandoffGenerator,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRATCH_ROOT = REPO_ROOT / "data" / "_t2_scratch" / "test_task_handoff"

HANDOFF_ITEMS = [
    "变更文件清单",
    "对外接口契约",
    "测试结论",
    "未完成事项",
]


class FakeLLM:
    """SequenceLLM 风格的假 LLM：记录 messages，按序返回 responses。"""

    def __init__(self, responses: list[str]) -> None:
        self.responses = list(responses)
        self.calls: list[list[dict]] = []

    def chat(self, messages: list[dict]) -> str:
        self.calls.append([dict(message) for message in messages])
        if not self.responses:
            raise AssertionError("FakeLLM 收到超出预期的调用次数")
        return self.responses.pop(0)


def make_contract(cid: str = "db") -> TaskContract:
    return TaskContract(
        id=cid,
        title="实现数据库层",
        input="输入：上游 schema",
        verify=VerifySpec(
            commands=["python -m pytest tests/test_db.py"],
        ),
        handoff=HandoffSpec(items=list(HANDOFF_ITEMS)),
    )


def valid_payload(**overrides) -> str:
    brief = {
        "summary": "实现了数据库层并通过定向测试。",
        "produced": ["app\\db.py", "tests/test_db.py"],
        "conclusions": "定向测试 3 项全绿。",
        "risks": "无已知风险。",
        "deviations": "无偏离。",
    }
    brief.update(overrides.get("brief", {}))
    payload = {
        "handoff": {item: f"【{item}】内容" for item in HANDOFF_ITEMS},
        "brief": brief,
    }
    payload.update(overrides.get("top", {}))
    return json.dumps(payload, ensure_ascii=False)


def fenced(payload: str) -> str:
    return f"```json\n{payload}\n```"


class TaskHandoffTestCase(unittest.TestCase):
    def setUp(self) -> None:
        self.scratch = SCRATCH_ROOT / self._testMethodName
        self.scratch.mkdir(parents=True, exist_ok=True)
        self.contract = make_contract()

    def tearDown(self) -> None:
        shutil.rmtree(SCRATCH_ROOT, ignore_errors=True)

    def make_generator(self, llm: FakeLLM, artifacts_dir: str = "artifacts") -> HandoffGenerator:
        return HandoffGenerator(llm, workspace_root=self.scratch, artifacts_dir=artifacts_dir)


class GenerateTests(TaskHandoffTestCase):
    def test_parses_fenced_json_and_persists_two_files(self) -> None:
        llm = FakeLLM([fenced(valid_payload())])
        generator = self.make_generator(llm)
        document, brief = generator.generate(self.contract)

        # 文档内容：条目键 = 契约条目原文，任务 id 对齐。
        self.assertEqual(document.task_id, "db")
        self.assertEqual(list(document.items.keys()), HANDOFF_ITEMS)
        self.assertEqual(document.items["变更文件清单"], "【变更文件清单】内容")
        self.assertEqual(brief.task_id, "db")
        self.assertEqual(brief.summary, "实现了数据库层并通过定向测试。")
        self.assertEqual(brief.produced, ["app/db.py", "tests/test_db.py"])  # POSIX 归一
        self.assertEqual(brief.conclusions, "定向测试 3 项全绿。")
        self.assertEqual(brief.risks, "无已知风险。")
        self.assertEqual(brief.deviations, "无偏离。")

        # 单次调用。
        self.assertEqual(len(llm.calls), 1)

        # 落盘：两份文件、ensure_ascii=False 中文原样、内容可 JSON 往返。
        handoff_path = self.scratch / "artifacts" / "db.handoff.json"
        brief_path = self.scratch / "artifacts" / "db.brief.json"
        self.assertTrue(handoff_path.is_file())
        self.assertTrue(brief_path.is_file())
        handoff_raw = handoff_path.read_text(encoding="utf-8")
        brief_raw = brief_path.read_text(encoding="utf-8")
        self.assertIn("实现了数据库层并通过定向测试。", brief_raw)  # 未被转义
        self.assertEqual(HandoffDocument.from_dict(json.loads(handoff_raw)), document)
        self.assertEqual(CompletionBrief.from_dict(json.loads(brief_raw)), brief)

    def test_prompt_contains_contract_and_extra_context(self) -> None:
        llm = FakeLLM([valid_payload()])
        generator = self.make_generator(llm)
        generator.generate(self.contract, extra_context="执行要点：先建表再写迁移")
        user_message = llm.calls[0][-1]["content"]
        self.assertIn("db", user_message)
        self.assertIn("实现数据库层", user_message)
        self.assertIn("变更文件清单", user_message)
        self.assertIn("未完成事项", user_message)
        self.assertIn("执行要点：先建表再写迁移", user_message)

    def test_retry_after_invalid_json_succeeds(self) -> None:
        llm = FakeLLM(["这不是 JSON", valid_payload()])
        generator = self.make_generator(llm)
        document, _ = generator.generate(self.contract)

        self.assertEqual(len(llm.calls), 2)  # 首轮 + 一次重试
        self.assertEqual(document.items["测试结论"], "【测试结论】内容")
        # 重试 prompt 附上解析错误与上轮原文（第二条 user 消息）。
        retry_message = llm.calls[1][-1]["content"]
        self.assertIn("无法解析", retry_message)
        self.assertIn("这不是 JSON", retry_message)
        self.assertIn("handoff", retry_message)  # 重申输出格式

    def test_structure_error_counts_as_parse_failure(self) -> None:
        # handoff 不是 dict：结构不完整，同样走重试而不是拿残缺结果。
        llm = FakeLLM(['{"handoff": "不是对象"}', valid_payload()])
        generator = self.make_generator(llm)
        document, _ = generator.generate(self.contract)
        self.assertEqual(len(llm.calls), 2)
        self.assertIn("不是对象", llm.calls[1][-1]["content"])
        self.assertEqual(list(document.items.keys()), HANDOFF_ITEMS)

    def test_consecutive_invalid_json_raises(self) -> None:
        llm = FakeLLM(["bad-1", "bad-2"])
        generator = self.make_generator(llm)
        with self.assertRaises(HandoffGenerationError) as ctx:
            generator.generate(self.contract)
        self.assertEqual(len(llm.calls), 2)  # 至多重试 1 次
        message = str(ctx.exception)
        self.assertIn("db", message)
        self.assertIn("bad-1", message)
        self.assertIn("bad-2", message)


class FieldSemanticsTests(TaskHandoffTestCase):
    def test_summary_truncated_to_limit(self) -> None:
        long_summary = "长" * (SUMMARY_MAX_CHARS + 100)
        llm = FakeLLM([valid_payload(brief={"summary": long_summary})])
        generator = self.make_generator(llm)
        _, brief = generator.generate(self.contract)
        self.assertEqual(len(brief.summary), SUMMARY_MAX_CHARS)
        self.assertTrue(brief.summary.startswith("长长"))

    def test_missing_handoff_item_filled_honestly(self) -> None:
        partial_handoff = {"变更文件清单": "app/db.py"}
        llm = FakeLLM([valid_payload(top={"handoff": partial_handoff})])
        generator = self.make_generator(llm)
        document, _ = generator.generate(self.contract)
        self.assertEqual(document.items["变更文件清单"], "app/db.py")
        # 缺失条目不编造：键保留、值如实标注未收到。
        self.assertIn("未完成", document.items["未完成事项"])
        self.assertIn("未完成", document.items["对外接口契约"])

    def test_non_string_item_values_normalized_to_text(self) -> None:
        llm = FakeLLM([valid_payload(top={"handoff": {"变更文件清单": ["a.py", "b.py"]}})])
        generator = self.make_generator(llm)
        document, _ = generator.generate(self.contract)
        self.assertIn("a.py", document.items["变更文件清单"])
        self.assertIn("b.py", document.items["变更文件清单"])

    def test_nested_artifacts_dir_created(self) -> None:
        llm = FakeLLM([valid_payload()])
        generator = self.make_generator(llm, artifacts_dir="artifacts/nested")
        generator.generate(self.contract)
        self.assertTrue((self.scratch / "artifacts" / "nested" / "db.brief.json").is_file())


class RoundTripTests(TaskHandoffTestCase):
    def test_handoff_document_round_trip(self) -> None:
        original = HandoffDocument(task_id="db", items={"变更文件清单": "app/db.py"})
        restored = HandoffDocument.from_dict(json.loads(json.dumps(original.to_dict())))
        self.assertEqual(restored, original)

    def test_completion_brief_round_trip(self) -> None:
        original = CompletionBrief(
            task_id="db",
            summary="做完了。",
            produced=["app/db.py"],
            conclusions="全绿。",
            risks="无。",
            deviations="无。",
        )
        restored = CompletionBrief.from_dict(json.loads(json.dumps(original.to_dict())))
        self.assertEqual(restored, original)


if __name__ == "__main__":
    unittest.main()
