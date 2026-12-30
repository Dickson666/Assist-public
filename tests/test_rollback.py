"""rollback（对话记录回滚 v1）单元测试。

用真实 `HarnessSession` + FakeLLM 跑几轮真 turn（沿用
`test_harness_stream_invariants.py` 的装配），验证四组语义：
1. 回滚 = 追加 retract 标记：记录层原文一行不改（I2），历史注入立即变短；
2. 幂等：撤到当前尾部无事可做；撤到底（keep=0）合法；
3. 参数解析与边界校验（负数 / 超界 / 坏参数）；
4. 有未确认挂起时拒绝回滚（`pending_states_block_rollback`）；产品记忆回灌后
   与被撤回轮的内容脱钩。
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from agent.progress import NoopProgressSink
from agent.trace import AgentTrace
from agent_tools import build_default_registry
from harness import LoopConfig
from harness.conversation import ConversationLog
from harness.pending import LoopState, LoopStateStore
from harness.session import HarnessSession
from llm import BaseLLM, LLMResponse
from memory import ConversationMemory
from post_turn import restore_memory_from_log
from rollback import (
    describe_plan,
    pending_states_block_rollback,
    plan_rollback,
    rollback_conversation,
    rollback_keep_turns_from_args,
)


class ScriptLLM(BaseLLM):
    """按脚本出队的假模型：只产终答（对话文本），不调工具。"""

    def __init__(self, answers: list[str]) -> None:
        self.answers = list(answers)
        self.seen: list[list[dict]] = []

    def _pop(self, messages) -> LLMResponse:
        self.seen.append([json.loads(json.dumps(m)) for m in messages])
        return LLMResponse(content=self.answers.pop(0))

    def chat(self, messages) -> str:
        return self._pop(messages).content

    def chat_with_metadata(self, messages) -> LLMResponse:
        return self._pop(messages)


class RollbackTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.log = ConversationLog(
            directory=self.root / "sessions", session_id="rollback"
        )
        registry = build_default_registry()

        class _Prefix:
            system_prompt = "SYS"
            safety_boundary = "SAFETY"
            tool_use_prompt = "TOOL_USE"
            tool_specs = registry.specs_for_names(["echo"])

        class _Persona:
            full_persona = "PERSONA"
            safety_boundary = "SAFETY"

        class _Assembler:
            def assemble(self, parts):
                return [
                    {"role": "system", "content": f"system:{parts.system_prompt}"},
                    {"role": "system", "content": "tool_schema:echo"},
                    {"role": "user", "content": parts.user_message},
                ]

        self.prefix = _Prefix()
        self.persona = _Persona()
        self.assembler = _Assembler()
        self.llm = ScriptLLM(
            ["第一轮回答。", "第二轮回答。", "第三轮回答。", "第四轮回答。"]
        )
        self.session = HarnessSession(
            llm_client=self.llm,
            tool_registry=registry,
            prompt_assembler=self.assembler,
            loop_config=LoopConfig(max_steps=3),
            progress_sink=NoopProgressSink(),
            conversation_log=self.log,
        )

    def run_turns(self, count: int) -> None:
        for index in range(count):
            self.session.run_turn(
                _request(self.prefix, self.persona, f"第{index + 1}个问题")
            )

    def raw_bytes(self) -> str:
        return self.log.path.read_text(encoding="utf-8")

    # ---------- 语义 1：追加标记、原文不改、注入变短 ----------

    def test_rollback_retracts_tail_turns_and_keeps_bytes(self):
        self.run_turns(3)
        before = self.raw_bytes()

        plan = rollback_conversation(self.log, 1)

        self.assertEqual(plan.retract_turns, (2, 3))
        self.assertEqual(plan.retracted_messages, 4)  # 每轮 user + assistant 两条
        self.assertIsNotNone(plan.marker)
        self.assertEqual(plan.marker.reason, "rollback")
        # I2：记录层只增不改——回滚后的文件以回滚前的完整字节开头。
        after = self.raw_bytes()
        self.assertTrue(after.startswith(before))
        self.assertGreater(len(after), len(before))
        # 轮数（记账单位）不变；变的是翻译后的历史。
        self.assertEqual(self.log.turn_count(), 3)
        history = self.log.history_messages()
        self.assertEqual([m["content"] for m in history], ["第1个问题", "第一轮回答。"])

    def test_next_turn_reads_retracted_history(self):
        self.run_turns(3)
        rollback_conversation(self.log, 1)

        self.session.run_turn(_request(self.prefix, self.persona, "第4个问题"))

        last_messages = self.llm.seen[-1]
        contents = [m["content"] for m in last_messages]
        # 只剩第 1 轮 + 本轮新消息；被撤的第 2/3 轮不出现在模型的输入里。
        self.assertNotIn("第二轮回答。", contents)
        self.assertNotIn("第三轮回答。", contents)
        self.assertIn("第1个问题", contents)
        self.assertIn("第4个问题", contents)

    def test_rollback_to_zero_clears_history(self):
        self.run_turns(2)
        plan = rollback_conversation(self.log, 0)
        self.assertEqual(plan.retract_turns, (1, 2))
        self.assertEqual(self.log.history_messages(), [])

    # ---------- 语义 2：幂等 ----------

    def test_second_rollback_to_same_point_is_noop(self):
        self.run_turns(3)
        first = rollback_conversation(self.log, 1)
        self.assertIsNotNone(first.marker)
        bytes_after_first = self.raw_bytes()

        second = rollback_conversation(self.log, 1)
        self.assertIsNone(second.marker)  # 无事可做：不写空标记
        self.assertEqual(self.raw_bytes(), bytes_after_first)
        self.assertIn("无需回滚", describe_plan(second))

    def test_rollback_then_extend_further(self):
        self.run_turns(3)
        rollback_conversation(self.log, 2)
        plan = rollback_conversation(self.log, 1)
        # 第二次只**新**撤第 1 轮（第 3 轮已在第一次被撤），增量且最小。
        self.assertEqual(plan.retract_turns, (2,))
        # 保留前 1 轮：历史只剩第 1 轮的 user + assistant。
        self.assertEqual(
            [m["content"] for m in self.log.history_messages()],
            ["第1个问题", "第一轮回答。"],
        )

    # ---------- 语义 3：参数与边界 ----------

    def test_arg_parsing(self):
        self.assertEqual(rollback_keep_turns_from_args(3, ""), (2, False))
        self.assertEqual(rollback_keep_turns_from_args(3, "--to-turn 1"), (1, True))
        self.assertEqual(rollback_keep_turns_from_args(3, "  "), (2, False))
        for bad in ("--to-turn", "--to-turn x", "1", "now"):
            with self.assertRaises(ValueError):
                rollback_keep_turns_from_args(3, bad)

    def test_keep_turns_out_of_range(self):
        self.run_turns(2)
        with self.assertRaises(ValueError):
            plan_rollback(self.log, 3)
        with self.assertRaises(ValueError):
            plan_rollback(self.log, -1)

    def test_rollback_without_turns_is_noop_not_error(self):
        # 空会话回滚 keep=0：无事可做（无标记可写），而不是报错——CLI 侧由
        # 参数解析提前拦“没有可回滚的轮”，核心函数对空输入保持幂等。
        plan = rollback_conversation(self.log, 0)
        self.assertIsNone(plan.marker)
        self.assertEqual(plan.retract_turns, ())
        self.assertIn("无需回滚", describe_plan(plan))

    # ---------- 语义 4：挂起拒绝与记忆重同步 ----------

    def test_pending_state_blocks_rollback(self):
        store = LoopStateStore(
            state_path=self.root / "pending_loop.json", expire_hours=0
        )
        store.save(LoopState(id="a1", user_message="挂着", reason="需要确认"))
        blocking = pending_states_block_rollback(store)
        self.assertEqual([state.id for state in blocking], ["a1"])

    def test_non_pending_states_do_not_block(self):
        store = LoopStateStore(
            state_path=self.root / "pending_loop.json", expire_hours=0
        )
        store.save(LoopState(id="a1", user_message="旧现场", status="completed"))
        self.assertEqual(pending_states_block_rollback(store), [])

    def test_memory_resyncs_to_retracted_stream(self):
        self.run_turns(3)
        memory = ConversationMemory()
        memory.recent_messages = [{"role": "user", "content": "第3个问题"}]
        memory.conversation_summary = "残留摘要"

        rollback_conversation(self.log, 1)
        restore_memory_from_log(memory, self.log)

        contents = [m["content"] for m in memory.recent_messages]
        self.assertEqual(contents, ["第1个问题", "第一轮回答。"])
        self.assertNotIn("第3个问题", [m["content"] for m in memory.recent_messages])


def _request(prefix, persona, message: str):
    """会话门面的最小 TurnRequest（对齐流不变量测试的构造）。"""

    from harness.session import TurnRequest

    return TurnRequest(message=message, agent_task=message, persona=persona, prefix=prefix)


if __name__ == "__main__":
    unittest.main()
