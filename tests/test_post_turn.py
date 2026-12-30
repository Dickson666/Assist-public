"""post_turn 的压缩触发与重启回灌测试（WP8 频率修正）。

覆盖：① 压缩不再每轮触发，而是记录层未压缩原文达到 token 预算才压一次；
② 压缩失败不写标记、保持"未压缩"语义；③ 没有会话记录时退回消息条数门槛；
④ 重启后从记录层回灌产品记忆，使摘要覆盖范围与压缩前沿始终一致；
⑤ 会话结束人格更新（2026-09 从每轮收尾移来）的成功与失败降级。
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from agent.trace import AgentTraceLogger
from harness.conversation import CompactionMarker, ConversationLog
from harness.translation import DEFAULT_MAX_TOKENS
from llm import LLMError
from memory.conversation import ConversationMemory
from persona import PersonaProfile
import post_turn
from post_turn import build_turn_hooks, restore_memory_from_log


class FakeUtilityLLM:
    """假 consolidated LLM：记录调用次数与最后一次输入。"""

    def __init__(self, summary: str = "压缩后的摘要", fail: bool = False) -> None:
        self.summary = summary
        self.fail = fail
        self.calls = 0
        self.prompts: list[str] = []

    def chat(self, messages):
        self.calls += 1
        self.prompts.append(messages[-1]["content"])
        if self.fail:
            raise ValueError("记忆整理返回内容不是 JSON 对象。")
        return json.dumps(
            {
                "conversation_summary": self.summary,
                "active_constraints": [],
                "important_memory_candidates": [],
            },
            ensure_ascii=False,
        )

    @property
    def last_prompt(self) -> str:
        return self.prompts[-1] if self.prompts else ""


class FakePersonaLLM:
    """假 persona 更新 LLM：返回固定补充人格文本，或抛 LLMError 模拟降级。"""

    def __init__(self, text: str = "新的偏好描述", fail: bool = False) -> None:
        self.text = text
        self.fail = fail
        self.calls = 0

    def chat(self, messages):
        self.calls += 1
        if self.fail:
            raise LLMError("utility 服务超时")
        return self.text


class FakeProgress:
    def emit(self, _event) -> None:
        pass


class PostTurnTestBase(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        root = Path(self.tmpdir.name)
        self.log = ConversationLog(directory=root / "sessions", session_id="s1")
        self.memory = ConversationMemory()
        self.llm = FakeUtilityLLM()
        self.trace_path = root / "trace.jsonl"
        self.trace_logger = AgentTraceLogger(str(self.trace_path))

    def tearDown(self) -> None:
        self.tmpdir.cleanup()

    def hooks(self, *, conversation_log: ConversationLog | None = "default", enabled: bool = True):
        log = self.log if conversation_log == "default" else conversation_log
        return build_turn_hooks(
            memory=self.memory,
            important_memory_store=SimpleNamespace(),
            utility_llm_client=self.llm,
            memory_consolidation_prompt="整理提示词",
            trace_logger=self.trace_logger,
            progress_sink=FakeProgress(),
            memory_maintenance_enabled=enabled,
            conversation_log=log,
        )

    def record_turn(self, index: int) -> None:
        """往消息流里追加一轮（user + assistant + 轮标记）。"""
        turn = self.log.next_turn()
        self.log.append_messages(
            [
                {"role": "user", "content": f"问题{index}"},
                {"role": "assistant", "content": f"回答{index}"},
            ],
            turn=turn,
        )
        self.log.append_turn(turn=turn, stop_reason="final_response")

    def run_turn(self, hooks, index: int) -> None:
        """模拟一轮收尾：记录一轮对话 + 跑钩子（`memory.remember` 由钩子自己做）。"""
        self.record_turn(index)
        hooks.on_turn_completed(
            SimpleNamespace(user_message=f"问题{index}", final_response=f"回答{index}")
        )

    def markers(self) -> list[CompactionMarker]:
        return [
            record for record in self.log.records() if isinstance(record, CompactionMarker)
        ]


class CompactionTriggerTest(PostTurnTestBase):
    def test_compaction_is_not_per_turn(self):
        hooks = self.hooks()

        for index in range(1, 21):
            self.run_turn(hooks, index)

        # 20 轮小对话远未到 token 预算：一次摘要调用都没有，也没有标记。
        self.assertEqual(self.llm.calls, 0)
        self.assertEqual(self.markers(), [])
        # 注意：产品记忆的条数门槛此时已满足（>8 条），但压缩判据不再看它。
        self.assertTrue(self.memory.should_compact())
        self.assertLess(self.log.kept_tokens(), DEFAULT_MAX_TOKENS)

    def test_token_budget_triggers_one_compaction(self):
        hooks = self.hooks()
        for index in range(1, 5):
            self.run_turn(hooks, index)  # 真实预算：不触发

        with mock.patch.object(post_turn, "DEFAULT_MAX_TOKENS", 1):
            self.run_turn(hooks, 5)  # 达到预算：压一次

        for index in range(6, 8):
            self.run_turn(hooks, index)  # 压缩后重新低于预算：不再触发

        self.assertEqual(self.llm.calls, 1)
        markers = self.markers()
        self.assertEqual(len(markers), 1)
        # 保留最近 8 条消息（= 最近 4 轮），因此前沿 = 倒数第 9 条消息 = 第 1 轮的回答。
        self.assertEqual(markers[0].up_to_seq, 2)
        self.assertEqual(markers[0].summary, self.llm.summary)
        self.assertEqual(self.memory.conversation_summary, self.llm.summary)
        # 压缩后记忆继续累积（下次达到预算才再裁剪），不再每轮裁。
        self.assertEqual(len(self.memory.recent_messages), 12)
        # 摘要输入 = 翻译结果里"将被压缩的那段"（第 1 轮），不含保留的尾部。
        self.assertIn("问题1", self.llm.last_prompt)
        self.assertNotIn("问题5", self.llm.last_prompt)

    def test_failed_summary_keeps_uncompressed_semantics(self):
        hooks = self.hooks()
        self.llm.fail = True

        with mock.patch.object(post_turn, "DEFAULT_MAX_TOKENS", 1):
            for index in range(1, 7):
                self.run_turn(hooks, index)

        # 摘要失败：不写标记、不裁剪记忆（提示词照旧是全量原文，下轮重试）。
        self.assertEqual(self.markers(), [])
        self.assertEqual(len(self.memory.recent_messages), 12)
        self.assertIn("memory_compact", self.trace_path.read_text(encoding="utf-8"))

    def test_without_log_falls_back_to_message_count(self):
        hooks = self.hooks(conversation_log=None)

        for index in range(1, 6):
            self.run_turn(hooks, index)

        # 没有记录层：recent_messages 会直接进 prompt，继续按条数门槛压。
        self.assertEqual(self.llm.calls, 1)
        self.assertEqual(len(self.memory.recent_messages), 8)
        self.assertEqual(self.markers(), [])  # 拿不到 log 时不碰记录层

    def test_maintenance_disabled_keeps_compaction_but_skips_candidates(self):
        """2026-10 解耦：维护开关不再连坐压缩，只隔离重要记忆候选写入。"""
        hooks = self.hooks(enabled=False)

        with mock.patch.object(post_turn, "DEFAULT_MAX_TOKENS", 1):
            for index in range(1, 7):
                self.run_turn(hooks, index)

        # 预算到了照常压：调 utility LLM、推进压缩前沿（工具往返进历史后，压缩
        # 若被 test_mode 的维护开关一起关掉，上下文会无界增长）。
        self.assertGreater(self.llm.calls, 0)
        self.assertGreaterEqual(len(self.markers()), 1)
        # 重要记忆候选写入仍在维护门控内：important_memory_store 是裸 SimpleNamespace，
        # 若被调用会直接 AttributeError（此处能跑完 = 没碰它）。
        self.assertIsNotNone(hooks)


class RestoreMemoryTest(PostTurnTestBase):
    def seed(self, turns: int, *, up_to_seq: int, summary: str) -> None:
        for index in range(1, turns + 1):
            self.record_turn(index)
        self.log.append_compaction(up_to_seq=up_to_seq, summary=summary)

    def test_restores_summary_and_recent_turns(self):
        # 前沿压掉前 2 轮（= 消息 1..5），剩下第 3–6 轮 = 8 条消息。
        self.seed(6, up_to_seq=5, summary="旧摘要")
        memory = ConversationMemory()

        restore_memory_from_log(memory, self.log)

        self.assertEqual(memory.conversation_summary, "旧摘要")
        self.assertEqual(
            [message["content"] for message in memory.recent_messages[:2]],
            ["问题3", "回答3"],
        )
        self.assertEqual(len(memory.recent_messages), memory.max_recent_messages)

    def test_restored_memory_keeps_frontier_and_summary_in_sync(self):
        """重启场景回归：回灌后第一次压缩不会"跳过没被摘要覆盖的轮次"。"""
        self.seed(10, up_to_seq=17, summary="旧摘要")  # 压掉前 6 轮
        memory = ConversationMemory()
        restore_memory_from_log(memory, self.log)
        self.memory = memory
        hooks = self.hooks()
        # 回灌后 recent_messages = 第 7–10 轮，之后每轮回灌/新增都走同一条通路。
        with mock.patch.object(post_turn, "DEFAULT_MAX_TOKENS", 1):
            for index in range(11, 16):
                self.run_turn(hooks, index)

        marker = self.markers()[-1]
        # 回灌后的第一次压缩从"前沿之后最早的未压缩轮"（第 7 轮）接着压，接缝无缝；
        # 且以记录层当前生效的摘要作为已有摘要。
        self.assertIn("旧摘要", self.llm.prompts[0])
        self.assertIn("问题7", self.llm.prompts[0])
        # 前沿单调前进（没有回退、没有复用 seq）。
        self.assertGreater(marker.up_to_seq, 17)
        # 翻译结果 = 新摘要 + 保留窗口，中间没有缺口。
        contents = [message["content"] for message in self.log.history_messages()]
        self.assertEqual(contents[0], "更早的对话摘要：\n压缩后的摘要")
        self.assertEqual(len(contents), 1 + self.memory.max_recent_messages)
        self.assertNotIn("问题7", contents)

    def test_restore_without_log_is_a_noop(self):
        memory = ConversationMemory()

        restore_memory_from_log(memory, None)

        self.assertEqual(memory.conversation_summary, "")
        self.assertEqual(memory.recent_messages, [])


class SessionEndPersonaUpdateTest(PostTurnTestBase):
    """会话结束人格更新（2026-09 从每轮收尾移来，见 post_turn 模块 docstring）。"""

    def test_success_updates_evolving_persona(self):
        persona = PersonaProfile("基础人格", "安全边界")
        self.memory.remember("问题1", "回答1")
        llm = FakePersonaLLM()

        result = post_turn.update_persona_at_session_end(
            memory=self.memory,
            persona_profile=persona,
            utility_llm_client=llm,
            persona_update_prompt="人格提示词",
            trace_logger=self.trace_logger,
            progress_sink=FakeProgress(),
        )

        self.assertTrue(result)
        self.assertEqual(persona.evolving_persona, "新的偏好描述")
        self.assertEqual(llm.calls, 1)

    def test_failure_keeps_existing_persona_and_writes_trace(self):
        persona = PersonaProfile("基础人格", "安全边界")
        persona.evolving_persona = "旧偏好"
        self.memory.remember("问题1", "回答1")
        llm = FakePersonaLLM(fail=True)

        result = post_turn.update_persona_at_session_end(
            memory=self.memory,
            persona_profile=persona,
            utility_llm_client=llm,
            persona_update_prompt="人格提示词",
            trace_logger=self.trace_logger,
        )

        self.assertFalse(result)
        self.assertEqual(persona.evolving_persona, "旧偏好")
        self.assertIn("persona_update", self.trace_path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
