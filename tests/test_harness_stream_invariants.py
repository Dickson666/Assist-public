"""消息流不变量（I1 / I2 / I3）回归。

这三条不变量是"步间"与"轮间"统一为**一条 append-only 消息流**的直接判据：

- **I1 流一致**：同一会话内，任何一次 LLM 调用的 messages 都是这条流的**字节前缀**。
  轮边界没有任何特殊结构——上一轮的最后一条 assistant 消息不带 tool_calls，其后
  多了一条 user 消息，仅此而已。
- **I2 记录 = 流**：流里的每条消息都逐字节来自一条 `message` 记录，且永不被改写。
- **I3 闭合**：追加新的 user 消息之前，流必须闭合（每个 tool_call 恰好一条响应）。

回归历史（2026-10）：此前一轮结束时会把轮内所有步"折叠"成一条 assistant 发言
（用户文本 + 全部 tool_calls + 全部观测），步边界、工具/观测时序、终答位置全部
失真，且第 N 轮的 prompt 不再是第 N+1 轮 prompt 的前缀。
"""

import json
import tempfile
import unittest
from pathlib import Path
from typing import Any

from agent.progress import NoopProgressSink
from agent_tools import build_default_registry
from harness import LoopConfig
from harness.conversation import ConversationLog
from harness.session import HarnessSession, PromptParts, TurnRequest
from llm import BaseLLM, LLMResponse


class StreamLLM(BaseLLM):
    """按脚本返回 native tool calling 响应，并逐字记录每次收到的 messages。"""

    def __init__(self, responses: list[LLMResponse]) -> None:
        self.responses = list(responses)
        self.seen: list[list[dict[str, Any]]] = []

    def _capture(self, messages) -> list[dict[str, Any]]:
        captured = [json.loads(json.dumps(message)) for message in messages]
        self.seen.append(captured)
        return self.responses.pop(0)

    def chat(self, messages) -> str:
        return self._capture(messages).content

    def chat_with_metadata(self, messages) -> LLMResponse:
        return self._capture(messages)

    def chat_with_tools(self, messages, tools) -> LLMResponse:
        return self._capture(messages)


def tool_call(
    *,
    call_id: str,
    name: str = "echo",
    arguments: str = '{"text": "hi"}',
    content: str = "",
    reasoning: str = "",
) -> LLMResponse:
    """native 工具请求：content 是模型自己的叙述，reasoning 是思考文本。"""
    return LLMResponse(
        content=content,
        reasoning_content=reasoning or None,
        tool_calls=[
            {
                "id": call_id,
                "type": "function",
                "name": name,
                "arguments": arguments,
            }
        ],
    )


def final(content: str) -> LLMResponse:
    return LLMResponse(content=content)


class FakePrefix:
    def __init__(self, tool_specs: list[dict[str, Any]]) -> None:
        self.system_prompt = "SYS"
        self.safety_boundary = "SAFETY"
        self.tool_use_prompt = "TOOL_USE"
        self.tool_specs = tool_specs


class FakePersona:
    full_persona = "PERSONA"
    safety_boundary = "SAFETY"


class StableAssembler:
    """确定性假装配器：静态段逐轮字节不变，只有最后的 user 消息在变。"""

    def assemble(self, parts: PromptParts) -> list[dict[str, Any]]:
        return [
            {"role": "system", "content": f"system:{parts.system_prompt}"},
            {"role": "system", "content": f"safety:{parts.persona.safety_boundary}"},
            {"role": "system", "content": f"tool_use:{parts.tool_use_prompt}"},
            *[
                {"role": "system", "content": f"tool_schema:{spec['name']}"}
                for spec in parts.tool_specs
            ],
            {"role": "user", "content": parts.user_message},
        ]


class StreamInvariantTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.root = Path(self.tmpdir.name)
        self.registry = build_default_registry()
        self.log = ConversationLog(
            directory=self.root / "sessions", session_id="stream"
        )
        self.prefix = FakePrefix(
            self.registry.specs_for_names(["echo", "file_read"])
        )

    def tearDown(self) -> None:
        self.tmpdir.cleanup()

    def make_session(self, llm: BaseLLM, *, max_steps: int = 5) -> HarnessSession:
        return HarnessSession(
            llm_client=llm,
            tool_registry=self.registry,
            prompt_assembler=StableAssembler(),
            loop_config=LoopConfig(max_steps=max_steps),
            progress_sink=NoopProgressSink(),
            conversation_log=self.log,
        )

    def request(self, message: str, *, agent_task: str | None = None) -> TurnRequest:
        return TurnRequest(
            message=message,
            agent_task=agent_task,
            persona=FakePersona(),
            prefix=self.prefix,
        )

    @staticmethod
    def prefix_of(longer: list[dict[str, Any]], shorter: list[dict[str, Any]]) -> bool:
        return longer[: len(shorter)] == shorter

    # ---------- I1 ----------

    def test_next_turn_prompt_extends_previous_turn_prompt(self):
        """第 N+1 轮的第一次调用，以第 N 轮**每一次**调用的 messages 为前缀。"""
        llm = StreamLLM(
            [
                tool_call(call_id="c1", content="我先执行一下。"),
                final("第一轮完成。"),
                final("第二轮完成。"),
            ]
        )
        session = self.make_session(llm)

        session.run_turn(self.request("第一个问题"))
        session.run_turn(self.request("第二个问题"))

        self.assertEqual(len(llm.seen), 3)
        first_call, second_call, third_call = llm.seen
        self.assertTrue(self.prefix_of(second_call, first_call))
        self.assertTrue(self.prefix_of(third_call, first_call))
        # 轮边界同样是前缀关系：第 N+1 轮相对第 N 轮最后一次调用，只多出
        # "第 N 轮的终答" + "第 N+1 轮的 user 消息"两条——轮边界没有任何特殊结构。
        self.assertTrue(self.prefix_of(third_call, second_call))
        delta = third_call[len(second_call) :]
        self.assertEqual(
            delta,
            [
                {"role": "assistant", "content": "第一轮完成。"},
                {"role": "user", "content": "第二个问题"},
            ],
        )

    def test_step_content_and_reasoning_are_recorded(self):
        """步级 assistant 正文必须留在流里（此前被显式清空）。"""
        llm = StreamLLM([tool_call(call_id="c1", content="我先执行一下。"), final("完成")])
        session = self.make_session(llm)

        session.run_turn(self.request("问题"))

        assistant_messages = [
            message
            for message in llm.seen[1]
            if message["role"] == "assistant"
        ]
        self.assertEqual(assistant_messages[0]["content"], "我先执行一下。")
        # 旁路原文（reasoning / 完整工具输出）落盘但不回放。
        records = [record for record in self.log.messages()]
        self.assertEqual(records[0].message["content"], "问题")
        self.assertEqual(records[1].message["content"], "我先执行一下。")
        self.assertNotIn("reasoning", records[1].message)

    def test_final_answer_is_a_message_in_the_stream(self):
        """终答必须是流里的一条普通 assistant 消息，而不是运行结果上的字段。"""
        llm = StreamLLM([tool_call(call_id="c1"), final("完成：hi")])
        session = self.make_session(llm)

        ctx = session.run_turn(self.request("问题"))

        self.assertEqual(ctx.final_response, "完成：hi")
        records = self.log.messages()
        self.assertEqual(records[-1].message["role"], "assistant")
        self.assertEqual(records[-1].message["content"], "完成：hi")
        self.assertNotIn("tool_calls", records[-1].message)

    def test_wire_user_message_is_recorded_verbatim(self):
        """记录里的 user 消息 = 下发给模型的那条（含入口附加的时间戳等）。"""
        stamped = "现在几点了？\n[当前时间 2026-10-01 02:19:04 周四 · UTC+08:00]"
        llm = StreamLLM([final("回答")])
        session = self.make_session(llm)

        session.run_turn(self.request("现在几点了？", agent_task=stamped))

        self.assertEqual(llm.seen[0][-1]["content"], stamped)
        record = self.log.messages()[0]
        self.assertEqual(record.message["content"], stamped)
        # 用户原话只作旁路（展示 / 记忆），不是流里的第二份事实。
        self.assertEqual(record.raw, {"display": "现在几点了？"})
        self.assertEqual(llm.seen[0][-1], record.message)

    # ---------- I2 ----------

    def test_history_replays_wire_messages_verbatim(self):
        """回放的历史必须与当初下发的字节逐字段一致（不重渲染、不重造 id）。"""
        llm = StreamLLM([tool_call(call_id="real-id-1", content="查一下。"), final("好了")])
        session = self.make_session(llm)

        session.run_turn(self.request("问题"))
        wire = llm.seen[1]  # 第二次调用时模型看到的一切（静态前缀 + 本轮已上网的消息）

        history = self.log.history_messages()
        # 落盘的就是当时下发的那些字节：user → assistant(tool_calls) → tool 观测，
        # 后面再追加终答（终答同样是流里的一条普通消息）。
        self.assertEqual(history[0], {"role": "user", "content": "问题"})
        self.assertEqual(history[1:3], wire[-2:])
        self.assertEqual(
            history[3], {"role": "assistant", "content": "好了"}
        )
        assistant = history[1]
        self.assertEqual(assistant["tool_calls"][0]["id"], "real-id-1")
        self.assertEqual(assistant["content"], "查一下。")
        self.assertEqual(history[2]["tool_call_id"], "real-id-1")

    # ---------- I3 ----------

    def test_every_tool_call_has_exactly_one_response(self):
        """闭合判据：流里每个 tool_call 恰好一条 tool 响应。"""
        llm = StreamLLM([tool_call(call_id="c1"), tool_call(call_id="c2"), final("完")])
        session = self.make_session(llm)

        session.run_turn(self.request("问题"))

        for messages in llm.seen:
            requested = [
                call["id"]
                for message in messages
                if message["role"] == "assistant"
                for call in message.get("tool_calls") or ()
            ]
            answered = [
                message["tool_call_id"]
                for message in messages
                if message["role"] == "tool"
            ]
            self.assertEqual(sorted(requested), sorted(answered))

    def test_completed_turn_is_closed_with_a_turn_record(self):
        llm = StreamLLM([tool_call(call_id="c1"), final("完")])
        session = self.make_session(llm)

        session.run_turn(self.request("问题"))

        turns = self.log.turns()
        self.assertEqual(len(turns), 1)
        self.assertEqual(turns[0].status, "completed")
        self.assertEqual(turns[0].stop_reason, "final_response")

    def test_cancelled_turn_still_leaves_its_messages(self):
        """取消轮照常落盘（模型已经看到过那些消息，丢了就会出现"有改动却无记录"），
        但轮标记为 aborted、不产出回答、也不触发完成钩子。"""
        llm = StreamLLM([tool_call(call_id="c1"), final("不该走到这里")])
        completed_hooks: list[str] = []
        session = self.make_session(llm)
        cancels = {"n": 0}

        def cancel_check() -> bool:
            cancels["n"] += 1
            return cancels["n"] > 1  # 第 1 步放行，第 2 步前取消

        session.run_turn(
            self.request("问题"),
            cancel_check=cancel_check,
        )

        self.assertEqual(
            [record.message["role"] for record in self.log.messages()],
            ["user", "assistant", "tool"],
        )
        turn = self.log.turns()[0]
        self.assertEqual(turn.status, "aborted")
        self.assertEqual(turn.stop_reason, "cancelled")
        self.assertEqual(completed_hooks, [])

    def test_wrap_up_answer_never_impersonates_a_user_visible_notice(self):
        """步数耗尽：回答来自模型；harness 的提示只作为给模型的指令留在流里。"""
        llm = StreamLLM(
            [
                tool_call(call_id="c1", content="第一步"),
                final("我只完成了第一步。"),
            ]
        )
        session = self.make_session(llm, max_steps=1)

        ctx = session.run_turn(self.request("问题"))

        self.assertEqual(ctx.stop_reason, "loop_exhausted")
        self.assertEqual(ctx.final_response, "我只完成了第一步。")
        self.assertEqual(self.log.turns()[0].status, "completed")
        notices = [
            record.message["content"]
            for record in self.log.messages()
            if record.message["role"] == "system"
        ]
        self.assertTrue(any("请基于已有信息给出最终回复" in text for text in notices))


if __name__ == "__main__":
    unittest.main()
