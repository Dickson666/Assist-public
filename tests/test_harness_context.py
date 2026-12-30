"""harness 阶段 2 验收测试（内部重构记录）。

覆盖：
- HarnessContext 两区域：追加/整段替换后 stable_prefix 字节不变；
- 三种合法操作：append / replace_tail_after（锚点，不回改锚点前字节）/
  snapshot+restore（纯数据快照，无开放引用，JSON 可往返）；
- 用 fake LLM 跑 5 步循环，比较第 1 步与后续请求前缀一致。
"""

import copy
import json
import unittest

from harness import (
    HarnessContext,
    HarnessContextSnapshot,
    assistant_message,
    system_message,
    tool_observation_message,
    user_message,
)
from harness.protocol import ToolObservation

PREFIX = [
    system_message("你是编码助手，遵守安全边界。"),
    system_message('工具 schema：{"tool_name": "file_read"}'),
    user_message("任务：修复 example.py 中的测试"),
]


class RecordingLLM:
    """记录每次收到的请求，并返回简单文本回复。"""

    def __init__(self) -> None:
        self.requests: list[list[dict]] = []

    def chat(self, messages: list[dict]) -> str:
        self.requests.append(copy.deepcopy(list(messages)))
        return f"步骤 {len(self.requests)} 的回复"


class HarnessContextTest(unittest.TestCase):
    def test_initial_messages_equals_prefix(self):
        context = HarnessContext(stable_prefix=PREFIX)

        self.assertEqual(context.messages(), PREFIX)
        self.assertEqual(context.tail_start, len(PREFIX))
        self.assertEqual(len(context), len(PREFIX))
        self.assertEqual(context.ephemeral_tail, [])

    def test_append_keeps_stable_prefix_bytes(self):
        context = HarnessContext(stable_prefix=PREFIX)
        original_digest = context.prefix_digest()
        original_bytes = context.prefix_bytes()

        for step in range(5):
            context.append(assistant_message(f"第 {step} 步"))
            context.append(
                tool_observation_message(
                    tool_call_id=f"call_{step}",
                    content=f"工具输出 {step}",
                )
            )
            self.assertEqual(context.prefix_bytes(), original_bytes)
            self.assertEqual(context.prefix_digest(), original_digest)

        self.assertEqual(context.messages()[: len(PREFIX)], PREFIX)
        self.assertEqual(len(context), len(PREFIX) + 10)

    def test_append_accepts_wire_dicts_and_observations(self):
        context = HarnessContext(stable_prefix=PREFIX)
        context.append(user_message("补充问题"))
        context.append(system_message("注意：先跑测试"))
        context.append({"role": "assistant", "content": "我先读取文件"})
        context.append(
            ToolObservation(
                tool_call_id="call_proto_1",
                tool_name="file_read",
                content="file content",
            )
        )

        messages = context.messages()
        roles = [message.get("role") for message in messages[len(PREFIX):]]
        self.assertEqual(
            roles,
            ["user", "system", "assistant", "tool"],
        )
        self.assertEqual(
            messages[-1]["tool_call_id"],
            "call_proto_1",
        )
        self.assertEqual(context.prefix_digest(), HarnessContext(stable_prefix=PREFIX).prefix_digest())

    def test_replace_tail_after_keeps_anchor_bytes_and_prefix(self):
        context = HarnessContext(stable_prefix=PREFIX)
        for index in range(4):
            context.append(user_message(f"轮次 {index}"))
        prefix_digest = context.prefix_digest()

        # tail_start + 1：保留第一轮 user 消息，替换其后全部。
        anchor = context.tail_start + 1
        context.replace_tail_after(anchor, [user_message("替换后的新内容")])

        messages = context.messages()
        tail = context.ephemeral_tail
        self.assertEqual(len(tail), 2)
        self.assertEqual(tail[0]["content"], "轮次 0")
        self.assertEqual(tail[1]["content"], "替换后的新内容")
        self.assertEqual(context.prefix_digest(), prefix_digest)
        # 锚点之前（含被保留的第一轮消息）字节未变。
        self.assertEqual(messages[:anchor], [*PREFIX, user_message("轮次 0")])

    def test_replace_tail_after_rejects_anchor_inside_prefix(self):
        context = HarnessContext(stable_prefix=PREFIX)
        with self.assertRaises(ValueError):
            context.replace_tail_after(1, [user_message("非法")])
        with self.assertRaises(ValueError):
            context.replace_tail_after(len(context) + 10, [user_message("越界")])

    def test_named_anchor_and_stale_anchor_dropped(self):
        context = HarnessContext(stable_prefix=PREFIX)
        context.register_anchor("step1_end")
        context.append(user_message("轮次 1"))
        context.register_anchor("step2_end")

        context.replace_tail_after("step2_end", [user_message("轮次 2 修正")])
        self.assertEqual(context.ephemeral_tail[-1]["content"], "轮次 2 修正")
        # step2_end 落在被替换区域起点，已失效；step1_end 仍可用。
        with self.assertRaises(KeyError):
            context.resolve_anchor("step2_end")
        self.assertEqual(context.resolve_anchor("step1_end"), len(PREFIX))

    def test_snapshot_restore_matches_checkpoint(self):
        context = HarnessContext(stable_prefix=PREFIX)
        context.append(assistant_message("调用 file_read"))
        context.append(tool_observation_message("call_1", "内容 A"))
        context.register_anchor("checkpoint")

        snapshot = context.snapshot()
        checkpoint_messages = context.messages()
        checkpoint_digest = context.prefix_digest()

        # 快照之后继续大幅改动。
        for index in range(3):
            context.append(user_message(f"轮次 {index}"))
        context.replace_tail_after(
            context.tail_start,
            [user_message("被压缩或重排的内容")],
        )

        context.restore(snapshot)
        self.assertEqual(context.messages(), checkpoint_messages)
        self.assertEqual(context.prefix_digest(), checkpoint_digest)
        self.assertEqual(
            context.resolve_anchor("checkpoint"),
            len(checkpoint_messages),
        )

    def test_snapshot_is_detached_pure_data_and_json_round_trip(self):
        context = HarnessContext(stable_prefix=PREFIX)
        context.append(tool_observation_message("call_1", "内容 B"))
        snapshot = context.snapshot()
        frozen = context.messages()

        context.append(user_message("不应影响快照"))
        self.assertEqual(snapshot.ephemeral_tail, tuple(frozen[len(PREFIX):]))
        self.assertEqual(list(snapshot.ephemeral_tail), frozen[len(PREFIX):])

        # JSON 往返保持纯数据。
        payload = snapshot.to_dict()
        json.dumps(payload, ensure_ascii=False)
        self.assertEqual(
            HarnessContextSnapshot.from_dict(payload),
            snapshot,
        )
        # 从快照重建的上下文与断点一致。
        rebuilt = HarnessContext.from_snapshot(snapshot)
        self.assertEqual(rebuilt.messages(), frozen)

    def test_context_views_do_not_expose_internal_references(self):
        context = HarnessContext(stable_prefix=PREFIX)
        context.append(user_message("原始内容"))
        leaked = context.messages()
        leaked[-1]["content"] = "被外部改写"
        self.assertEqual(context.ephemeral_tail[-1]["content"], "原始内容")

class FiveStepLoopPrefixTest(unittest.TestCase):
    def test_first_and_later_requests_share_stable_prefix(self):
        context = HarnessContext(stable_prefix=PREFIX)
        llm = RecordingLLM()
        initial_digest = context.prefix_digest()

        for step in range(5):
            # 每次请求都以当前完整上下文发给 fake LLM。
            response = llm.chat(context.messages())
            context.append(assistant_message(response))
            context.append(
                tool_observation_message(
                    tool_call_id=f"call_{step}",
                    content=f"输出 {step}",
                )
            )
            # stable_prefix（system/safety/tool schema/user 任务）字节全程不变。
            self.assertEqual(context.prefix_digest(), initial_digest)

        # 共发出 5 次请求；第 1 次请求本身就是后续请求的字节前缀。
        first_request = llm.requests[0]
        for request in llm.requests[1:]:
            self.assertEqual(request[: len(first_request)], first_request)
            self.assertEqual(
                request[: len(PREFIX)],
                PREFIX,
            )


if __name__ == "__main__":
    unittest.main()
