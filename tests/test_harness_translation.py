"""harness 记录翻译层（harness/translation.py）单元测试：P1–P8。

- P1 纯函数（同输入同输出）；
- P2 旧格式等价（v2 的"一轮一条记录"展开后渲染与 v2 逐字节相同）；
- P3 压缩只跳过、不删除（记录层原文仍在）；
- P4 多标记取最大前沿；
- P5 撤回只影响被点名的消息；
- P6 摘要固定放历史最前，且可关闭；
- P7 无窗口（kept 全量进历史）；
- P8 前缀缓存友好（未发生新标记时，输出是下一轮输出的字节前缀）。

另加两条本层硬规则的回归：**不重写**（回放逐字节原样、tool_call_id 不重造）与
**不截断**（工具输出按记录里的字节原样进 prompt）。
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from cost.estimator import estimate_text_tokens
from harness.conversation import (
    DEFAULT_SUMMARY_PREFIX,
    ROOT_BRANCH,
    CompactionMarker,
    ConversationLog,
    MessageRecord,
    RetractMarker,
    SessionHeader,
    parse_records,
)
from harness.translation import (
    effective_frontier,
    effective_summary,
    kept_tokens,
    select_messages,
)


def message(seq: int, *, role: str = "user", content: str = "", **extra) -> MessageRecord:
    payload = {"role": role, "content": content or f"{role}{seq}"}
    payload.update(extra)
    return MessageRecord(seq=seq, message=payload, session_id="s1", branch=ROOT_BRANCH)


def pair(seq: int) -> list[MessageRecord]:
    """一条 user + 一条 assistant（seq 与 seq+1）。"""
    return [
        message(seq, role="user", content=f"用户{seq}"),
        message(seq + 1, role="assistant", content=f"回复{seq}"),
    ]


def contents(messages: list[dict]) -> list[str]:
    return [str(item.get("content") or "") for item in messages]


def render(records) -> list[dict]:
    return select_messages(records).messages


class PureFunctionTest(unittest.TestCase):
    def test_same_input_same_output(self):
        records = [*pair(1), *pair(3)]

        self.assertEqual(render(records), render(records))

    def test_records_are_not_mutated_and_messages_are_copies(self):
        records = [*pair(1)]

        result = select_messages(records)

        self.assertEqual(records[0].message["content"], "用户1")
        result.messages[0]["content"] = "被改了"
        self.assertEqual(records[0].message["content"], "用户1")


class FrontierTest(unittest.TestCase):
    def test_frontier_and_summary(self):
        records = [*pair(1), *pair(3), CompactionMarker(seq=5, up_to_seq=2, summary="摘要")]

        result = select_messages(records)

        self.assertEqual(result.frontier, 2)
        self.assertEqual(effective_summary(records), "摘要")
        self.assertEqual(
            contents(result.messages), [DEFAULT_SUMMARY_PREFIX + "摘要", "用户3", "回复3"]
        )

    def test_no_marker_means_no_frontier(self):
        records = [*pair(1)]

        self.assertEqual(effective_frontier(records), 0)
        self.assertEqual(effective_summary(records), "")
        self.assertEqual(contents(render(records)), ["用户1", "回复1"])

    def test_highest_frontier_wins_and_later_summary_wins_ties(self):
        records = [
            *pair(1),
            *pair(3),
            CompactionMarker(seq=5, up_to_seq=1, summary="早的摘要"),
            CompactionMarker(seq=6, up_to_seq=4, summary="晚的摘要"),
        ]

        self.assertEqual(effective_frontier(records), 4)
        self.assertEqual(effective_summary(records), "晚的摘要")

        tied = [*records, CompactionMarker(seq=7, up_to_seq=4, summary="更晚的摘要")]
        self.assertEqual(effective_summary(tied), "更晚的摘要")

    def test_compaction_skips_without_deleting(self):
        records = [*pair(1), *pair(3), CompactionMarker(seq=5, up_to_seq=2, summary="摘要")]

        result = select_messages(records)

        self.assertEqual(result.skipped_messages, 2)
        self.assertEqual(result.kept_messages, 2)
        # 记录层原文仍在（压缩只跳过、不删除）。
        self.assertEqual(len([r for r in records if isinstance(r, MessageRecord)]), 4)

    def test_summary_can_be_disabled(self):
        records = [*pair(1), CompactionMarker(seq=3, up_to_seq=2, summary="摘要")]

        result = select_messages(records, include_summary=False)

        self.assertEqual(result.messages, [])
        self.assertEqual(result.frontier, 2)


class RetractTest(unittest.TestCase):
    def test_retract_only_affects_named_messages(self):
        records = [
            *pair(1),
            *pair(3),
            RetractMarker(seq=5, seqs=(2,)),
        ]

        result = select_messages(records)

        self.assertEqual(contents(result.messages), ["用户1", "用户3", "回复3"])
        self.assertEqual(result.retracted_messages, 1)

    def test_retracted_union_and_frontier_interaction(self):
        records = [
            *pair(1),
            *pair(3),
            CompactionMarker(seq=5, up_to_seq=2, summary="摘要"),
            RetractMarker(seq=6, seqs=(1, 4)),
        ]

        result = select_messages(records)

        # seq<=2 已被前沿跳过；seq=4 被撤回；只剩「用户3」。
        self.assertEqual(contents(result.messages), [DEFAULT_SUMMARY_PREFIX + "摘要", "用户3"])
        self.assertEqual(result.skipped_messages, 2)
        self.assertEqual(result.retracted_messages, 1)


class VerbatimTest(unittest.TestCase):
    """本层不重写、不截断：回放的就是记录里的字节。"""

    def test_tool_call_ids_and_payload_are_replayed_verbatim(self):
        call = {
            "role": "assistant",
            "content": "我先看一下。",
            "tool_calls": [
                {
                    "id": "model-supplied-id",
                    "type": "function",
                    "function": {
                        "name": "file_read",
                        "arguments": '{"path":"a.py","start_line":10}',
                    },
                }
            ],
        }
        observation = {
            "role": "tool",
            "tool_call_id": "model-supplied-id",
            "content": "长内容" * 5000,
            "status": "success",
        }
        records = [message(1), MessageRecord(seq=2, message=call), MessageRecord(seq=3, message=observation)]

        rendered = render(records)

        self.assertEqual(rendered[1], call)
        self.assertEqual(rendered[2], observation)
        self.assertEqual(len(rendered[2]["content"]), 15000)  # 不截断

    def test_no_window_even_with_many_messages(self):
        records = []
        for index in range(1, 60):
            records.extend(pair(index * 2))

        self.assertEqual(len(render(records)), 118)


class KeptTokensTest(unittest.TestCase):
    def test_counts_tool_arguments_as_well(self):
        arguments = json.dumps({"path": "a.py", "content": "x" * 5000})
        call = {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "c1",
                    "type": "function",
                    "function": {"name": "file_write", "arguments": arguments},
                }
            ],
        }
        records = [message(1), MessageRecord(seq=2, message=call)]

        total = kept_tokens(records)

        self.assertGreaterEqual(total, estimate_text_tokens(arguments))

    def test_follows_frontier(self):
        records = [*pair(2), *pair(4)]
        before = kept_tokens(records)

        with_marker = [*records, CompactionMarker(seq=5, up_to_seq=3, summary="摘要")]

        self.assertLess(kept_tokens(with_marker), before)


class PrefixCacheTest(unittest.TestCase):
    def test_output_is_byte_prefix_of_next_round_output(self):
        records = [*pair(1)]
        first = render(records)

        records.extend(pair(3))
        second = render(records)

        self.assertEqual(second[: len(first)], first)
        self.assertEqual(len(second), len(first) + 2)

    def test_new_compaction_marker_invalidates_once_then_stabilises(self):
        records = [*pair(2), *pair(4)]
        before = render(records)

        compacted = render([*records, CompactionMarker(seq=5, up_to_seq=3, summary="摘要")])
        self.assertNotEqual(compacted[: len(before)], before)

        extended = [*records, CompactionMarker(seq=5, up_to_seq=3, summary="摘要"), *pair(6)]
        after = render(extended)
        self.assertEqual(after[: len(compacted)], compacted)


class LegacyEquivalenceTest(unittest.TestCase):
    """P2：v2 的"一轮一条记录"展开后渲染与 v2 翻译层逐字节相同。"""

    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.log = ConversationLog(
            directory=Path(self.tmpdir.name), session_id="s1"
        )

    def tearDown(self) -> None:
        self.tmpdir.cleanup()

    def test_legacy_line_without_tools_renders_user_and_assistant(self):
        self.log.path.write_text(
            json.dumps({"type": "turn", "seq": 1, "session_id": "s1", "user": "u", "assistant": "a"})
            + "\n",
            encoding="utf-8",
        )

        self.assertEqual(
            self.log.history_messages(),
            [{"role": "user", "content": "u"}, {"role": "assistant", "content": "a"}],
        )

    def test_legacy_record_without_tools_or_assistant_is_skipped(self):
        records = parse_records(
            [json.dumps({"type": "turn", "seq": 1, "session_id": "s1"})]
        )

        # 既无 user/assistant 也无 tools 的轮：不产生任何消息。
        self.assertEqual(
            [record for record in records if isinstance(record, MessageRecord)], []
        )

    def test_legacy_markers_still_apply(self):
        lines = [
            json.dumps({"type": "turn", "seq": 1, "session_id": "s1", "user": "u1", "assistant": "a1"}),
            json.dumps(
                {
                    "type": "compact",
                    "seq": 2,
                    "up_to_seq": 1,
                    "summary": "早的摘要",
                    "reason": "auto",
                }
            ),
            json.dumps({"type": "turn", "seq": 3, "session_id": "s1", "user": "u2", "assistant": "a2"}),
        ]
        self.log.path.write_text("\n".join(lines) + "\n", encoding="utf-8")

        # v2 的前沿是按轮序号写的；迁移后消息沿用旧轮序号，因此语义不变。
        self.assertEqual(
            self.log.history_messages(),
            [
                {"role": "system", "content": DEFAULT_SUMMARY_PREFIX + "早的摘要"},
                {"role": "user", "content": "u2"},
                {"role": "assistant", "content": "a2"},
            ],
        )

    def test_branches_are_selected_by_label(self):
        records = [
            *pair(1),
            MessageRecord(seq=3, message={"role": "user", "content": "分支问题"}, branch="b1"),
        ]

        self.assertEqual(
            contents(select_messages(records, branch="b1").messages),
            ["分支问题"],
        )
        self.assertEqual(
            contents(select_messages(records).messages), ["用户1", "回复1"]
        )

    def test_session_header_is_not_a_message(self):
        records = parse_records(
            [
                json.dumps(
                    {
                        "type": "session",
                        "v": 3,
                        "session_id": "s1",
                        "created_at": "now",
                        "parent": None,
                    }
                )
            ]
        )

        self.assertTrue(isinstance(records[0], SessionHeader))
        self.assertEqual(select_messages(records).messages, [])


if __name__ == "__main__":
    unittest.main()
