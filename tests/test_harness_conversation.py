"""会话记录（消息流）测试。

覆盖记录层的**记录语义**（翻译层另见 `test_harness_translation.py`）：

- 消息流 schema v3：一条消息一行、wire 原样、旁路原文只审计；
- 轮标记（`turn`）表达闭合与"有没有产出终答"；
- v2 迁移：旧的"一轮一条记录（user + assistant + tools）"在解析时就地展开为消息，
  且与 v2 翻译层渲染逐字一致（老会话继续可读，历史文件不改写）；
- 压缩（按 message seq）与撤回标记：只追加、原文保留、幂等；
- `retract_last_turn`（重新生成）：从整份重写改为追加撤回标记；
- 分叉：切片到新会话文件，父文件字节不变；
- `history_messages()`：逐字节回放、不做窗口裁剪。
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from harness.conversation import (
    ROOT_BRANCH,
    RECORD_TYPE_MESSAGE,
    STORAGE_VERSION,
    TURN_STATUS_ABORTED,
    ConversationLog,
    MessageRecord,
    TurnRecord,
    parse_records,
    safe_session_id,
)


def user(text: str) -> dict:
    return {"role": "user", "content": text}


def assistant(text: str) -> dict:
    return {"role": "assistant", "content": text}


def tool_call_message(call_id: str, text: str = "我先看一下。") -> dict:
    return {
        "role": "assistant",
        "content": text,
        "tool_calls": [
            {
                "id": call_id,
                "type": "function",
                "function": {"name": "file_read", "arguments": '{"path":"a.py"}'},
            }
        ],
    }


def tool_result(call_id: str, content: str, status: str = "success") -> dict:
    return {
        "role": "tool",
        "tool_call_id": call_id,
        "content": content,
        "status": status,
    }


class LogTestBase(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.root = Path(self.tmpdir.name)

    def tearDown(self) -> None:
        self.tmpdir.cleanup()

    def make_log(self, session_id: str = "s1") -> ConversationLog:
        return ConversationLog(directory=self.root, session_id=session_id)

    def lines(self, log: ConversationLog) -> list[dict]:
        return [
            json.loads(line)
            for line in log.path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]


class MessageStreamTest(LogTestBase):
    def test_messages_are_stored_verbatim_with_seq_turn_and_branch(self):
        log = self.make_log()
        messages = [
            user("问题"),
            tool_call_message("call-1"),
            tool_result("call-1", "内容"),
        ]

        records = log.append_messages(messages, turn=1)

        self.assertEqual([record.seq for record in records], [1, 2, 3])
        stored = log.messages()
        self.assertEqual(len(stored), 3)
        for original, record in zip(messages, stored):
            # 逐字节：键序、嵌套结构、tool_call id 都原样（回放靠的就是这一点）。
            self.assertEqual(
                json.dumps(record.message, ensure_ascii=False),
                json.dumps(original, ensure_ascii=False),
            )
            self.assertEqual(record.turn, 1)
            self.assertEqual(record.branch, ROOT_BRANCH)
            self.assertEqual(record.session_id, "s1")
        self.assertEqual(
            [item["type"] for item in self.lines(log)], [RECORD_TYPE_MESSAGE] * 3
        )

    def test_raw_sidecar_is_stored_and_never_replayed(self):
        log = self.make_log()

        log.append_messages(
            [tool_result("call-1", "截断后的内容")],
            turn=1,
            raws=[{"content": "完整内容" * 100}],
        )

        record = log.messages()[0]
        self.assertEqual(record.raw, {"content": "完整内容" * 100})
        # 回放只吐 wire 原样，旁路不进去。
        self.assertEqual(
            log.history_messages(), [tool_result("call-1", "截断后的内容")]
        )

    def test_turn_record_closes_the_turn(self):
        log = self.make_log()
        log.append_messages([user("u"), assistant("a")], turn=1)

        record = log.append_turn(
            turn=1, status="completed", stop_reason="final_response", trace_id="t1"
        )

        self.assertIsNotNone(record)
        self.assertEqual(record.status, "completed")
        self.assertTrue(record.completed)
        self.assertEqual(record.stop_reason, "final_response")
        self.assertEqual(record.trace_id, "t1")
        self.assertEqual(log.next_turn(), 2)
        self.assertEqual(log.turn_count(), 1)

    def test_aborted_turn_is_recorded_as_such(self):
        log = self.make_log()
        log.append_messages([user("u"), tool_call_message("c1")], turn=1)

        log.append_turn(turn=1, status=TURN_STATUS_ABORTED, stop_reason="cancelled")

        turn = log.turns()[0]
        self.assertFalse(turn.completed)
        self.assertEqual(turn.stop_reason, "cancelled")

    def test_missing_file_reads_as_empty(self):
        self.assertEqual(self.make_log().records(), [])
        self.assertEqual(self.make_log().history_messages(), [])

    def test_disabled_log_is_noop(self):
        log = ConversationLog(directory=self.root, session_id="off", enabled=False)

        self.assertEqual(log.append_messages([user("u")], turn=1), [])
        self.assertIsNone(log.append_turn(turn=1))
        self.assertEqual(log.history_messages(), [])
        self.assertFalse(log.path.exists())

    def test_sessions_are_isolated_by_file(self):
        first = self.make_log("a")
        second = self.make_log("b")

        first.append_messages([user("给 a")], turn=1)
        second.append_messages([user("给 b")], turn=1)

        self.assertEqual([m["content"] for m in first.history_messages()], ["给 a"])
        self.assertEqual([m["content"] for m in second.history_messages()], ["给 b"])

    def test_session_mismatch_is_filtered_out(self):
        log = self.make_log("s1")
        log.append_messages([user("u1")], turn=1)
        # 手工把一条别会话的记录拼进同一文件：读回时必须被字段过滤挡住。
        with log.path.open("a", encoding="utf-8") as handle:
            handle.write(
                json.dumps(
                    {
                        "type": RECORD_TYPE_MESSAGE,
                        "seq": 99,
                        "session_id": "other",
                        "turn": 2,
                        "branch": ROOT_BRANCH,
                        "message": user("别人的"),
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

        self.assertEqual([m["content"] for m in log.history_messages()], ["u1"])

    def test_bad_lines_are_skipped(self):
        log = self.make_log()
        log.append_messages([user("good")], turn=1)
        with log.path.open("a", encoding="utf-8") as handle:
            handle.write("{ 坏行\n")
            handle.write(json.dumps({"type": "unknown", "seq": 5}) + "\n")
        log.append_messages([assistant("ok")], turn=1)

        self.assertEqual([m["content"] for m in log.history_messages()], ["good", "ok"])

    def test_next_seq_and_next_turn(self):
        log = self.make_log()
        self.assertEqual(log.next_seq(), 1)
        self.assertEqual(log.next_turn(), 1)

        log.append_messages([user("u"), assistant("a")], turn=1)
        log.append_turn(turn=1)

        # 2 条消息 + 1 条轮标记 = 3 个 seq。
        self.assertEqual(log.next_seq(), 4)
        self.assertEqual(log.next_turn(), 2)

    def test_clear_removes_file(self):
        log = self.make_log()
        log.append_messages([user("u")], turn=1)

        log.clear()

        self.assertFalse(log.path.exists())
        self.assertEqual(log.records(), [])

    def test_unsafe_session_id_is_sanitized(self):
        log = ConversationLog(directory=self.root, session_id="../../etc/passwd")

        # 分隔符一律替换：id 只会被当成**纯文件名**用，不会造成路径穿越。
        self.assertNotIn("/", log.session_id)
        self.assertNotIn("\\", log.session_id)
        self.assertEqual(log.path.parent, self.root)
        self.assertEqual(log.path.name, f"{log.session_id}.jsonl")
        self.assertEqual(safe_session_id("a/b\\c"), "a_b_c")
        self.assertEqual(safe_session_id(""), "default")


class LegacyMigrationTest(LogTestBase):
    """v2（一轮一条记录）在解析时就地展开为消息，历史文件不改写。"""

    def legacy_lines(self) -> str:
        return "\n".join(
            [
                json.dumps(
                    {
                        "type": "session",
                        "v": 2,
                        "session_id": "s1",
                        "created_at": "2026-09-11T10:00:00+00:00",
                    }
                ),
                json.dumps(
                    {
                        "type": "turn",
                        "seq": 1,
                        "ts": "t1",
                        "session_id": "s1",
                        "trace_id": "tr1",
                        "stop_reason": "final_response",
                        "tool_names": ["file_read"],
                        "user": "看看 a.py",
                        "assistant": "它是空的",
                        "tools": [
                            {
                                "tool_name": "file_read",
                                "arguments": '{"path":"a.py"}',
                                "content": "文件内容",
                                "status": "success",
                                "error": "",
                            }
                        ],
                    }
                ),
                json.dumps(
                    {
                        "type": "turn",
                        "seq": 2,
                        "session_id": "s1",
                        "user": "谢谢",
                        "assistant": "不客气",
                    }
                ),
            ]
        )

    def test_legacy_turn_expands_into_messages(self):
        records = parse_records(self.legacy_lines().splitlines())

        messages = [record for record in records if isinstance(record, MessageRecord)]
        turns = [record for record in records if isinstance(record, TurnRecord)]
        self.assertEqual(len(turns), 2)
        self.assertEqual(turns[0].trace_id, "tr1")
        # 第一轮：user + assistant(tool_calls) + tool；第二轮：user + assistant。
        self.assertEqual(
            [message.message["role"] for message in messages],
            ["user", "assistant", "tool", "user", "assistant"],
        )
        self.assertEqual(messages[1].message["tool_calls"][0]["id"], "call_1_0")
        self.assertEqual(messages[2].message["tool_call_id"], "call_1_0")
        self.assertEqual(messages[2].message["content"], "文件内容")
        self.assertEqual(messages[1].message["content"], "它是空的")

    def test_legacy_records_render_like_v2_translation(self):
        log = self.make_log()
        log.path.write_text(self.legacy_lines() + "\n", encoding="utf-8")

        self.assertEqual(
            log.history_messages(),
            [
                user("看看 a.py"),
                {
                    "role": "assistant",
                    "content": "它是空的",
                    "tool_calls": [
                        {
                            "id": "call_1_0",
                            "type": "function",
                            "function": {
                                "name": "file_read",
                                "arguments": '{"path":"a.py"}',
                            },
                        }
                    ],
                },
                {
                    "role": "tool",
                    "tool_call_id": "call_1_0",
                    "content": "文件内容",
                },
                user("谢谢"),
                assistant("不客气"),
            ],
        )

    def test_legacy_without_seq_is_filled_in_read_order(self):
        lines = [
            json.dumps({"type": "turn", "user": "u1", "assistant": "a1"}),
            json.dumps({"type": "turn", "user": "u2", "assistant": "a2"}),
        ]

        records = parse_records(lines)

        turn_seqs = [
            record.seq for record in records if isinstance(record, TurnRecord)
        ]
        message_seqs = [
            record.seq for record in records if isinstance(record, MessageRecord)
        ]
        self.assertEqual(message_seqs, [1, 2, 4, 5])
        self.assertEqual(turn_seqs, [3, 6])


class CompactionMarkerTest(LogTestBase):
    def setUp(self) -> None:
        super().setUp()
        self.log = self.make_log()
        for index in range(1, 4):
            self.log.append_messages(
                [user(f"u{index}"), assistant(f"a{index}")], turn=index
            )
            self.log.append_turn(turn=index)

    def test_append_compaction_adds_one_line_and_keeps_original_bytes(self):
        before = self.log.path.read_text(encoding="utf-8")

        marker = self.log.append_compaction(up_to_seq=2, summary="摘要", reason="auto")

        self.assertIsNotNone(marker)
        after = self.log.path.read_text(encoding="utf-8")
        self.assertTrue(after.startswith(before))
        self.assertEqual(len(self.log.messages()), 6)  # 原文不消失
        self.assertEqual(
            [m["content"] for m in self.log.history_messages()],
            ["更早的对话摘要：\n摘要", "u2", "a2", "u3", "a3"],
        )

    def test_append_compaction_is_idempotent(self):
        self.log.append_compaction(up_to_seq=2, summary="摘要1")

        self.assertIsNone(self.log.append_compaction(up_to_seq=2, summary="摘要2"))
        self.assertIsNone(self.log.append_compaction(up_to_seq=1, summary="摘要3"))
        self.assertIsNone(self.log.append_compaction(up_to_seq=3, summary=""))

    def test_compaction_state_takes_highest_frontier(self):
        self.log.append_compaction(up_to_seq=1, summary="早的摘要")
        self.log.append_compaction(up_to_seq=3, summary="晚的摘要")

        frontier, summary = self.log.compaction_state()

        self.assertEqual(frontier, 3)
        self.assertEqual(summary, "晚的摘要")

    def test_kept_tokens_follows_the_frontier(self):
        before = self.log.kept_tokens()

        self.log.append_compaction(up_to_seq=4, summary="摘要")

        self.assertLess(self.log.kept_tokens(), before)
        self.assertGreater(self.log.kept_tokens(), 0)


class RetractTest(LogTestBase):
    def test_append_retract_keeps_target_line_and_hides_message(self):
        log = self.make_log()
        log.append_messages([user("u1"), assistant("a1")], turn=1)
        log.append_turn(turn=1)

        log.append_retract(seqs=[2])

        self.assertEqual(len(log.messages()), 2)  # 记录层原文仍在
        self.assertEqual([m["content"] for m in log.history_messages()], ["u1"])

    def test_retract_last_turn_replaces_rewrite(self):
        log = self.make_log()
        log.append_messages([user("u1"), assistant("a1")], turn=1)
        log.append_turn(turn=1)
        log.append_messages([user("u2"), assistant("a2")], turn=2)
        log.append_turn(turn=2)

        self.assertTrue(log.retract_last_turn())

        self.assertEqual([m["content"] for m in log.history_messages()], ["u1", "a1"])
        # 记录层仍能读到被撤回的那一轮（可审计、可换摘要重放）。
        self.assertEqual(len(log.messages()), 4)
        self.assertEqual(log.next_turn(), 3)

    def test_retract_last_turn_on_empty_log(self):
        self.assertFalse(self.make_log().retract_last_turn())

    def test_retract_last_turn_keeps_markers(self):
        log = self.make_log()
        log.append_messages([user("u1"), assistant("a1")], turn=1)
        log.append_turn(turn=1)
        log.append_compaction(up_to_seq=1, summary="摘要")
        log.append_messages([user("u2"), assistant("a2")], turn=2)
        log.append_turn(turn=2)

        log.retract_last_turn()

        frontier, summary = log.compaction_state()
        self.assertEqual((frontier, summary), (1, "摘要"))


class ForkTest(LogTestBase):
    def setUp(self) -> None:
        super().setUp()
        self.parent = self.make_log("cli")
        for index in range(1, 4):
            self.parent.append_messages(
                [user(f"u{index}"), assistant(f"a{index}")], turn=index
            )
            self.parent.append_turn(turn=index)

    def test_forked_history_matches_parent_at_seq(self):
        history_at_two = self.parent.history_messages()[:4]
        boundary = self.parent.turn_end_seq(2)

        child = self.parent.fork(at_seq=boundary, new_session_id="cli-fork-4")

        self.assertEqual(child.history_messages(), history_at_two)

    def test_turn_end_seq_points_at_inter_turn_boundary(self):
        """分叉点必须落在**轮间位置**：第 N 轮最后一条消息的 seq。"""
        self.assertEqual(self.parent.turn_end_seq(1), 2)
        self.assertEqual(self.parent.turn_end_seq(3), 8)
        self.assertEqual(self.parent.turn_end_seq(9), 8)  # 超过末轮时取末尾

    def test_fork_does_not_touch_parent_file(self):
        before = self.parent.path.read_text(encoding="utf-8")

        self.parent.fork(at_seq=2, new_session_id="cli-fork-2")

        self.assertEqual(self.parent.path.read_text(encoding="utf-8"), before)

    def test_fork_keeps_only_markers_at_or_before_seq(self):
        self.parent.append_compaction(up_to_seq=2, summary="早的摘要")
        self.parent.append_compaction(up_to_seq=6, summary="晚的摘要")

        child = self.parent.fork(
            at_seq=self.parent.turn_end_seq(2), new_session_id="cli-fork-4"
        )

        frontier, summary = child.compaction_state()
        self.assertEqual(frontier, 2)
        self.assertEqual(summary, "早的摘要")
        self.assertEqual(child.turns()[0].session_id, "cli-fork-4")

    def test_forked_session_appends_independently(self):
        child = self.parent.fork(at_seq=2, new_session_id="cli-fork-2")
        child.append_messages([user("新分支问题"), assistant("新分支回复")], turn=2)
        child.append_turn(turn=2)

        self.assertEqual(
            [m["content"] for m in child.history_messages()],
            ["u1", "a1", "新分支问题", "新分支回复"],
        )
        self.assertNotIn(
            "新分支问题", [m["content"] for m in self.parent.history_messages()]
        )
        self.assertEqual(child.next_turn(), 3)


class HistoryTest(LogTestBase):
    def test_history_is_not_windowed(self):
        log = self.make_log()
        for index in range(40):
            log.append_messages(
                [user(f"u{index}"), assistant(f"a{index}")], turn=index + 1
            )

        self.assertEqual(len(log.history_messages()), 80)

    def test_schema_version_is_written_in_header(self):
        log = self.make_log()
        header = {
            "type": "session",
            "v": STORAGE_VERSION,
            "session_id": "s1",
            "created_at": "now",
            "parent": None,
        }
        log.path.write_text(json.dumps(header) + "\n", encoding="utf-8")
        log.append_messages([user("u")], turn=1)

        records = log.records()
        self.assertEqual(records[0].v, STORAGE_VERSION)

if __name__ == "__main__":
    unittest.main()
