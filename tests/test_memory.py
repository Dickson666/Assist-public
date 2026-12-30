import json
import unittest

from memory import ConversationMemory
from memory.consolidation import parse_consolidation_response
from tests.helpers import SequenceLLM


class MemoryConsolidationTest(unittest.TestCase):
    def test_parse_consolidation_response_extracts_active_constraints(self):
        result = parse_consolidation_response(
            json.dumps(
                {
                    "conversation_summary": "摘要",
                    "active_constraints": [
                        "不要修改 config.json",
                        "只读取文件，不要写入",
                    ],
                    "important_memory_candidates": [],
                },
                ensure_ascii=False,
            )
        )

        self.assertEqual(
            result.active_constraints,
            ["不要修改 config.json", "只读取文件，不要写入"],
        )

    def test_conversation_memory_compacts_and_keeps_active_constraints(self):
        memory = ConversationMemory(max_recent_messages=2)
        memory.recent_messages = [
            {"role": "user", "content": "old user 1"},
            {"role": "assistant", "content": "old assistant 1"},
            {"role": "user", "content": "old user 2"},
            {"role": "assistant", "content": "old assistant 2"},
            {"role": "user", "content": "recent user"},
            {"role": "assistant", "content": "recent assistant"},
        ]

        llm = SequenceLLM(
            [
                json.dumps(
                    {
                        "conversation_summary": "此前的对话摘要",
                        "active_constraints": ["不要修改 config.json"],
                        "important_memory_candidates": [],
                    },
                    ensure_ascii=False,
                )
            ]
        )

        candidates = memory.compact(llm, "consolidation prompt")

        self.assertEqual(candidates, [])
        self.assertEqual(memory.conversation_summary, "此前的对话摘要")
        self.assertEqual(memory.active_constraints, ["不要修改 config.json"])
        self.assertEqual(len(memory.recent_messages), 2)

    def test_forget_last_exchange_removes_most_recent_pair(self):
        memory = ConversationMemory()
        memory.recent_messages = [
            {"role": "user", "content": "first"},
            {"role": "assistant", "content": "first answer"},
            {"role": "user", "content": "second"},
            {"role": "assistant", "content": "second answer"},
        ]

        memory.forget_last_exchange()

        self.assertEqual(
            memory.recent_messages,
            [
                {"role": "user", "content": "first"},
                {"role": "assistant", "content": "first answer"},
            ],
        )


if __name__ == "__main__":
    unittest.main()
