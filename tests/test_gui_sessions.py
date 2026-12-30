import unittest

from webapp.backend.app.sessions import ConversationStore


class ConversationStoreTest(unittest.TestCase):
    def setUp(self) -> None:
        self.store = ConversationStore(state_path=None)

    def test_remove_last_exchange_removes_trailing_assistant_and_matching_user(self):
        conversation_id = "conversation"
        self.store.add_message(conversation_id, "user", "你好")
        self.store.add_message(conversation_id, "assistant", "你好，有什么可以帮你？")

        self.store.remove_last_exchange(conversation_id, "你好")

        self.assertEqual(self.store.messages(conversation_id), [])

    def test_remove_last_exchange_keeps_unmatched_user(self):
        conversation_id = "conversation"
        self.store.add_message(conversation_id, "user", "上一轮问题")
        self.store.add_message(conversation_id, "assistant", "上一轮回答")

        self.store.remove_last_exchange(conversation_id, "新问题")

        self.assertEqual(
            [
                {"role": item["role"], "content": item["content"]}
                for item in self.store.messages(conversation_id)
            ],
            [
                {"role": "user", "content": "上一轮问题"},
                {"role": "assistant", "content": "上一轮回答"},
            ],
        )


if __name__ == "__main__":
    unittest.main()
