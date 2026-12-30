import unittest

from persona import PersonaProfile
from prompt import PromptBudget, PromptBuildInput, PromptContextBuilder


class PromptContextBuilderTest(unittest.TestCase):
    def test_builds_sections_in_expected_order(self):
        profile = PersonaProfile("base persona", "safety")
        result = PromptContextBuilder().build(
            PromptBuildInput(
                persona_profile=profile,
                system_prompt="system",
                user_message="current",
                important_memory_context="important",
                conversation_summary="summary",
                active_constraints=["不要修改 config.json"],
                recent_messages=[
                    {"role": "user", "content": "old user"},
                    {"role": "assistant", "content": "old assistant"},
                ],
            )
        )

        self.assertEqual(
            [section.name for section in result.sections],
            [
                "system_prompt",
                "safety_boundary",
                "persona",
                "important_memory",
                "conversation_summary",
                "active_constraints",
                "recent_message_0",
                "recent_message_1",
                "current_user_message",
            ],
        )
        self.assertEqual(result.messages[-1], {"role": "user", "content": "current"})
        self.assertIn("summary", result.messages[4]["content"])

    def test_injects_tool_schema_as_prompt_section(self):
        profile = PersonaProfile("base persona", "safety")
        result = PromptContextBuilder().build(
            PromptBuildInput(
                persona_profile=profile,
                system_prompt="system",
                user_message="current",
                tool_use_prompt="tool protocol",
                selected_tool_specs=[
                    {
                        "name": "echo",
                        "description": "Echo text.",
                        "parameters": {"type": "object"},
                    }
                ],
            )
        )

        self.assertEqual(result.sections[-1].name, "tool_schema")
        self.assertEqual(result.messages[-1]["role"], "system")
        self.assertIn("tool protocol", result.messages[-1]["content"])
        self.assertIn('"name": "echo"', result.messages[-1]["content"])

    def test_tool_call_mode_injects_persona_before_tools_and_keeps_only_hard_memory(self):
        profile = PersonaProfile("base persona", "safety")
        profile.evolving_persona = "evolving persona"
        result = PromptContextBuilder().build(
            PromptBuildInput(
                persona_profile=profile,
                system_prompt="system",
                user_message="current",
                mode="tool_call",
                important_memory_context=(
                    "以下是用户明确保存或确认过的重要记忆。\n"
                    "\n"
                    "[hard_boundary]\n"
                    "- (a) 不要修改 config.json。\n"
                    "\n"
                    "[preference]\n"
                    "- (b) 简短回复。\n"
                ),
                conversation_summary="summary",
                active_constraints=["只读取文件，不要写入"],
                recent_messages=[
                    {"role": "user", "content": "old user"},
                    {"role": "assistant", "content": "old assistant"},
                ],
                tool_use_prompt="tool protocol",
                selected_tool_specs=[
                    {
                        "name": "echo",
                        "description": "Echo text.",
                        "parameters": {"type": "object"},
                    }
                ],
            )
        )
        section_names = [section.name for section in result.sections]
        joined = "\n".join(message["content"] for message in result.messages)

        # 人格段在 safety 之后、工具 schema 之前（2026-09 需求方决策）。
        self.assertEqual(
            section_names,
            [
                "system_prompt",
                "safety_boundary",
                "persona",
                "tool_schema",
                "hard_boundary_memory",
                "active_constraints",
                "current_user_message",
            ],
        )
        self.assertIn("base persona", joined)
        self.assertIn("evolving persona", joined)
        self.assertIn("不要修改 config.json", joined)
        self.assertIn("只读取文件", joined)
        self.assertNotIn("简短回复", joined)
        self.assertNotIn("summary", joined)
        self.assertNotIn("old user", joined)

    def test_voice_mode_is_byte_identical_to_tool_call(self):
        """voice 段序当前与 tool_call **逐字节一致**（唯一差异"不注入技能段"已随
        技能选择下线消失，2026-09）。

        voice 演进出专属段序（如更短的输出约束）时随规格同步改写本用例；在那之前，
        本用例的作用是"两个模式不许悄悄漂移"。
        """
        common = dict(
            persona_profile=PersonaProfile("base persona", "safety"),
            system_prompt="system",
            user_message="current",
            important_memory_context=(
                "以下是用户明确保存或确认过的重要记忆。\n"
                "\n"
                "[hard_boundary]\n"
                "- (a) 不要修改 config.json。\n"
            ),
            conversation_summary="summary",
            active_constraints=["只读取文件，不要写入"],
            tool_use_prompt="tool protocol",
            selected_tool_specs=[
                {
                    "name": "echo",
                    "description": "Echo text.",
                    "parameters": {"type": "object"},
                }
            ],
        )
        tool_call = PromptContextBuilder().build(
            PromptBuildInput(mode="tool_call", **common)
        )
        voice = PromptContextBuilder().build(PromptBuildInput(mode="voice", **common))

        tool_pairs = [(section.name, section.content) for section in tool_call.sections]
        voice_pairs = [(section.name, section.content) for section in voice.sections]
        self.assertEqual(voice_pairs, tool_pairs)
        joined_voice = "\n".join(m["content"] for m in voice.messages)
        self.assertIn("不要修改 config.json", joined_voice)
        # 技能段已整体下线：任何模式都不再有 selected_skills 段。
        self.assertNotIn("selected_skills", [name for name, _ in voice_pairs])

    def test_no_skill_section_in_any_mode(self):
        """回归守护：技能选择下线后，两个模式都不再产生技能段（2026-09）。"""
        for mode in ("tool_call", "voice", "full"):
            with self.subTest(mode=mode):
                result = PromptContextBuilder().build(
                    PromptBuildInput(
                        persona_profile=PersonaProfile("base persona", "safety"),
                        system_prompt="system",
                        user_message="current",
                        mode=mode,
                        conversation_summary="summary",
                        recent_messages=[{"role": "user", "content": "old user"}],
                        tool_use_prompt="tool protocol",
                        selected_tool_specs=[
                            {
                                "name": "echo",
                                "description": "Echo text.",
                                "parameters": {"type": "object"},
                            }
                        ],
                    )
                )
                section_names = [section.name for section in result.sections]
                self.assertNotIn("selected_skills", section_names)
                joined = "\n".join(m["content"] for m in result.messages)
                self.assertNotIn("以下技能说明适用于本轮任务", joined)

    def test_full_mode_ordering_is_stable(self):
        """full 模式的段序（技能段移除后的顺序）。"""
        profile = PersonaProfile("base persona", "safety")
        result = PromptContextBuilder().build(
            PromptBuildInput(
                persona_profile=profile,
                system_prompt="system",
                user_message="current",
                conversation_summary="summary",
                recent_messages=[{"role": "user", "content": "old user"}],
                tool_use_prompt="tool protocol",
                selected_tool_specs=[
                    {
                        "name": "echo",
                        "description": "Echo text.",
                        "parameters": {"type": "object"},
                    }
                ],
            )
        )
        section_names = [section.name for section in result.sections]

        self.assertLess(
            section_names.index("conversation_summary"),
            section_names.index("recent_message_0"),
        )
        self.assertEqual(section_names[-1], "tool_schema")

    def test_active_constraints_deduplicate_against_important_memory(self):
        profile = PersonaProfile("base persona", "safety")
        result = PromptContextBuilder().build(
            PromptBuildInput(
                persona_profile=profile,
                system_prompt="system",
                user_message="current",
                important_memory_context=(
                    "以下是用户明确保存或确认过的重要记忆。\n"
                    "[hard_boundary]\n"
                    "- (1) 不要修改 config.json。\n"
                ),
                active_constraints=[
                    "不要修改 config.json。",
                    "只读取文件，不要写入",
                ],
            )
        )

        section_names = [section.name for section in result.sections]
        self.assertIn("active_constraints", section_names)
        constraints_section = result.sections[section_names.index("active_constraints")]
        self.assertIn("只读取文件，不要写入", constraints_section.content)
        self.assertNotIn("不要修改 config.json", constraints_section.content)

    def test_budget_removes_optional_sections_first(self):
        profile = PersonaProfile("base persona", "safety")
        result = PromptContextBuilder().build(
            PromptBuildInput(
                persona_profile=profile,
                system_prompt="system",
                user_message="current",
                important_memory_context="important" * 100,
                conversation_summary="summary" * 100,
                recent_messages=[
                    {"role": "user", "content": "old user" * 100},
                    {"role": "assistant", "content": "old assistant" * 100},
                ],
                budget=PromptBudget(max_characters=80),
            )
        )

        section_names = [section.name for section in result.sections]
        self.assertEqual(
            section_names,
            [
                "system_prompt",
                "safety_boundary",
                "persona",
                "current_user_message",
            ],
        )


class PromptBudgetPrefixStabilityTest(unittest.TestCase):
    """WP4.2：预算裁剪只动动态区，静态前缀三段字节不变（不变量 3）。

    实测修正（与实施方案 4.2.3 的表述不同）：`_apply_budget` 是**整段移除消息**
    的，因此被裁掉 dynamic section 时，装配出的 messages 列表长度会变，整个
    `HarnessContext(stable_prefix=messages)` 的 digest 不可能与不设预算时相同。
    真正被锁住的不变量是：**静态头四段（system / safety / persona / tool schema）字节
    不变**（这才是缓存前缀命中的部分），以及同一预算下装配结果确定。
    """

    STATIC_HEAD = 4  # system_prompt / safety_boundary / persona / tool_schema

    def build(self, **overrides) -> list[dict]:
        profile = PersonaProfile("base persona", "safety")
        params = {
            "persona_profile": profile,
            "system_prompt": "system prompt " * 20,
            "user_message": "current",
            "mode": "tool_call",
            "important_memory_context": "[hard_boundary]\n不要改 config.json",
            "conversation_summary": "summary " * 100,
            "tool_use_prompt": "tool protocol",
            "selected_tool_specs": [
                {
                    "name": "echo",
                    "description": "Echo text.",
                    "parameters": {"type": "object"},
                }
            ],
            "recent_messages": [
                {"role": "user", "content": "old user " * 100},
            ],
        }
        params.update(overrides)
        return PromptContextBuilder().build(PromptBuildInput(**params)).messages

    def test_budget_keeps_static_head_byte_identical(self):
        from harness.context import HarnessContext

        without_budget = self.build()
        with_tiny_budget = self.build(budget=PromptBudget(max_characters=80))

        self.assertEqual(
            without_budget[: self.STATIC_HEAD],
            with_tiny_budget[: self.STATIC_HEAD],
        )
        self.assertEqual(
            HarnessContext(
                stable_prefix=without_budget[: self.STATIC_HEAD]
            ).prefix_digest(),
            HarnessContext(
                stable_prefix=with_tiny_budget[: self.STATIC_HEAD]
            ).prefix_digest(),
        )

    def test_budget_trim_is_deterministic(self):
        from harness.context import HarnessContext

        first = self.build(budget=PromptBudget(max_characters=80))
        second = self.build(budget=PromptBudget(max_characters=80))

        self.assertEqual(
            HarnessContext(stable_prefix=first).prefix_digest(),
            HarnessContext(stable_prefix=second).prefix_digest(),
        )

    def test_tiny_budget_drops_dynamic_sections_only(self):
        messages = self.build(budget=PromptBudget(max_characters=80))
        contents = [message["content"] for message in messages]

        self.assertIn("tool protocol", contents[self.STATIC_HEAD - 1])
        self.assertEqual(contents[-1], "current")
        self.assertFalse(
            any("summary " * 10 in content for content in contents),
            msg="conversation_summary 应被预算裁掉",
        )
        # 技能段已下线（2026-09）：任何模式都不再产生它，因此这里不该出现技能正文。
        self.assertFalse(
            any("已启用技能" in content for content in contents),
            msg="技能段已下线，prompt 里不应出现技能内容",
        )


class PromptConversationHistoryPositionTest(unittest.TestCase):
    """会话历史（harness.conversation）不进 prompt/builder——它由 HarnessSession
    注入到装配结果里（见 harness/context.py:insert_history_before_current_turn）。

    这里只锁住"builder 不因历史而改变"这一分工：同样的输入必须产出同样的
    section 序列，历史上线不会让产品装配层产生第二份历史。
    """

    def build(self) -> list[dict]:
        return PromptContextBuilder().build(
            PromptBuildInput(
                persona_profile=PersonaProfile("base persona", "safety"),
                system_prompt="system",
                user_message="current",
                mode="tool_call",
                tool_use_prompt="tool protocol",
                selected_tool_specs=[
                    {
                        "name": "echo",
                        "description": "Echo text.",
                        "parameters": {"type": "object"},
                    }
                ],
                recent_messages=[
                    {"role": "user", "content": "历史用户"},
                    {"role": "assistant", "content": "历史回复"},
                ],
            )
        ).messages

    def test_builder_does_not_render_recent_messages_in_tool_call_mode(self):
        messages = self.build()

        joined = "\n".join(message["content"] for message in messages)
        self.assertNotIn("历史用户", joined)
        self.assertNotIn("历史回复", joined)
        self.assertEqual(messages[-1]["role"], "user")
        self.assertEqual(messages[-1]["content"], "current")

    def test_static_head_is_untouched(self):
        from harness.context import HarnessContext

        head = HarnessContext(stable_prefix=self.build()[:4])

        self.assertEqual(
            [section["role"] for section in head.messages()],
            ["system", "system", "system", "system"],
        )


if __name__ == "__main__":
    unittest.main()
