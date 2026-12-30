"""阶段 7 前缀工程验收测试：PrefixProfile 快照 + 工具 schema 序列化冻结。

覆盖：
- freeze_tool_specs：按 name 排序、键序无关、深拷贝隔离；
- PrefixProfile.prefix_bytes：同输入字节稳定、跨构造顺序稳定、不受外部修改影响；
- PromptContextBuilder.build_tool_schema_section：schema 序列化键序无关
  （sort_keys 生效，支撑缓存前缀命中）。
"""

import unittest

from prompt.builder import PromptContextBuilder
from prompt.profile import PrefixProfile, freeze_tool_specs

SPEC_A = {
    "name": "echo",
    "description": "回显文本",
    "parameters": {
        "type": "object",
        "properties": {"text": {"type": "string"}},
    },
}
# 与 SPEC_A 逻辑等价、但键插入顺序完全不同
SPEC_A_REORDERED = {
    "parameters": {
        "properties": {"text": {"type": "string"}},
        "type": "object",
    },
    "description": "回显文本",
    "name": "echo",
}
SPEC_B = {
    "name": "web_fetch",
    "description": "抓取网页",
    "parameters": {"type": "object", "properties": {"url": {"type": "string"}}},
}


def make_profile(specs) -> PrefixProfile:
    return PrefixProfile(
        system_prompt="你是编码助手。",
        safety_boundary="不要删除文件。",
        tool_use_prompt="工具协议。",
        tool_specs=specs,
    )


class FreezeToolSpecsTest(unittest.TestCase):
    def test_sorted_by_name(self):
        frozen = freeze_tool_specs([SPEC_B, SPEC_A])
        self.assertEqual([spec["name"] for spec in frozen], ["echo", "web_fetch"])

    def test_key_order_independent(self):
        self.assertEqual(
            freeze_tool_specs([SPEC_A]),
            freeze_tool_specs([SPEC_A_REORDERED]),
        )

    def test_deep_copy_isolation(self):
        source = dict(SPEC_A)
        frozen = freeze_tool_specs([source])
        source["name"] = "mutated"
        self.assertEqual(frozen[0]["name"], "echo")


class PrefixProfileTest(unittest.TestCase):
    def test_prefix_bytes_stable_across_builds(self):
        p1 = make_profile([SPEC_A, SPEC_B])
        p2 = make_profile([SPEC_A, SPEC_B])
        self.assertEqual(p1.prefix_bytes(), p2.prefix_bytes())

    def test_prefix_bytes_independent_of_spec_order(self):
        p1 = make_profile([SPEC_A, SPEC_B])
        p2 = make_profile([SPEC_B, SPEC_A])
        self.assertEqual(p1.prefix_bytes(), p2.prefix_bytes())

    def test_prefix_bytes_key_order_independent(self):
        p1 = make_profile([SPEC_A])
        p2 = make_profile([SPEC_A_REORDERED])
        self.assertEqual(p1.prefix_bytes(), p2.prefix_bytes())

    def test_profile_isolated_from_external_mutation(self):
        source = dict(SPEC_A)
        profile = make_profile([source])
        source["name"] = "mutated"
        self.assertEqual(profile.tool_specs[0]["name"], "echo")

    def test_tool_specs_view_is_a_copy(self):
        profile = make_profile([SPEC_A])
        view = profile.tool_specs
        view[0]["name"] = "mutated"
        self.assertEqual(profile.tool_specs[0]["name"], "echo")


class BuilderSchemaSerializationTest(unittest.TestCase):
    def test_tool_schema_serialization_key_order_independent(self):
        builder = PromptContextBuilder()
        sec_a = builder.build_tool_schema_section(
            tool_use_prompt="工具协议。",
            selected_tool_specs=[SPEC_A],
        )
        sec_b = builder.build_tool_schema_section(
            tool_use_prompt="工具协议。",
            selected_tool_specs=[SPEC_A_REORDERED],
        )
        self.assertIsNotNone(sec_a)
        self.assertIsNotNone(sec_b)
        self.assertEqual(sec_a.content, sec_b.content)


if __name__ == "__main__":
    unittest.main()
