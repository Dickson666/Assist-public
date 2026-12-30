import subprocess
import sys
import unittest
from pathlib import Path

from agent_tools.base import BaseTool, ToolParameterError, ToolPermission, ToolResult


class ImportOrderTest(unittest.TestCase):
    """回归：agent_tools 单独导入时不得经过 harness（曾造成循环导入）。

    链条曾是 agent_tools.registry -> agent.tool_plan -> agent/__init__ ->
    agent.tool_call（M4 兼容 shim）-> harness/__init__ -> harness.adapters ->
    agent_tools.registry（半初始化）。完整套件里 harness 往往先被别的用例导入，
    问题被导入顺序掩盖，只有单独跑本模块才暴露。
    （2026-11：`agent.tool_plan` 已搬 `旧版实现`、`agent_tools.registry`
    也不再 import 它，这条具体的链已不成立；但"单独导入 agent_tools 不得先拉起 harness"
    这条回归仍然守着。）
    """

    def test_agent_tools_imports_without_harness_loaded_first(self):
        root = Path(__file__).resolve().parents[1]
        result = subprocess.run(
            [
                sys.executable,
                "-c",
                "import agent_tools.base, agent_tools.registry, agent.tool_call, harness.adapters",
            ],
            cwd=root,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.STDOUT,
        )
        self.assertEqual(result.returncode, 0, "循环导入复现：单独导入 agent_tools 失败")


def make_tool(schema: dict) -> BaseTool:
    class FakeTool(BaseTool):
        name = "fake"
        description = "用于参数校验测试的工具。"
        category = "debug"
        permission = ToolPermission.READ_ONLY
        parameters_schema = schema

        def run(self, arguments):
            return ToolResult.ok("ok")

    return FakeTool()


class ToolSchemaValidationTest(unittest.TestCase):
    def test_missing_required_parameter(self):
        tool = make_tool(
            {
                "type": "object",
                "properties": {"name": {"type": "string"}},
                "required": ["name"],
                "additionalProperties": False,
            }
        )
        with self.assertRaises(ToolParameterError):
            tool.invoke({})

    def test_unknown_parameter_rejected_when_disallowed(self):
        tool = make_tool(
            {
                "type": "object",
                "properties": {"name": {"type": "string"}},
                "additionalProperties": False,
            }
        )
        with self.assertRaises(ToolParameterError):
            tool.invoke({"other": "value"})

    def test_string_type(self):
        tool = make_tool(
            {
                "type": "object",
                "properties": {"value": {"type": "string"}},
                "required": ["value"],
            }
        )
        with self.assertRaises(ToolParameterError):
            tool.invoke({"value": 123})

    def test_integer_rejects_boolean(self):
        tool = make_tool(
            {
                "type": "object",
                "properties": {"value": {"type": "integer"}},
                "required": ["value"],
            }
        )
        with self.assertRaises(ToolParameterError):
            tool.invoke({"value": True})

    def test_number_accepts_float_and_rejects_boolean(self):
        tool = make_tool(
            {
                "type": "object",
                "properties": {"value": {"type": "number"}},
                "required": ["value"],
            }
        )
        self.assertTrue(tool.invoke({"value": 1.5}).success)
        with self.assertRaises(ToolParameterError):
            tool.invoke({"value": False})

    def test_boolean_type(self):
        tool = make_tool(
            {
                "type": "object",
                "properties": {"value": {"type": "boolean"}},
                "required": ["value"],
            }
        )
        self.assertTrue(tool.invoke({"value": True}).success)
        with self.assertRaises(ToolParameterError):
            tool.invoke({"value": 1})

    def test_array_and_object_types(self):
        array_tool = make_tool(
            {
                "type": "object",
                "properties": {"value": {"type": "array"}},
                "required": ["value"],
            }
        )
        self.assertTrue(array_tool.invoke({"value": [1, 2]}).success)
        with self.assertRaises(ToolParameterError):
            array_tool.invoke({"value": "x"})

        object_tool = make_tool(
            {
                "type": "object",
                "properties": {"value": {"type": "object"}},
                "required": ["value"],
            }
        )
        self.assertTrue(object_tool.invoke({"value": {"a": 1}}).success)
        with self.assertRaises(ToolParameterError):
            object_tool.invoke({"value": []})

    def test_enum_rejects_invalid_value(self):
        tool = make_tool(
            {
                "type": "object",
                "properties": {
                    "mode": {"type": "string", "enum": ["a", "b"]},
                },
                "required": ["mode"],
            }
        )
        self.assertTrue(tool.invoke({"mode": "a"}).success)
        with self.assertRaises(ToolParameterError):
            tool.invoke({"mode": "c"})

    def test_top_level_schema_must_be_object(self):
        tool = make_tool({"type": "string", "properties": {}, "required": []})
        with self.assertRaises(ToolParameterError):
            tool.invoke({})

    def test_optional_none_passes_validation(self):
        tool = make_tool(
            {
                "type": "object",
                "properties": {"value": {"type": "string"}},
                "additionalProperties": False,
            }
        )
        self.assertTrue(tool.invoke({"value": None}).success)

    def test_list_of_types(self):
        tool = make_tool(
            {
                "type": "object",
                "properties": {"value": {"type": ["string", "integer"]}},
                "required": ["value"],
            }
        )
        self.assertTrue(tool.invoke({"value": "x"}).success)
        self.assertTrue(tool.invoke({"value": 1}).success)
        with self.assertRaises(ToolParameterError):
            tool.invoke({"value": True})

    def test_arguments_must_be_object(self):
        tool = make_tool({"type": "object", "properties": {}, "required": []})
        with self.assertRaises(ToolParameterError):
            tool.invoke([1, 2])


if __name__ == "__main__":
    unittest.main()
