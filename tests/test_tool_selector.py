import unittest

from agent_tools.base import BaseTool, ToolPermission, ToolResult
from agent_tools.selector import ToolSelector


def make_tool(
    tool_name: str,
    category: str = "general",
    keywords: tuple[str, ...] = (),
    description: str = "测试工具。",
) -> BaseTool:
    class FakeTool(BaseTool):
        name = "test_tool"
        description = "测试工具。"
        category = "general"
        keywords: tuple[str, ...] = ()
        permission = ToolPermission.READ_ONLY

        def run(self, arguments):
            return ToolResult.ok("ok")

    FakeTool.name = tool_name
    FakeTool.description = description
    FakeTool.category = category
    FakeTool.keywords = keywords
    return FakeTool()


class ToolSelectorTest(unittest.TestCase):
    def test_keyword_hit(self):
        tool = make_tool("image_view", "vision", ("看图", "图片"))
        selection = ToolSelector().select([tool], "帮我看看图")
        self.assertEqual([item.name for item in selection.tools], ["image_view"])

    def test_category_hit(self):
        tool = make_tool("file_read", "filesystem")
        selection = ToolSelector().select([tool], "查看文件")
        self.assertEqual([item.name for item in selection.tools], ["file_read"])

    def test_name_hit(self):
        tool = make_tool("echo", "debug")
        selection = ToolSelector().select([tool], "echo")
        self.assertEqual([item.name for item in selection.tools], ["echo"])

    def test_fallback_returns_general_debug_sorted_by_name(self):
        tools = [
            make_tool("zeta", "debug"),
            make_tool("file_read", "filesystem"),
            make_tool("alpha", "debug"),
        ]
        selection = ToolSelector().select(tools, "zzzz-no-match")
        self.assertEqual(
            [item.name for item in selection.tools],
            ["alpha", "zeta"],
        )

    def test_max_tools_clipping(self):
        tools = [
            make_tool("a", "general", ("hit",)),
            make_tool("b", "general", ("hit",)),
            make_tool("c", "general", ("hit",)),
        ]
        selection = ToolSelector(max_tools=2).select(tools, "hit")
        self.assertEqual(len(selection.tools), 2)
        self.assertEqual([item.name for item in selection.tools], ["a", "b"])

    def test_file_write_intent_score(self):
        tools = [
            make_tool("file_write", "filesystem"),
            make_tool("file_read", "filesystem"),
        ]
        selection = ToolSelector().select(tools, "创建文件")
        self.assertEqual(selection.tools[0].name, "file_write")

if __name__ == "__main__":
    unittest.main()
