import base64
import tempfile
import unittest
from pathlib import Path

from agent_tools.base import ToolError, ToolPermission
from agent_tools.file_tools import WorkspacePathGuard
from agent_tools.registry import ToolRegistry
from agent_tools.vision_tools import ImageViewTool, register_vision_tools
from llm import BaseLLM, LLMResponse


class FakeVisionLLM(BaseLLM):
    def __init__(self) -> None:
        self.last_messages: list[dict] = []
        self.uploaded: list[tuple[bytes, str, str]] = []

    def chat(self, messages):
        return "text"

    def chat_with_vision(self, messages):
        self.last_messages = [dict(message) for message in messages]
        return LLMResponse(content="图中是一张测试图片。", model="deepseek-v4-flash-vision-exp")

    def upload_file(self, file_bytes, filename, mime_type):
        self.uploaded.append((file_bytes, filename, mime_type))
        return {"id": "file-api-test", "object": "file"}


class ImageViewToolTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.root = Path(self.tmpdir.name)
        self.guard = WorkspacePathGuard(self.root)
        self.client = FakeVisionLLM()

    def tearDown(self) -> None:
        self.tmpdir.cleanup()

    def _tool(self, *, max_image_bytes: int = 1024 * 1024):
        return ImageViewTool(
            self.client,
            self.guard,
            max_image_bytes=max_image_bytes,
        )

    def test_reads_local_png_and_builds_data_uri(self):
        image_path = self.root / "sample.png"
        image_path.write_bytes(b"\x89PNG\r\n\x1a\nfakepng")

        result = self._tool().run({"path": "sample.png", "question": "这是什么？"})

        self.assertTrue(result.success)
        self.assertEqual(result.content, "图中是一张测试图片。")
        self.assertEqual(result.data["path"], "sample.png")
        self.assertIn("question", result.data)

        content = self.client.last_messages[0]["content"]
        image_part = next(part for part in content if part["type"] == "image_url")
        self.assertTrue(
            image_part["image_url"]["url"].startswith("data:image/png;base64,")
        )

    def test_uses_files_api_when_enabled(self):
        image_path = self.root / "sample.png"
        image_path.write_bytes(b"\x89PNG\r\n\x1a\nfakepng")
        tool = ImageViewTool(
            self.client,
            self.guard,
            use_files_api=True,
        )

        result = tool.run({"path": "sample.png", "question": "这是什么？"})

        self.assertTrue(result.success)
        self.assertEqual(result.data["file_id"], "file-api-test")
        content = self.client.last_messages[0]["content"]
        file_part = next(part for part in content if part["type"] == "file")
        self.assertEqual(file_part["file"]["file_id"], "file-api-test")
        self.assertEqual(len(self.client.uploaded), 1)

    def test_files_api_caches_file_id_by_content(self):
        (self.root / "sample.png").write_bytes(b"same-bytes")
        tool = ImageViewTool(self.client, self.guard, use_files_api=True)

        tool.run({"path": "sample.png", "question": "第一次"})
        tool.run({"path": "sample.png", "question": "第二次"})

        self.assertEqual(len(self.client.uploaded), 1)

    def test_files_api_requires_upload_support(self):
        (self.root / "sample.png").write_bytes(b"png")
        tool = ImageViewTool(
            self.client,
            self.guard,
            use_files_api=True,
        )
        self.client.upload_file = None  # type: ignore[method-assign]

        with self.assertRaises(ToolError):
            tool.run({"path": "sample.png", "question": "q"})

    def test_supports_external_url(self):
        result = self._tool().run(
            {"url": "https://example.com/a.png", "question": "图里有什么？"}
        )

        self.assertTrue(result.success)
        self.assertEqual(result.data["url"], "https://example.com/a.png")
        content = self.client.last_messages[0]["content"]
        image_part = next(part for part in content if part["type"] == "image_url")
        self.assertEqual(
            image_part["image_url"]["url"],
            "https://example.com/a.png",
        )

    def test_requires_question(self):
        with self.assertRaises(ToolError):
            self._tool().run({"path": "sample.png"})

    def test_rejects_both_path_and_url(self):
        with self.assertRaises(ToolError):
            self._tool().run(
                {"path": "sample.png", "url": "https://example.com/a.png", "question": "q"}
            )

    def test_rejects_unsupported_extension(self):
        (self.root / "note.txt").write_text("hello")
        with self.assertRaises(ToolError):
            self._tool().run({"path": "note.txt", "question": "q"})

    def test_rejects_oversized_image(self):
        (self.root / "big.png").write_bytes(b"x" * 100)
        with self.assertRaises(ToolError):
            self._tool(max_image_bytes=10).run(
                {"path": "big.png", "question": "q"}
            )

    def test_rejects_path_outside_workspace(self):
        with tempfile.TemporaryDirectory() as other:
            outside = Path(other) / "a.png"
            outside.write_bytes(b"x")
            with self.assertRaises(ToolError):
                self._tool().run({"path": str(outside), "question": "q"})


class RegisterVisionToolsTest(unittest.TestCase):
    def test_registers_only_when_client_provided(self):
        registry = ToolRegistry()
        register_vision_tools(registry, vision_client=None)
        self.assertEqual(registry.list(), [])

        register_vision_tools(registry, vision_client=FakeVisionLLM())
        self.assertIn("image_view", [tool.name for tool in registry.list()])

    def test_image_view_is_an_external_call(self):
        """权限档护栏（2026-11 修正）：本工具会把本地图片发给外部视觉模型。

        声明成 `read_only` 会让它在默认策略下**免确认**就外发工作区文件；
        与同语义的 `web_fetch` / `web_search` 必须同档（见 docs/config-reference.md）。
        """
        self.assertEqual(ImageViewTool.permission, ToolPermission.EXTERNAL_CALL)


if __name__ == "__main__":
    unittest.main()
