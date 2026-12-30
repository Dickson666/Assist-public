"""note_add / note_list 工具与 NoteStore 的单元测试。

重点覆盖需求方口径的两条硬约束：
1. **工具面不暴露路径**：schema、输出文本、结构化 data 里都不出现存储位置；
2. **只在自己的存储范围内读写**：不同路径的两个 store 互不可见（隔离），
   存储位置只由构造参数（来自 notes.path 配置）决定，模型无法指定。
"""

import json
import tempfile
import unittest
from datetime import datetime
from pathlib import Path

from agent_tools import ToolRegistry, register_note_tools
from agent_tools.note_tools import format_local_date
from memory.notes import (
    DEFAULT_LIST_LIMIT,
    DEFAULT_LIST_NAME,
    MAX_LIST_NAME_CHARS,
    MAX_NOTE_CHARS,
    NoteStore,
)


def _make_store(temp_dir: str, name: str = "notes.sqlite") -> NoteStore:
    return NoteStore(str(Path(temp_dir) / name))


class NoteStoreTest(unittest.TestCase):
    def test_add_and_list_roundtrip(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            store = _make_store(temp_dir)
            first = store.add(text="  买牛奶  ")
            second = store.add(text="交电费", list_name=" 购物 ")

            self.assertEqual(first.text, "买牛奶")
            self.assertEqual(first.list_name, DEFAULT_LIST_NAME)
            # 清单名去空白；内容去空白。
            self.assertEqual(second.list_name, "购物")
            # created_at 是 UTC ISO8601（可比较、可截取日期）。
            self.assertIn("T", first.created_at)

            notes = store.list()
            # 新的在前。
            self.assertEqual([note.id for note in notes], [second.id, first.id])
            self.assertEqual(store.count(), 2)

    def test_empty_and_overlong_text_rejected(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            store = _make_store(temp_dir)
            with self.assertRaises(ValueError):
                store.add(text="   ")
            with self.assertRaises(ValueError):
                store.add(text="x" * (MAX_NOTE_CHARS + 1))
            # 长度正好等于上限是合法的。
            store.add(text="x" * MAX_NOTE_CHARS)
            self.assertEqual(store.count(), 1)

    def test_list_name_validation(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            store = _make_store(temp_dir)
            with self.assertRaises(ValueError):
                store.add(text="内容", list_name="x" * (MAX_LIST_NAME_CHARS + 1))
            # 空清单名回退 default，而不是报错。
            note = store.add(text="内容", list_name="  ")
            self.assertEqual(note.list_name, DEFAULT_LIST_NAME)

    def test_list_filters_by_list_name_query_and_limit(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            store = _make_store(temp_dir)
            store.add(text="买牛奶", list_name="购物")
            store.add(text="买咖啡豆", list_name="购物")
            store.add(text="写周报", list_name="待办")
            store.add(text="Buy coffee machine")

            self.assertEqual(
                [note.text for note in store.list(list_name="购物")],
                ["买咖啡豆", "买牛奶"],
            )
            self.assertEqual(store.list(list_name="不存在的清单"), [])
            # 关键词子串匹配（中文按原文、英文不分大小写）。
            self.assertEqual(
                [note.text for note in store.list(query="买")],
                ["买咖啡豆", "买牛奶"],
            )
            self.assertEqual(
                [note.text for note in store.list(query="COFFEE")],
                ["Buy coffee machine"],
            )
            # limit 先过滤后截断，且夹取到边界。
            self.assertEqual(len(store.list(limit=2)), 2)
            self.assertEqual(len(store.list(limit=0)), 1)
            self.assertEqual(len(store.list(limit=10_000)), 4)
            self.assertEqual(store.list(limit=None), store.list(limit=DEFAULT_LIST_LIMIT))

    def test_separate_paths_are_isolated(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            store_a = _make_store(temp_dir, "a.sqlite")
            store_b = _make_store(temp_dir, "b.sqlite")
            store_a.add(text="只属于 A")

            self.assertEqual(store_a.count(), 1)
            self.assertEqual(store_b.count(), 0)

    def test_creates_missing_parent_directories(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            nested = Path(temp_dir) / "level1" / "level2" / "notes.sqlite"
            NoteStore(str(nested)).add(text="目录自动创建")
            self.assertTrue(nested.exists())


class NoteToolsTest(unittest.TestCase):
    def setUp(self):
        self._temp = tempfile.TemporaryDirectory()
        self.addCleanup(self._temp.cleanup)
        self.store = _make_store(self._temp.name)
        self.registry = ToolRegistry()
        register_note_tools(self.registry, self.store)

    def test_add_then_list_via_registry(self):
        added = self.registry.invoke("note_add", {"text": "买牛奶", "list_name": "购物"})
        self.assertTrue(added.success)
        self.assertIn("已保存备忘 #1", added.content)
        self.assertIn("[购物]", added.content)
        self.assertIn("买牛奶", added.content)

        listed = self.registry.invoke("note_list", {})
        self.assertTrue(listed.success)
        self.assertIn("#1 [购物]", listed.content)
        self.assertIn("买牛奶", listed.content)
        # 结构化 data 供 GUI / 上层消费。
        self.assertEqual(listed.data["notes"][0]["text"], "买牛奶")

    def test_list_empty_is_success_with_hint(self):
        listed = self.registry.invoke("note_list", {})
        self.assertTrue(listed.success)
        self.assertEqual(listed.content, "暂无符合条件的备忘。")

    def test_list_query_and_limit_pass_through(self):
        self.registry.invoke("note_add", {"text": "买牛奶"})
        self.registry.invoke("note_add", {"text": "写周报"})
        listed = self.registry.invoke("note_list", {"query": "牛奶"})
        self.assertIn("买牛奶", listed.content)
        self.assertNotIn("写周报", listed.content)

        limited = self.registry.invoke("note_list", {"limit": 1})
        # 新的在前：只应看到第二条。
        self.assertIn("写周报", limited.content)
        self.assertNotIn("买牛奶", limited.content)

    def test_add_rejects_empty_text_as_failure_result(self):
        # registry.invoke 的契约是"永不抛异常"：ToolError 收敛成 fail 结果。
        result = self.registry.invoke("note_add", {"text": "   "})
        self.assertFalse(result.success)
        # 失败观测说人话：不带"工具执行失败"包装前缀。
        self.assertEqual(result.error, "备忘内容不能为空。")

    def test_schema_rejects_unknown_and_missing_arguments(self):
        result = self.registry.invoke(
            "note_add", {"text": "x", "path": "data/x.sqlite"}
        )
        self.assertFalse(result.success)
        self.assertIn("包含未知参数", result.error)

        result = self.registry.invoke("note_add", {})
        self.assertFalse(result.success)
        self.assertIn("缺少必填参数", result.error)

        result = self.registry.invoke("note_list", {"limit": "many"})
        self.assertFalse(result.success)
        self.assertIn("类型错误", result.error)

    def test_tools_never_expose_storage_path(self):
        """需求口径的直接验证：schema 与全部输出里都不出现存储位置。"""
        db_path = str(self.store.db_path)
        for tool_name in ("note_add", "note_list"):
            spec = json.dumps(self.registry.get(tool_name).tool_spec())
            self.assertNotIn(db_path, spec)
            self.assertNotIn(".sqlite", spec)
            self.assertNotIn("path", [key for key in json.loads(spec)["parameters"]["properties"]])

        self.registry.invoke("note_add", {"text": "买牛奶", "list_name": "购物"})
        add_result = self.registry.invoke("note_add", {"text": "交电费"})
        list_result = self.registry.invoke("note_list", {})
        for result in (add_result, list_result):
            serialized = json.dumps(result.content + json.dumps(result.data, ensure_ascii=False))
            self.assertNotIn(db_path, serialized)
            self.assertNotIn(".sqlite", serialized)


class FormatLocalDateTest(unittest.TestCase):
    """展示层日期转换：存储恒为 UTC，列表显示本地日期（UTC+8 深夜不再显示成昨天）。"""

    def test_converts_utc_instant_to_local_date(self):
        instant = "2026-09-29T17:30:00+00:00"
        # 期望值按同一定义式计算（本地时区相关）；本断言主要守护"转换不跑偏、
        # 不崩溃"，输入是合法 UTC 带时区的 ISO 字符串。
        expected = datetime.fromisoformat(instant).astimezone().strftime("%Y-%m-%d")
        self.assertEqual(format_local_date(instant), expected)

    def test_falls_back_on_garbage_input(self):
        self.assertEqual(format_local_date("not-a-date"), "not-a-date")
        self.assertEqual(format_local_date(""), "")
        self.assertEqual(format_local_date(None), "")


if __name__ == "__main__":
    unittest.main()
