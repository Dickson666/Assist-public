"""`skills` 包的测试：技能文本的发现与渲染。

技能选择（规划 / 打分 / 注入 prompt）已于 2026-09 整体下线，对应的 planner /
selector 与其单测一并删除；本文件只守护留下的那一层——**技能文本**：

- `FileSystemSkillProvider` / `MultiRootSkillProvider` 的发现与按名加载；
- `Skill.prompt_context()` 的渲染格式（"已启用技能 / 技能说明 + 正文"两行头部）。

相关文档：README.md（Skills）、skills/__init__.py 的下线说明。
"""

import tempfile
import unittest
from pathlib import Path

from skills import (
    FileSystemSkillProvider,
    MultiRootSkillProvider,
    SkillLoadError,
)


class SkillDiscoveryTest(unittest.TestCase):
    def test_filesystem_provider_loads_create_skill(self):
        skills = FileSystemSkillProvider("skills").list_skills()
        names = [skill.name for skill in skills]

        self.assertIn("create-skill", names)

    def test_discovery_order_is_stable(self):
        first = [skill.name for skill in FileSystemSkillProvider("skills").list_skills()]
        second = [skill.name for skill in FileSystemSkillProvider("skills").list_skills()]

        self.assertEqual(first, second)
        self.assertEqual(first, sorted(first))

    def test_missing_root_returns_empty_list(self):
        self.assertEqual(FileSystemSkillProvider("no-such-root").list_skills(), [])

    def test_load_skill_by_name_and_missing_name_raises(self):
        provider = FileSystemSkillProvider("skills")

        skill = provider.load_skill("create-skill")
        self.assertEqual(skill.name, "create-skill")
        self.assertTrue(skill.content.strip())

        with self.assertRaises(SkillLoadError):
            provider.load_skill("no-such-skill")

    def test_multi_root_provider_merges_and_falls_back(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir) / "extra" / "demo-skill"
            root.mkdir(parents=True)
            (root / "SKILL.md").write_text(
                "---\nname: demo-skill\ndescription: 演示技能\n---\n\n正文\n",
                encoding="utf-8",
            )

            provider = MultiRootSkillProvider(["skills", str(Path(temp_dir) / "extra")])
            names = [skill.name for skill in provider.list_skills()]

        self.assertIn("create-skill", names)
        self.assertIn("demo-skill", names)


class SkillPromptContextTest(unittest.TestCase):
    """文本渲染格式：头部两行是契约（将来重新引入注入通路时直接复用）。"""

    def test_prompt_context_has_header_and_body(self):
        skill = FileSystemSkillProvider("skills").load_skill("create-skill")

        context = skill.prompt_context()

        self.assertTrue(context.startswith(f"已启用技能：{skill.name}\n"))
        self.assertIn(f"技能说明：{skill.description}", context)
        # 正文原样跟在头部之后（中间隔一个空行）。
        self.assertIn(skill.content, context)
        self.assertIn("\n\n", context)

    def test_content_excludes_frontmatter(self):
        skill = FileSystemSkillProvider("skills").load_skill("create-skill")

        self.assertFalse(skill.content.startswith("---"))
        self.assertNotIn("description:", skill.content.splitlines()[0])
