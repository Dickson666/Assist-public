"""公开版本元文件守卫：VERSION 单一来源 / `.env.example` 可跟踪 / 文档集不扩散。

发布整理时钉下来的几条硬约束，靠人眼看不住，所以做成可执行检查：

1. **版本号单一来源**：根 `VERSION` 是唯一来源；`pyproject.toml` 里不再写死
   `version = "..."`，而是 `dynamic = ["version"]` + `[tool.setuptools.dynamic]`
   指向 `VERSION`——否则两处一旦漂移，发的 tag 与包元数据就会不一致。
2. **`.env.example` 必须入得了库**：它只有占位值，但根 `.gitignore` 里是 `.env`
   （很容易被后来的人改成 `.env*`），所以这里用 `git check-ignore` 直接验证它**没有**
   被忽略，并且确实已被 `git ls-files` 跟踪。
3. **公开文档集不扩散**：`docs/` 只保留 `development-progress.md` 与
   `config-reference.md`；新增的仓库元文件只有 `SECURITY.md` / `CHANGELOG.md` /
   `.env.example` / `VERSION` 这四份，别顺手再长出 CONTRIBUTING 之类。
4. **语音样例音频不随仓库分发**：`voice/voice-input/data/` 下的 flac / wav 不得被跟踪。

注意：本文件不依赖网络、不调用模型、不写磁盘——在受限沙箱里也能跑。
"""

from __future__ import annotations

import re
import shutil
import subprocess
import tomllib
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
HAS_GIT = shutil.which("git") is not None

# 允许出现在仓库根的公开文档（根 README / AGENTS 之外只认 docs/ 里这两份）。
ALLOWED_DOCS_FILES = {"development-progress.md", "config-reference.md"}


def _git(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["git", *args],
        cwd=REPO,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )


def _tracked_files() -> set[str]:
    """受跟踪文件（POSIX 分隔符）。没有 git 时返回空集合（相关断言会跳过）。"""
    completed = _git("ls-files")
    if completed.returncode != 0:
        return set()
    return {
        line.strip().replace("\\", "/")
        for line in completed.stdout.splitlines()
        if line.strip()
    }


class VersionSingleSourceTest(unittest.TestCase):
    """`VERSION` 是版本号的唯一来源，`pyproject.toml` 从它读取。"""

    @classmethod
    def setUpClass(cls):
        cls.version_text = (REPO / "VERSION").read_text(encoding="utf-8").strip()
        cls.pyproject = tomllib.loads(
            (REPO / "pyproject.toml").read_text(encoding="utf-8")
        )

    def test_version_file_is_semver(self):
        self.assertRegex(self.version_text, r"^\d+\.\d+\.\d+$")

    def test_pyproject_reads_version_from_the_file(self):
        project = self.pyproject["project"]
        self.assertNotIn("version", project, "pyproject 里不要写死版本号")
        self.assertIn("version", project.get("dynamic", []))
        dynamic = self.pyproject["tool"]["setuptools"]["dynamic"]
        self.assertEqual(dynamic["version"], {"file": "VERSION"})

    def test_changelog_has_an_entry_for_the_current_version(self):
        text = (REPO / "CHANGELOG.md").read_text(encoding="utf-8")
        self.assertIn(f"## [{self.version_text}]", text)

    def test_webapp_packages_are_aligned(self):
        """两个子包（后端 / 前端）各有自己的清单，发布时要与根版本一致。"""
        backend = tomllib.loads(
            (REPO / "webapp" / "backend" / "pyproject.toml").read_text(encoding="utf-8")
        )
        self.assertEqual(backend["project"]["version"], self.version_text)
        frontend = (REPO / "webapp" / "frontend" / "package.json").read_text(
            encoding="utf-8"
        )
        self.assertIn(f'"version": "{self.version_text}"', frontend)


class EnvExampleIsTrackableTest(unittest.TestCase):
    """`.env.example` 只有占位值，必须能被 git 跟踪（`.env` 依然不入库）。"""

    @classmethod
    def setUpClass(cls):
        cls.path = REPO / ".env.example"

    def test_env_example_exists_and_lists_the_provider_keys(self):
        self.assertTrue(self.path.is_file(), "缺少 .env.example")
        text = self.path.read_text(encoding="utf-8")
        for name in (
            "DEEPSEEK_API_KEY",
            "OPENAI_API_KEY",
            "NVIDIA_API_KEY",
            "GITHUB_TOKEN",
            "TAVILY_API_KEY",
            "RUN_LLM_TESTS",
        ):
            self.assertIn(name, text, f".env.example 少了 {name}")

    def test_env_example_has_no_real_secret_values(self):
        """模板里只能有占位值：长串不透明 token 一律算泄漏。"""
        for lineno, raw in enumerate(
            self.path.read_text(encoding="utf-8").splitlines(), start=1
        ):
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            value = line.split("=", 1)[1].strip()
            self.assertIsNone(
                re.search(r"[A-Za-z0-9_\-]{32,}", value),
                f".env.example:{lineno} 的值看起来像真实密钥，模板只放占位值",
            )

    @unittest.skipUnless(HAS_GIT, "需要 git 才能检查忽略规则与跟踪状态")
    def test_env_example_is_not_ignored(self):
        completed = _git("check-ignore", "-v", ".env.example")
        self.assertNotEqual(
            0,
            completed.returncode,
            f".env.example 被 .gitignore 忽略了：{completed.stdout.strip()}",
        )

    @unittest.skipUnless(HAS_GIT, "需要 git 才能检查忽略规则与跟踪状态")
    def test_env_and_config_json_stay_ignored(self):
        for name in (".env", "config.json"):
            completed = _git("check-ignore", "-q", name)
            self.assertEqual(0, completed.returncode, f"{name} 必须继续被忽略")

    @unittest.skipUnless(HAS_GIT, "需要 git 才能检查忽略规则与跟踪状态")
    def test_env_example_is_tracked(self):
        self.assertIn(".env.example", _tracked_files())


class PublicDocSetTest(unittest.TestCase):
    """公开文档集不许扩散；新增的仓库元文件只认那四份。"""

    def test_docs_dir_keeps_only_the_two_whitelisted_files(self):
        docs = REPO / "docs"
        markdown = {path.name for path in docs.rglob("*.md")}
        self.assertEqual(ALLOWED_DOCS_FILES, markdown)

    def test_root_meta_files_exist(self):
        for name in ("README.md", "AGENTS.md", "SECURITY.md", "CHANGELOG.md",
                     ".env.example", "VERSION", "LICENSE"):
            self.assertTrue((REPO / name).is_file(), f"缺少 {name}")

    def test_no_extra_policy_docs_were_added(self):
        for name in ("CONTRIBUTING.md", "CODE_OF_CONDUCT.md", "CITATION.cff"):
            self.assertFalse((REPO / name).exists(), f"{name} 不应出现在这份公开仓库里")


class NoAudioFixturesInRepoTest(unittest.TestCase):
    """语音样例音频不随公开仓库分发（需要时由 download_audio.py 本地取回）。"""

    @unittest.skipUnless(HAS_GIT, "需要 git 才能检查受跟踪文件")
    def test_no_tracked_audio_fixture_under_voice_data(self):
        tracked = [
            name
            for name in _tracked_files()
            if name.startswith("voice/voice-input/data/")
            and name.lower().endswith((".flac", ".wav", ".mp3", ".ogg", ".m4a"))
        ]
        self.assertEqual([], tracked, "语音样例音频不应入库")

    def test_data_dir_is_ignored(self):
        """`data/` 仍被忽略，本地下载的样例不会误入库。"""
        ignore = (REPO / "voice" / "voice-input" / ".gitignore").read_text(
            encoding="utf-8"
        )
        self.assertNotIn("!data/", ignore, "不要再把 data/ 放行回仓库")


if __name__ == "__main__":
    unittest.main()
