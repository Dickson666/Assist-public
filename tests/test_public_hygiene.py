"""公开仓库体面守卫：受跟踪文件里不得有个人标识与机器绝对路径。

公开整理前的自查实测发现：发布前的
受跟踪文件里仍留着作者的个人仓库名（`agent_tools/github_tools.py` 的报错文案与
**进模型可见 schema 的**工具 description）与真实用户名/机器目录
（`voice/voice-input/*.md` 十余处）。这类泄漏散落在中文表格、PowerShell 片段与
docstring 示例里，靠人眼看不住，所以把它钉成一条可执行检查：

1. `check_no_abs_paths.scan_repo()` 对**当前仓库**的受跟踪文本文件扫一遍，必须零命中；
2. 扫描覆盖面本身要有校验——`voice/voice-input/` 与 `agent_tools/` 这些曾经泄漏过的
   目录必须真的在扫描清单里（否则"零命中"可能只是"没扫到"）；
3. 检查器不能是空转的：`scan_text` 对合成的泄漏文本必须逐条报出（个人标识 /
   真实用户目录 / 机器绝对路径），而对占位符与平台标准路径必须放行。

另有一条**逐行豁免**：根 `LICENSE`（MIT）的 `Copyright` 行必须指名版权人，
而版权人就是作者的 GitHub ID——它命中规则 1，所以那一行放行（同一文件的其它行、
其它文件的同一写法照旧命中），见 `LicenseCopyrightLineTest`。

注意：本文件里出现的"泄漏样例"都是**拼接**出来的（`"Dick" + "son"`），否则本文件
自己就会成为一条命中——`tests/` 只豁免盘符路径规则，不豁免个人标识与真实用户名。
"""

from __future__ import annotations

import unittest

from tools.check_no_abs_paths import (
    REPO,
    _iter_files,
    scan_repo,
    scan_text,
)


class RepoIsCleanTest(unittest.TestCase):
    """公开仓库的受跟踪文本文件不得含个人标识与机器绝对路径。"""

    def test_tracked_files_have_no_personal_id_or_abs_path(self):
        findings = scan_repo()
        self.assertEqual(
            [],
            [str(item) for item in findings],
            "受跟踪文件里仍有个人标识 / 机器绝对路径——改成占位符（如 `<仓库根>`、"
            "`<你的 Python>`）。",
        )

    def test_scan_actually_covers_the_previously_leaking_areas(self):
        """两处历史泄漏点必须都在扫描清单里（防"没扫到所以零命中"）。"""
        files = _iter_files()
        self.assertTrue(any(name.startswith("voice/voice-input/") for name in files))
        self.assertIn("agent_tools/github_tools.py", files)
        # 历史存档目录按 AGENTS.md §七不改写，必须被排除在扫描之外。
        self.assertFalse(any(name.startswith("docs/reports/") for name in files))


class ScannerIsNotVacuousTest(unittest.TestCase):
    """检查器本身要能抓东西，也要会放行合法写法。"""

    # 泄漏样例拼接而成：本文件若出现连续的个人标识，自己就会被 RepoIsCleanTest 抓到。
    PERSONAL = "Dick" + "son" + "666/Assist"
    USER_DIR = "C:" + "\\Users\\" + "Some" + "one\\AppData\\python.exe"
    MACHINE_PATH = "E:" + "\\agent" + "\\Assist\\voice\\hello.py"

    def test_reports_personal_identifier(self):
        findings = scan_text("voice/demo.md", f"示例仓库：{self.PERSONAL}")
        self.assertEqual(1, len(findings))
        self.assertIn("个人标识", findings[0].rule)

    def test_reports_real_user_directory(self):
        findings = scan_text("docs/demo.md", self.USER_DIR)
        self.assertTrue(any(item.rule == "真实用户目录" for item in findings))

    def test_reports_machine_absolute_path(self):
        findings = scan_text("docs/demo.md", self.MACHINE_PATH)
        self.assertTrue(any(item.rule == "机器绝对路径" for item in findings))

    def test_allows_placeholders(self):
        for text in (
            r"`C:\Users\<你>\AppData\Local\Programs\Python\Python312\python.exe`",
            r"`C:\Users\...\Python312`",
            r"`<仓库根>\voice\models`",
            r"`<你的 Python>\python.exe`",
            r'$env:MODELSCOPE_CACHE = "$REPO\voice\models"',
        ):
            self.assertEqual([], [str(i) for i in scan_text("docs/demo.md", text)], text)

    def test_allows_platform_paths_and_historical_quotes(self):
        for text in (
            r"`C:\Program Files\Git\bin\bash.exe`",
            r"`C:\Program Files (x86)\Git\bin\bash.exe`",
            r"`mkdir C:\ProgramData\agent`",
            r"平台标准路径（`C:\Program Files`、`C:\ProgramData`）",
            r"`mklink /J C:\agent E:\agent`",
        ):
            self.assertEqual([], [str(i) for i in scan_text("docs/demo.md", text)], text)

    def test_does_not_flag_python_escape_sequences(self):
        """`"Db:\\n"` 这类转义不能被当成 `b:\\n` 盘符路径。"""
        findings = scan_text("app/db.py", 'write(f"class Db:\\n    pass\\n")')
        self.assertEqual([], [str(i) for i in findings])

    def test_tests_dir_exempts_drive_paths_but_not_user_dirs(self):
        fixture = 'python_command=r"' + "C:" + r"\Py312\python.exe" + '"'
        findings = scan_text("tests/test_x.py", fixture)
        self.assertEqual([], [str(i) for i in findings])
        # 真实用户名不能靠"放进测试"绕过。
        findings = scan_text("tests/test_x.py", self.USER_DIR)
        self.assertTrue(any(item.rule == "真实用户目录" for item in findings))


class LicenseCopyrightLineTest(unittest.TestCase):
    """许可文件的版权行是规则 1 的**唯一**逐行豁免（`LICENSE` 必须指名版权人）。

    根 `LICENSE`（MIT）的版权人是作者本人的 GitHub ID —— 它天然命中规则 1。
    豁免只覆盖 `Copyright` 那一行，且只覆盖根许可文件：别处出现作者标识仍要被抓到，
    否则这条豁免会变成"写作者标识的通行证"。
    """

    PERSONAL = "Dick" + "son" + "666"

    def test_license_copyright_line_is_allowed(self):
        text = f"MIT License\n\nCopyright (c) 2026 {self.PERSONAL}\n"
        self.assertEqual([], [str(item) for item in scan_text("LICENSE", text)])

    def test_other_lines_of_the_license_file_are_still_flagged(self):
        findings = scan_text("LICENSE", f"\nsee {self.PERSONAL} for details\n")
        self.assertEqual(1, len(findings))
        self.assertIn("个人标识", findings[0].rule)

    def test_copyright_line_outside_the_license_file_is_still_flagged(self):
        findings = scan_text("docs/demo.md", f"Copyright (c) 2026 {self.PERSONAL}")
        self.assertEqual(1, len(findings))

    def test_license_is_actually_scanned(self):
        """`LICENSE` 必须在扫描清单里，否则"零命中"只是"没扫到"。"""
        self.assertIn("LICENSE", _iter_files())


class RepoRootTest(unittest.TestCase):
    """扫描器指向的必须是本仓库（否则在别的 cwd 下跑会静默零命中）。"""

    def test_repo_root_has_git_and_voice_docs(self):
        self.assertTrue((REPO / "AGENTS.md").is_file())
        self.assertTrue((REPO / "voice" / "voice-input" / "README.md").is_file())


if __name__ == "__main__":
    unittest.main()
