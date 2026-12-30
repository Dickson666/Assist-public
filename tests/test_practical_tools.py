import os
import sys
import tempfile
import unittest
import json
import shutil
import subprocess
from pathlib import Path
from unittest.mock import patch

from agent import AgentTraceStore, ToolPermissionPolicy
from agent.tool_call import ToolCall
from agent_tools.base import (
    ToolParameterError,
    ToolPermission,
    require_int_range,
    truncate_for_output,
)
from agent_tools.command_tools import (
    _classify_shell_command,
    _normalize_command_argv,
    _split_command_tokens,
    describe_shell_environment,
)
from agent_tools import (
    CommandTool,
    PythonRunTool,
    FileDiffTool,
    FileEditTool,
    FileListTool,
    FileReadTool,
    FileSearchTool,
    FileWriteTool,
    GitDiffTool,
    GitBranchTool,
    GitLogTool,
    GitShowTool,
    GitStatusTool,
    TraceListTool,
    TraceShowTool,
    ToolSelector,
    WorkspacePathGuard,
    build_default_registry,
)
from agent_tools.base import ToolError, ToolPermission
from config import ToolPolicyConfig

# 跨平台：这些测试要验证的是"工具能跑通只读/写入命令"，命令本身在 Windows 与
# POSIX 上写法不同（POSIX 的 pwd/ls/cat/touch 在 cmd 里不存在），因此按平台选等价命令，
# 避免换平台就要改测试。
IS_WINDOWS = os.name == "nt"
PWD_COMMAND = "cd" if IS_WINDOWS else "pwd"
NULL_SINK = "nul" if IS_WINDOWS else "/dev/null"
# 命令串联的分隔符：cmd 用 &，sh 用 ;
SEQUENCE_SEPARATOR = " & " if IS_WINDOWS else "; "
# 跨平台创建文件的等价写法：`echo . > file` 在 cmd 与 sh 下都成立。
CREATE_FILE_TEMPLATE = "echo . > {name}"
# 读文件内容的等价命令：POSIX 用 cat，Windows 用 find（find.exe 要求搜索词带引号，
# 而 argv 直传时 shlex 会剥掉外层引号，所以这里内层再套一层单引号保留它）。
READ_FILE_TEMPLATE = "find '\"hello\"' {name}" if IS_WINDOWS else "cat {name}"


def _venv_hint() -> str:
    return r".venv\Scripts\python.exe" if IS_WINDOWS else ".venv/bin/python"


class PythonLaunchNormalizationTest(unittest.TestCase):
    """跨平台：python/python3/pip/pytest 前导在不可用时换成当前解释器。

    Windows 上 `python3` 常是 Microsoft Store 占位符（退出码 9009），POSIX 上常没有
    `python`；这两个平台因此都不能依赖"命令名刚好存在"。
    """

    def test_unusable_python3_is_replaced_by_current_interpreter(self):
        with patch("agent_tools.command_tools.shutil.which", return_value=None):
            argv = _normalize_command_argv(["python3", "-m", "unittest", "discover"])

        self.assertEqual(argv[0], sys.executable)
        self.assertEqual(argv[1:], ["-m", "unittest", "discover"])

    def test_pip_and_pytest_fall_back_to_modules(self):
        with patch("agent_tools.command_tools.shutil.which", return_value=None):
            pip_argv = _normalize_command_argv(["pip", "install", "requests"])
            pytest_argv = _normalize_command_argv(["pytest", "-q"])

        self.assertEqual(pip_argv, [sys.executable, "-m", "pip", "install", "requests"])
        self.assertEqual(pytest_argv, [sys.executable, "-m", "pytest", "-q"])

    def test_explicit_interpreter_path_is_respected(self):
        argv = (
            ["/usr/bin/python3", "-V"]
            if os.name != "nt"
            else [r".venv\Scripts\python.exe", "-V"]
        )

        self.assertEqual(_normalize_command_argv(argv), argv)

    def test_usable_interpreter_is_left_alone(self):
        with patch(
            "agent_tools.command_tools.shutil.which",
            return_value="C:\\Python312\\python.exe" if os.name == "nt" else "/usr/bin/python3",
        ):
            argv = _normalize_command_argv(["python3", "-V"])

        self.assertEqual(argv, ["python3", "-V"])

    def test_python_run_executes_with_fallback_interpreter(self):
        """python3 不可用时 python_run 仍能跑通（Windows Store 占位符场景）。"""
        with patch("agent_tools.command_tools.shutil.which", return_value=None):
            result = PythonRunTool().invoke({"command": "python3 -c \"print('ok')\""})

        self.assertTrue(result.success)
        self.assertIn("ok", result.content)


class ShellEnvironmentDescriptionTest(unittest.TestCase):
    """跨平台"声明式适配"：把本机 shell 事实写进工具使用 prompt。"""

    def test_mentions_platform_shell_and_separator(self):
        lines = "\n".join(describe_shell_environment("python.exe"))

        if os.name == "nt":
            self.assertIn("cmd.exe", lines)
            self.assertIn("pwd", lines)  # 明确告知 POSIX 命令不可用
            self.assertIn("nul", lines)
        else:
            self.assertIn("ls", lines)
            self.assertIn("/dev/null", lines)
        self.assertIn("运行环境", lines)
        self.assertIn("结构化工具", lines)

    def test_lists_allowlist_and_actually_available_commands(self):
        lines = "\n".join(describe_shell_environment())

        self.assertIn("只读白名单", lines)
        for name in ("cat", "git", "cd", "echo"):
            self.assertIn(name, lines)
        # cd/echo 是 shell 内建命令，找不到可执行文件也应算"本机可用"
        self.assertIn("本机实际可用", lines)

    def test_includes_python_and_venv_hint(self):
        lines = "\n".join(describe_shell_environment("C:/Python/python.exe"))

        self.assertIn("系统 Python 命令：`C:/Python/python.exe`", lines)
        self.assertIn(_venv_hint(), lines)

    def test_omits_python_line_when_unknown(self):
        lines = "\n".join(describe_shell_environment(""))

        self.assertNotIn("系统 Python 命令", lines)

    def test_is_deterministic(self):
        self.assertEqual(
            describe_shell_environment("python3"),
            describe_shell_environment("python3"),
        )


class FileToolsTest(unittest.TestCase):
    def test_file_write_read_and_search_inside_workspace(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            guard = WorkspacePathGuard(temp_dir)
            write_result = FileWriteTool(guard).invoke(
                {
                    "path": "notes/todo.txt",
                    "content": "alpha\nbeta task\n",
                }
            )
            read_result = FileReadTool(guard).invoke(
                {"path": "notes/todo.txt", "start_line": 2, "line_count": 1}
            )
            search_result = FileSearchTool(guard).invoke(
                {"query": "task", "path": "notes"}
            )

            self.assertTrue(write_result.success)
            self.assertIn("2: beta task", read_result.content)
            self.assertEqual(search_result.data["results"][0]["line"], 2)
            diff_summary = write_result.data["diff_summary"]
            self.assertEqual(diff_summary["operation"], "create")
            self.assertEqual(diff_summary["added_lines"], 2)
            self.assertEqual(diff_summary["removed_lines"], 0)
            self.assertEqual(diff_summary["risk_level"], "low")
            self.assertIn("+alpha", diff_summary["preview"])
            self.assertIn("--- a/notes/todo.txt\n+++ b/notes/todo.txt\n", diff_summary["preview"])

    def test_file_write_returns_diff_summary_for_overwrite(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            guard = WorkspacePathGuard(temp_dir)
            path = Path(temp_dir) / "notes.txt"
            path.write_text("old\nkeep\n", encoding="utf-8")

            result = FileWriteTool(guard).invoke(
                {
                    "path": "notes.txt",
                    "content": "new\nkeep\n",
                    "mode": "overwrite",
                }
            )

            diff_summary = result.data["diff_summary"]
            self.assertEqual(diff_summary["operation"], "overwrite")
            self.assertEqual(diff_summary["added_lines"], 1)
            self.assertEqual(diff_summary["removed_lines"], 1)
            self.assertEqual(diff_summary["risk_level"], "medium")
            self.assertIn("-old", diff_summary["preview"])
            self.assertIn("+new", diff_summary["preview"])
            self.assertIn("--- a/notes.txt\n+++ b/notes.txt\n", diff_summary["preview"])
            self.assertEqual(result.metadata["risk_level"], "medium")

    def test_file_write_returns_diff_summary_for_append(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            guard = WorkspacePathGuard(temp_dir)
            path = Path(temp_dir) / "notes.txt"
            path.write_text("old\n", encoding="utf-8")

            result = FileWriteTool(guard).invoke(
                {
                    "path": "notes.txt",
                    "content": "new\n",
                    "mode": "append",
                }
            )

            diff_summary = result.data["diff_summary"]
            self.assertEqual(diff_summary["operation"], "append")
            self.assertEqual(diff_summary["added_lines"], 1)
            self.assertEqual(diff_summary["removed_lines"], 0)
            self.assertEqual(diff_summary["new_bytes"], len("old\nnew\n".encode("utf-8")))

    def test_file_diff_previews_without_writing(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            guard = WorkspacePathGuard(temp_dir)
            path = Path(temp_dir) / "notes.txt"
            path.write_text("old\nkeep\n", encoding="utf-8")

            result = FileDiffTool(guard).invoke(
                {
                    "path": "notes.txt",
                    "new_content": "new\nkeep\n",
                    "mode": "overwrite",
                }
            )

            self.assertTrue(result.success)
            self.assertIn("-old", result.content)
            self.assertIn("+new", result.content)
            self.assertEqual(path.read_text(encoding="utf-8"), "old\nkeep\n")
            self.assertEqual(result.data["diff_summary"]["operation"], "overwrite")

    def test_file_edit_replaces_single_occurrence(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            guard = WorkspacePathGuard(temp_dir)
            path = Path(temp_dir) / "app.py"
            path.write_text("def run():\n    return 1\n", encoding="utf-8")

            result = FileEditTool(guard).invoke(
                {
                    "path": "app.py",
                    "old_string": "    return 1\n",
                    "new_string": "    return 2\n",
                }
            )

            self.assertEqual(
                path.read_text(encoding="utf-8"), "def run():\n    return 2\n"
            )
            self.assertEqual(result.data["occurrences"], 1)
            self.assertEqual(result.data["replaced"], 1)
            self.assertTrue(result.data["changed"])
            self.assertIn("已编辑文件", result.content)
            diff_summary = result.data["diff_summary"]
            self.assertEqual(diff_summary["added_lines"], 1)
            self.assertEqual(diff_summary["removed_lines"], 1)
            self.assertEqual(diff_summary["risk_level"], "medium")

    def test_file_edit_is_registered_as_local_write_tool(self):
        registry = build_default_registry()
        tool = registry.get("file_edit")

        self.assertEqual(tool.permission.value, "local_write")

    def test_file_edit_missing_old_string_reports_not_found(self):
        """未命中要报错且不动文件（含"照抄了 file_read 行号前缀"这一常见误用）。"""
        with tempfile.TemporaryDirectory() as temp_dir:
            guard = WorkspacePathGuard(temp_dir)
            path = Path(temp_dir) / "app.py"
            path.write_text("alpha\nbeta\n", encoding="utf-8")

            with self.assertRaisesRegex(ToolError, "未找到 old_string"):
                FileEditTool(guard).invoke(
                    {"path": "app.py", "old_string": "gamma", "new_string": "delta"}
                )
            # 行号前缀是 file_read 的呈现格式，不是文件正文：必须同样报未找到。
            with self.assertRaisesRegex(ToolError, "未找到 old_string"):
                FileEditTool(guard).invoke(
                    {"path": "app.py", "old_string": "2: beta", "new_string": "delta"}
                )

            self.assertEqual(path.read_text(encoding="utf-8"), "alpha\nbeta\n")

    def test_file_edit_ambiguous_match_requires_replace_all(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            guard = WorkspacePathGuard(temp_dir)
            path = Path(temp_dir) / "app.py"
            path.write_text("value = 1\nvalue = 1\n", encoding="utf-8")

            with self.assertRaisesRegex(ToolError, "命中 2 处"):
                FileEditTool(guard).invoke(
                    {"path": "app.py", "old_string": "value = 1", "new_string": "value = 2"}
                )
            # 报错后文件不动（绝不静默替换第一处）。
            self.assertEqual(
                path.read_text(encoding="utf-8"), "value = 1\nvalue = 1\n"
            )

            result = FileEditTool(guard).invoke(
                {
                    "path": "app.py",
                    "old_string": "value = 1",
                    "new_string": "value = 2",
                    "replace_all": True,
                }
            )

            self.assertEqual(
                path.read_text(encoding="utf-8"), "value = 2\nvalue = 2\n"
            )
            self.assertEqual(result.data["occurrences"], 2)
            self.assertEqual(result.data["replaced"], 2)

    def test_file_edit_empty_new_string_deletes_text(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            guard = WorkspacePathGuard(temp_dir)
            path = Path(temp_dir) / "notes.txt"
            path.write_text("keep\ndrop me\nkeep\n", encoding="utf-8")

            FileEditTool(guard).invoke(
                {"path": "notes.txt", "old_string": "drop me\n", "new_string": ""}
            )

            self.assertEqual(path.read_text(encoding="utf-8"), "keep\nkeep\n")

    def test_file_edit_rejects_empty_old_string(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            guard = WorkspacePathGuard(temp_dir)
            (Path(temp_dir) / "notes.txt").write_text("alpha", encoding="utf-8")

            with self.assertRaisesRegex(ToolError, "old_string 不能为空"):
                FileEditTool(guard).invoke(
                    {"path": "notes.txt", "old_string": "", "new_string": "x"}
                )

    def test_file_edit_missing_file_points_to_file_write(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            guard = WorkspacePathGuard(temp_dir)

            with self.assertRaisesRegex(ToolError, "新建文件请用 file_write"):
                FileEditTool(guard).invoke(
                    {"path": "new.py", "old_string": "a", "new_string": "b"}
                )

    def test_file_edit_noop_when_text_unchanged(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            guard = WorkspacePathGuard(temp_dir)
            (Path(temp_dir) / "notes.txt").write_text("alpha\n", encoding="utf-8")

            result = FileEditTool(guard).invoke(
                {"path": "notes.txt", "old_string": "alpha", "new_string": "alpha"}
            )

            self.assertFalse(result.data["changed"])
            self.assertIn("未发生改动", result.content)

    def test_file_edit_rejects_protected_path(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            env_path = Path(temp_dir) / ".env"
            env_path.write_text("SECRET=value\n", encoding="utf-8")
            guard = WorkspacePathGuard(temp_dir, protected_paths=[".env"])

            with self.assertRaisesRegex(ToolError, "路径受保护"):
                FileEditTool(guard).invoke(
                    {"path": ".env", "old_string": "value", "new_string": "x"}
                )

            self.assertEqual(env_path.read_text(encoding="utf-8"), "SECRET=value\n")

    def test_file_edit_preserves_crlf_newlines(self):
        """只改一行不能把整份文件的行尾都变掉（否则 diff 会显示"全文件已改"）。"""
        with tempfile.TemporaryDirectory() as temp_dir:
            guard = WorkspacePathGuard(temp_dir)
            path = Path(temp_dir) / "win.txt"
            path.write_bytes("alpha\r\nbeta\r\ngamma\r\n".encode("utf-8"))

            FileEditTool(guard).invoke(
                {"path": "win.txt", "old_string": "beta\n", "new_string": "BETA\n"}
            )

            self.assertEqual(
                path.read_bytes(), "alpha\r\nBETA\r\ngamma\r\n".encode("utf-8")
            )

    def test_file_edit_refuses_non_utf8_file(self):
        """读-改-写路径上不容错解码：非 UTF-8 文件必须拒绝改写而不是静默损坏。"""
        with tempfile.TemporaryDirectory() as temp_dir:
            guard = WorkspacePathGuard(temp_dir)
            path = Path(temp_dir) / "gbk.txt"
            path.write_bytes("中文\n".encode("gbk"))

            with self.assertRaisesRegex(ToolError, "不是合法 UTF-8"):
                FileEditTool(guard).invoke(
                    {"path": "gbk.txt", "old_string": "中文", "new_string": "英文"}
                )

            self.assertEqual(path.read_bytes(), "中文\n".encode("gbk"))

    def test_file_tool_rejects_path_outside_workspace(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            with self.assertRaisesRegex(ToolError, "路径超出工作区"):
                FileReadTool(WorkspacePathGuard(temp_dir)).invoke(
                    {"path": "../outside.txt"}
                )

    def test_file_write_rejects_protected_path(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            guard = WorkspacePathGuard(temp_dir, protected_paths=[".env"])
            with self.assertRaisesRegex(ToolError, "路径受保护"):
                FileWriteTool(guard).invoke(
                    {"path": ".env", "content": "SECRET=value"}
                )

    def test_file_read_rejects_protected_read_path(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            env_path = Path(temp_dir) / ".env"
            env_path.write_text("SECRET=value", encoding="utf-8")
            guard = WorkspacePathGuard(temp_dir, protected_read_paths=[".env"])

            with self.assertRaisesRegex(ToolError, "路径受保护，不能读取"):
                FileReadTool(guard).invoke({"path": ".env"})

    def test_file_write_respects_allowed_write_roots(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            guard = WorkspacePathGuard(
                temp_dir,
                allowed_read_roots=["."],
                allowed_write_roots=["docs"],
            )
            with self.assertRaisesRegex(ToolError, "路径不在允许的write根目录内"):
                FileWriteTool(guard).invoke(
                    {"path": "src/app.py", "content": "print('x')"}
                )

    @unittest.skipIf(
        os.name == "nt",
        "Windows 创建符号链接需要开发者模式/管理员权限，测试环境不可用。",
    )
    def test_file_tool_rejects_symlink_outside_workspace(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            outside_dir = Path(temp_dir).parent
            link = Path(temp_dir) / "outside-link"
            link.symlink_to(outside_dir)

            with self.assertRaisesRegex(ToolError, "路径超出工作区"):
                FileReadTool(WorkspacePathGuard(temp_dir)).invoke(
                    {"path": "outside-link"}
                )


class CommandToolsTest(unittest.TestCase):
    def test_read_only_command_executes_via_read_path(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            result = CommandTool(WorkspacePathGuard(temp_dir)).invoke(
                {"command": PWD_COMMAND}
            )

            self.assertTrue(result.success)
            self.assertEqual(result.data["exit_code"], 0)
            self.assertIn(temp_dir, result.data["stdout"])

    def test_write_command_is_classified_local_write_not_read_only(self):
        # 旧设计里"读工具拒绝写命令"；合并后风险由分级器计算——mkdir 落在
        # LOCAL_WRITE 档（自动执行），只有破坏性命令才需要确认。
        self.assertIs(
            CommandTool().permission_for({"command": "mkdir created_dir"}),
            ToolPermission.LOCAL_WRITE,
        )

    def test_read_only_command_supports_shell_operators(self):
        result = CommandTool(WorkspacePathGuard(".")).invoke(
            {"command": "ls -d tests 2>&1 || echo missing"}
        )

        self.assertTrue(result.success)
        self.assertEqual(result.data["exit_code"], 0)

    def test_read_only_command_allows_semicolon_and_devnull(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            result = CommandTool(WorkspacePathGuard(temp_dir)).invoke(
                {"command": f"{PWD_COMMAND}{SEQUENCE_SEPARATOR}echo ok"}
            )

            self.assertTrue(result.success)
            self.assertIn(temp_dir, result.data["stdout"])
            self.assertIn("ok", result.data["stdout"])

    def test_read_only_command_allows_devnull_on_missing_directory(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            result = CommandTool(WorkspacePathGuard(temp_dir)).invoke(
                {"command": f"cd missing_dir 2>{NULL_SINK}{SEQUENCE_SEPARATOR}{PWD_COMMAND}"}
            )

            self.assertTrue(result.success)
            self.assertIn(temp_dir, result.data["stdout"])

    # ---------- 前导 `cd <目录> &&`：由"良性链式"降级为受校验的 cwd（2026-10） ----------

    def _last_stdout_line(self, result) -> str:
        lines = [line for line in str(result.data["stdout"]).splitlines() if line.strip()]
        return lines[-1].strip() if lines else ""

    def test_python_run_leading_cd_sets_cwd(self):
        """`cd <子目录> && python ...` 在 LOCAL_WRITE 档即可用。

        改造前这里没有出口：python_run 拒绝 `&&` 并提示"改用 command_write/
        command_danger"，而那两个又拒绝 Python 命令，模型只能升级到 DESTRUCTIVE 档
        （真跑实测：基线 5 轮里 command_danger 被调 21 次，19 次是这种良性命令）。
        """
        with tempfile.TemporaryDirectory() as temp_dir:
            sub = Path(temp_dir) / "pkg"
            sub.mkdir()
            result = PythonRunTool(WorkspacePathGuard(temp_dir)).invoke(
                {
                    "command": (
                        f'cd pkg && "{sys.executable}" -c '
                        '"import os;print(os.getcwd())"'
                    )
                }
            )

            self.assertTrue(result.success)
            self.assertEqual(result.data["exit_code"], 0)
            # cwd 真的落到子目录里，而不是把 cd 原样交给 shell 白跑一条。
            self.assertEqual(Path(self._last_stdout_line(result)).resolve(), sub.resolve())

    def test_command_write_leading_cd_changes_shell_cwd(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            (Path(temp_dir) / "pkg").mkdir()
            result = CommandTool(WorkspacePathGuard(temp_dir)).invoke(
                {"command": "cd pkg && mkdir made"}
            )

            self.assertTrue(result.success)
            self.assertEqual(result.data["exit_code"], 0)
            # 相对路径落在 cd 指定的目录下。
            self.assertTrue((Path(temp_dir) / "pkg" / "made").is_dir())

    def test_leading_cd_chain_resolves_nested_directory(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            nested = Path(temp_dir) / "pkg" / "inner"
            nested.mkdir(parents=True)
            result = PythonRunTool(WorkspacePathGuard(temp_dir)).invoke(
                {
                    "command": (
                        f'cd pkg && cd inner && "{sys.executable}" -c '
                        '"import os;print(os.getcwd())"'
                    )
                }
            )

            self.assertEqual(Path(self._last_stdout_line(result)).resolve(), nested.resolve())

    def test_leading_cd_escaping_workspace_is_rejected(self):
        """cd 只是"换 cwd"，不是绕过路径守卫的通道。"""
        with tempfile.TemporaryDirectory() as temp_dir:
            with self.assertRaisesRegex(ToolError, "超出工作区"):
                PythonRunTool(WorkspacePathGuard(temp_dir)).invoke(
                    {"command": f'cd ../.. && "{sys.executable}" -c "print(1)"'}
                )
            with self.assertRaisesRegex(ToolError, "超出工作区"):
                CommandTool(WorkspacePathGuard(temp_dir)).invoke(
                    {"command": "cd ../.. && mkdir escaped"}
                )

    def test_leading_cd_missing_directory_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            with self.assertRaisesRegex(ToolError, "目录不存在"):
                PythonRunTool(WorkspacePathGuard(temp_dir)).invoke(
                    {"command": f'cd nope_dir && "{sys.executable}" -c "print(1)"'}
                )

    def test_leading_cd_without_command_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            with self.assertRaisesRegex(ToolError, "没有要执行的命令"):
                PythonRunTool(WorkspacePathGuard(temp_dir)).invoke(
                    {"command": "cd . &&"}
                )

    # ---------- 未加引号的绝对解释器路径必须被认出是 Python 命令（2026-10 修复） ----------

    @unittest.skipUnless(IS_WINDOWS, "反斜杠路径只在 Windows 上出现")
    def test_windows_style_path_keeps_backslashes(self):
        """shlex 的 POSIX 规则会把 `C:\\a\\b\\python.exe` 拆成 `C:abpython.exe`。"""
        tokens = _split_command_tokens(r"C:\tools\py\python.exe -m unittest")

        self.assertEqual(tokens[0], r"C:\tools\py\python.exe")
        self.assertEqual(tokens[1:], ["-m", "unittest"])

    def test_unquoted_interpreter_path_is_routed_as_python_command(self):
        """未加引号的解释器路径必须被认出是 Python 命令（2026-10 修复的延续）。

        修复前（Windows）反斜杠被吃掉 → 认不出 Python 前导 → 经危险档执行并触发
        确认暂停，整个自主编排当场卡死。合并后分级器按归一化后的前导名判
        LOCAL_WRITE，写入路径改道 argv 直投执行——不再有"确认卡死"或"绕过"。
        """
        with tempfile.TemporaryDirectory() as temp_dir:
            result = CommandTool(WorkspacePathGuard(temp_dir)).invoke(
                {"command": f'{sys.executable} -c "print(1)"'}
            )

            self.assertTrue(result.success)
            self.assertEqual(result.data["exit_code"], 0)
        self.assertIs(
            CommandTool().permission_for(
                {"command": f"{sys.executable} -c print(1)"}
            ),
            ToolPermission.LOCAL_WRITE,
        )

    def test_python_run_maps_python_to_python3_when_python_is_missing(self):
        real_which = shutil.which
        python3 = real_which("python3")
        if not python3:
            self.skipTest("python3 is required for this test")

        def fake_which(command: str) -> str | None:
            if command == "python":
                return None
            if command == "python3":
                return python3
            return real_which(command)

        with patch("agent_tools.command_tools.shutil.which", side_effect=fake_which):
            result = PythonRunTool().invoke(
                {"command": "python -c 'print(\"ok\")'"}
            )

        self.assertTrue(result.success)
        self.assertIn("ok", result.content)

    def test_command_routes_python_command(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            result = CommandTool(WorkspacePathGuard(temp_dir)).invoke(
                {"command": "python3 -c 'print(\"ok\")'"}
            )

            self.assertTrue(result.success)
            self.assertIn("ok", result.content)

    def test_python_command_is_classified_local_write(self):
        # Python 命令不再被"读档拒绝"：分级器判 LOCAL_WRITE（写入路径改道
        # argv 直投执行），破坏性判定只属于命令内容里的危险动作。
        self.assertIs(
            CommandTool().permission_for({"command": "python3 -c 'print(1)'"}),
            ToolPermission.LOCAL_WRITE,
        )

    def test_python_run_rejects_non_python_command(self):
        # 路线 A：python_run 只跑代码；非 Python 命令明确拒绝并指向 command，
        # 不再静默改道（"工具名=工具职责"必须可预测）。
        with self.assertRaisesRegex(ToolError, "command"):
            PythonRunTool().invoke({"command": "git --version"})

    def test_python_run_still_rejects_dangerous_command(self):
        with self.assertRaises(ToolError):
            PythonRunTool().invoke({"command": "rm -rf /tmp/should-not-run"})

    def test_command_write_allows_local_write_command(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            result = CommandTool(WorkspacePathGuard(temp_dir)).invoke(
                {"command": CREATE_FILE_TEMPLATE.format(name="created.txt")}
            )

            self.assertTrue(result.success)
            self.assertTrue((Path(temp_dir) / "created.txt").exists())

    def test_python_run_reports_nonzero_exit_as_completed_with_output(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            result = PythonRunTool(WorkspacePathGuard(temp_dir)).invoke(
                {
                    "command": "python3 -c 'import sys; print(\"bad\"); sys.exit(3)'",
                }
            )

            self.assertTrue(result.success)
            self.assertIsNone(result.error)
            self.assertEqual(result.data["exit_code"], 3)
            self.assertIn("bad", result.content)
            self.assertIn("bad", result.data["stdout"])

    def test_command_rejects_cwd_parameter(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            guard = WorkspacePathGuard(temp_dir)
            with self.assertRaises(ToolParameterError):
                CommandTool(guard).invoke({"command": "pwd", "cwd": ".."})

    def test_command_respects_allowed_write_roots(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            docs_dir = Path(temp_dir) / "docs"
            docs_dir.mkdir()
            guard = WorkspacePathGuard(
                temp_dir,
                allowed_read_roots=["."],
                allowed_write_roots=["."],
            )

            ok = CommandTool(guard).invoke(
                {"command": CREATE_FILE_TEMPLATE.format(name="docs/created.txt")}
            )
            self.assertTrue(ok.success)
            self.assertTrue((docs_dir / "created.txt").exists())


class CommandRiskClassifierTest(unittest.TestCase):
    """路线 A 的核心语义：风险档由命令内容计算（策略侧），不由模型选工具。"""

    def setUp(self) -> None:
        self.tool = CommandTool()
        self.registry = build_default_registry()
        self.policy = ToolPermissionPolicy(
            ToolPolicyConfig(
                auto_allow_permissions=["read_only", "local_write"],
                auto_allow_tools=[],
                auto_deny_tools=[],
                require_confirmation_tools=[],
            )
        )

    def _decision(self, command: str, policy: ToolPermissionPolicy | None = None):
        call = ToolCall(tool_name="command", arguments={"command": command})
        return (policy or self.policy).allow(
            call, registry=self.registry, user_message=""
        )

    def test_read_only_command_is_auto_allowed(self):
        decision = self._decision("git status")
        self.assertTrue(decision.allowed)
        self.assertFalse(decision.requires_confirmation)

    def test_local_write_command_is_auto_allowed(self):
        decision = self._decision("npm test")
        self.assertTrue(decision.allowed)
        self.assertFalse(decision.requires_confirmation)

    def test_destructive_command_requires_confirmation(self):
        decision = self._decision("rm -rf build")
        self.assertFalse(decision.allowed)
        self.assertTrue(decision.requires_confirmation)

    def test_git_rewrite_subcommand_requires_confirmation(self):
        decision = self._decision("git push origin main")
        self.assertFalse(decision.allowed)
        self.assertTrue(decision.requires_confirmation)

    def test_shell_spawner_requires_confirmation(self):
        decision = self._decision("cmd /c del build")
        self.assertFalse(decision.allowed)
        self.assertTrue(decision.requires_confirmation)

    def test_mixed_chain_escalates_to_destructive(self):
        # 良性前导（cd）+ 危险尾段（rm）：整体进破坏性档，确认后原样执行，
        # 不再出现"良性链被逼进危险档"与"Python 段被拒"的死循环。
        decision = self._decision("cd sub && rm -rf build")
        self.assertFalse(decision.allowed)
        self.assertTrue(decision.requires_confirmation)

    def test_unparseable_command_is_conservatively_destructive(self):
        self.assertIs(
            self.tool.permission_for({"command": ""}),
            ToolPermission.DESTRUCTIVE,
        )
        self.assertIs(
            self.tool.permission_for({"command": "ls\nrm -rf x"}),
            ToolPermission.DESTRUCTIVE,
        )
        self.assertIs(
            _classify_shell_command(""),
            ToolPermission.DESTRUCTIVE,
        )

    def test_auto_allow_tools_opt_out_of_confirmation(self):
        trusting = ToolPermissionPolicy(
            ToolPolicyConfig(
                auto_allow_permissions=["read_only"],
                auto_allow_tools=["command"],
                auto_deny_tools=[],
                require_confirmation_tools=[],
            )
        )
        decision = self._decision("rm -rf build", trusting)
        self.assertTrue(decision.allowed)

    def test_auto_deny_wins_over_everything(self):
        denying = ToolPermissionPolicy(
            ToolPolicyConfig(
                auto_allow_permissions=["read_only", "local_write"],
                auto_allow_tools=["command"],
                auto_deny_tools=["command"],
                require_confirmation_tools=[],
            )
        )
        decision = self._decision("git status", denying)
        self.assertFalse(decision.allowed)
        self.assertFalse(decision.requires_confirmation)


class NumericParamValidationTest(unittest.TestCase):
    """数值参数快速失败（2026-11 跨工具共性修复）：越界报错并注明合法区间。

    修复前：`limit=0` / 负数 / 超上限被各工具静默钳回默认值或边界，模型不知道
    参数没有生效（探针实测至少 7 个工具中招）。
    """

    def test_require_int_range_bounds(self):
        self.assertEqual(require_int_range("limit", 1, minimum=1, maximum=50), 1)
        self.assertEqual(require_int_range("max_entries", 7, minimum=1), 7)
        with self.assertRaisesRegex(ToolError, "limit"):
            require_int_range("limit", 0, minimum=1, maximum=50)
        with self.assertRaisesRegex(ToolError, "1..50"):
            require_int_range("limit", 100, minimum=1, maximum=50)
        with self.assertRaisesRegex(ToolError, ">= 1"):
            require_int_range("max_entries", -3, minimum=1)

    def test_git_log_limit_fails_fast(self):
        tool = build_default_registry().get("git_log")
        with self.assertRaisesRegex(ToolError, "1..50"):
            tool.invoke({"limit": 0})
        with self.assertRaisesRegex(ToolError, "1..50"):
            tool.invoke({"limit": 100})

    def test_trace_list_limit_fails_fast(self):
        with self.assertRaisesRegex(ToolError, ">= 1"):
            TraceListTool().invoke({"limit": -3})

    def test_web_search_max_results_fails_fast(self):
        # 越界在 provider 之前被拦下：不会发起网络请求。
        tool = build_default_registry().get("web_search")
        with self.assertRaisesRegex(ToolError, "1..10"):
            tool.invoke({"query": "probe", "max_results": 0})

    def test_file_list_max_entries_fails_fast(self):
        with self.assertRaisesRegex(ToolError, ">= 1"):
            FileListTool().invoke({"max_entries": 0})


class OutputTruncationContractTest(unittest.TestCase):
    """截断统一契约（2026-11 跨工具共性修复）：行边界收口 + 显式标记带原始长度。"""

    def test_short_text_untouched(self):
        text, truncated = truncate_for_output("abc", 100)
        self.assertEqual(text, "abc")
        self.assertFalse(truncated)

    def test_cut_prefers_line_boundary_when_budget_survives(self):
        # 两行都能装进预算：退到换行处，展示完整行而不是把第二行拦腰切断。
        text = "a" * 40 + "\n" + "b" * 40 + "\n" + "c" * 40
        out, truncated = truncate_for_output(text, 100)
        self.assertTrue(truncated)
        self.assertIn("a" * 40 + "\n" + "b" * 40 + "\n", out)
        self.assertFalse(out.startswith("a" * 40 + "\n" + "b" * 39 + "\n...["))
        self.assertIn("已截断", out)
        self.assertIn("原始共", out)

    def test_tiny_first_line_falls_back_to_hard_cut(self):
        # 首行极短、第二行超预算：退到行边界只会展示 6 个字符（信息量归零），
        # 此时行内硬切才是正确取舍（回退仅在"至少保住一半预算"时发生）——
        # 硬切保留的是前 100 个字符（含首行与其后的长行前缀）。
        text = "line1\n" + "x" * 300
        out, truncated = truncate_for_output(text, 100)
        self.assertTrue(truncated)
        self.assertTrue(out.startswith("line1\n" + "x" * 94))
        self.assertIn("已截断", out)

    def test_long_single_line_hard_cut_with_marker(self):
        # 单行本身超预算：行内硬切是唯一选择，但标记必须说明截断了。
        out, truncated = truncate_for_output("y" * 300, 100)
        self.assertTrue(truncated)
        self.assertEqual(len(out.splitlines()[0]), 100)
        self.assertIn("已截断", out)

    def test_zero_budget_means_no_truncation_is_not_supported(self):
        # 修一之后字符预算由 require_int_range 保证 >= 1；helper 对 <=0 的
        # 兜底行为保持"不截断"（不新增语义）。
        text, truncated = truncate_for_output("abc", 0)
        self.assertEqual(text, "abc")
        self.assertFalse(truncated)


class StructuredFailureTest(unittest.TestCase):
    """失败返回结构统一（2026-11 跨工具共性修复）：error_code 可机读。

    修复前：失败常只有一段中文文案，下游（验证策略 / GUI / 模型自身）想区分
    "参数写错"与"执行失败"只能解析自然语言。
    """

    def setUp(self) -> None:
        self.registry = build_default_registry()

    def test_registry_encodes_unknown_tool(self):
        result = self.registry.invoke("no_such_tool_xyz", {})
        self.assertFalse(result.success)
        self.assertEqual(result.data["error_code"], "unknown_tool")

    def test_registry_encodes_invalid_arguments(self):
        # 缺必填参数 → ToolParameterError → invalid_arguments（改参数即可重试）。
        result = self.registry.invoke("command", {})
        self.assertFalse(result.success)
        self.assertEqual(result.data["error_code"], "invalid_arguments")

    def test_registry_encodes_tool_error(self):
        result = self.registry.invoke("command", {"command": "ls\nrm -rf x"})
        self.assertFalse(result.success)
        self.assertEqual(result.data["error_code"], "tool_error")

    def test_calc_failure_carries_error_code_and_expression(self):
        # 经 registry.invoke：ToolError 携带的 data 并进失败观测（机读字段），
        # error 文案保持人话——两者都来自同一个 raise 出口。
        result = self.registry.invoke("calc", {"expression": "1/0"})
        self.assertFalse(result.success)
        self.assertEqual(result.data["error_code"], "calc_error")
        self.assertEqual(result.data["expression"], "1/0")
        self.assertIn("除零", result.error)

    def test_calc_success_shape_unchanged(self):
        result = self.registry.get("calc").invoke({"expression": "1+1"})
        self.assertTrue(result.success)
        self.assertIsNone(result.data.get("error_code"))


class GitToolsTest(unittest.TestCase):
    def test_git_status_and_diff_are_read_only(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            repo = Path(temp_dir)
            self.run_git(repo, "init")
            (repo / "notes.txt").write_text("old\n", encoding="utf-8")
            self.run_git(repo, "add", "notes.txt")
            self.run_git(
                repo,
                "-c",
                "user.name=Test",
                "-c",
                "user.email=test@example.com",
                "commit",
                "-m",
                "initial",
            )
            (repo / "notes.txt").write_text("new\n", encoding="utf-8")

            guard = WorkspacePathGuard(repo)
            status = GitStatusTool(guard).invoke({})
            diff = GitDiffTool(guard).invoke({"path": "notes.txt"})

            self.assertTrue(status.success)
            self.assertIn("M notes.txt", status.content)
            self.assertTrue(diff.success)
            self.assertIn("-old", diff.content)
            self.assertIn("+new", diff.content)
            self.assertFalse(diff.data["staged"])

    def test_git_diff_accepts_null_optional_path(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            repo = Path(temp_dir)
            self.run_git(repo, "init")
            (repo / "notes.txt").write_text("old\n", encoding="utf-8")
            self.run_git(repo, "add", "notes.txt")
            self.commit(repo, "initial")
            (repo / "notes.txt").write_text("new\n", encoding="utf-8")

            result = GitDiffTool(WorkspacePathGuard(repo)).invoke({"path": None})

            self.assertTrue(result.success)
            self.assertIn("-old", result.content)
            self.assertIn("+new", result.content)
            self.assertIsNone(result.data["path"])

    def test_git_diff_can_include_untracked_text_files(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            repo = Path(temp_dir)
            self.run_git(repo, "init")
            (repo / "new.txt").write_text("alpha\nbeta\n", encoding="utf-8")

            result = GitDiffTool(WorkspacePathGuard(repo)).invoke(
                {"include_untracked": True}
            )

            self.assertTrue(result.success)
            self.assertIn("+++ new.txt", result.content)
            self.assertIn("+alpha", result.content)
            self.assertEqual(result.data["untracked_files"][0]["path"], "new.txt")
            self.assertEqual(result.data["skipped_untracked_files"], [])

    def test_git_diff_untracked_respects_path_filter(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            repo = Path(temp_dir)
            self.run_git(repo, "init")
            (repo / "docs").mkdir()
            (repo / "src").mkdir()
            (repo / "docs" / "note.txt").write_text("doc\n", encoding="utf-8")
            (repo / "src" / "app.py").write_text("print('x')\n", encoding="utf-8")

            result = GitDiffTool(WorkspacePathGuard(repo)).invoke(
                {"path": "docs", "include_untracked": True}
            )

            self.assertTrue(result.success)
            self.assertIn("+++ docs/note.txt", result.content)
            self.assertNotIn("src/app.py", result.content)
            self.assertEqual(
                [item["path"] for item in result.data["untracked_files"]],
                ["docs/note.txt"],
            )

    def test_git_diff_skips_binary_and_large_untracked_files(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            repo = Path(temp_dir)
            self.run_git(repo, "init")
            (repo / "binary.bin").write_bytes(b"a\x00b")
            (repo / "large.txt").write_text("x" * 20, encoding="utf-8")

            result = GitDiffTool(WorkspacePathGuard(repo)).invoke(
                {
                    "include_untracked": True,
                    "max_untracked_file_chars": 5,
                }
            )

            self.assertTrue(result.success)
            self.assertEqual(result.data["untracked_files"], [])
            skipped = {item["path"]: item["reason"] for item in result.data["skipped_untracked_files"]}
            self.assertIn("binary.bin", skipped)
            self.assertIn("large.txt", skipped)
            self.assertTrue(result.data["truncated"])

    def test_git_log_show_and_branch_are_read_only(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            repo = Path(temp_dir)
            self.run_git(repo, "init")
            (repo / "notes.txt").write_text("one\n", encoding="utf-8")
            self.run_git(repo, "add", "notes.txt")
            self.commit(repo, "first")
            (repo / "notes.txt").write_text("two\n", encoding="utf-8")
            self.run_git(repo, "add", "notes.txt")
            self.commit(repo, "second")
            self.run_git(repo, "branch", "feature/test")

            guard = WorkspacePathGuard(repo)
            log = GitLogTool(guard).invoke({"limit": 2})
            show = GitShowTool(guard).invoke({"revision": "HEAD", "stat_only": True})
            branch = GitBranchTool(guard).invoke({})

            self.assertTrue(log.success)
            self.assertEqual(len(log.data["commits"]), 2)
            self.assertEqual(log.data["commits"][0]["subject"], "second")
            self.assertIn("first", log.content)
            self.assertTrue(show.success)
            self.assertIn("second", show.content)
            self.assertEqual(show.data["revision"], "HEAD")
            self.assertTrue(branch.success)
            self.assertTrue(branch.data["current_branch"])
            self.assertIn("feature/test", [item["name"] for item in branch.data["branches"]])

    def test_git_diff_rejects_path_outside_workspace(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            guard = WorkspacePathGuard(temp_dir)
            with self.assertRaisesRegex(ToolError, "路径超出工作区"):
                GitDiffTool(guard).invoke({"path": "../outside.txt"})

    def run_git(self, cwd: Path, *args: str) -> None:
        completed = subprocess.run(
            ["git", *args],
            cwd=str(cwd),
            capture_output=True,
            text=True,
            check=False,
        )
        if completed.returncode != 0:
            self.fail(completed.stderr or completed.stdout)

    def commit(self, cwd: Path, message: str) -> None:
        self.run_git(
            cwd,
            "-c",
            "user.name=Test",
            "-c",
            "user.email=test@example.com",
            "commit",
            "-m",
            message,
        )


class TaskToolsTest(unittest.TestCase):
    def test_trace_list_and_show_read_trace_jsonl(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            trace_path = Path(temp_dir) / "trace.jsonl"
            trace_path.write_text(
                "\n".join(
                    [
                        json.dumps(
                            {
                                "trace_id": "trace-one",
                                "timestamp": "2026-08-11T00:00:00+00:00",
                                "user_message": "first request",
                                "selected_tools": ["echo"],
                                "selected_skills": [],
                                "tool_plan": {
                                    "needs_tools": True,
                                    "categories": ["debug"],
                                    "keywords": ["echo"],
                                    "reason": "needs echo",
                                },
                                "tool_calls": [
                                    {
                                        "tool_name": "echo",
                                        "status": "executed",
                                        "success": True,
                                    }
                                ],
                                "stop_reason": "final_response",
                                "final_response": "first done",
                            },
                            ensure_ascii=False,
                        ),
                        json.dumps(
                            {
                                "event_type": "mediator_postprocess",
                                "timestamp": "2026-08-11T00:00:01+00:00",
                                "agent_trace_id": "trace-one",
                            },
                            ensure_ascii=False,
                        ),
                    ]
                )
                + "\n",
                encoding="utf-8",
            )

            listed = TraceListTool(
                AgentTraceStore(Path(temp_dir) / "missing.jsonl")
            ).invoke({"limit": 1})
            self.assertIn("暂无 Agent trace", listed.content)

            registry = build_default_registry(trace_log_path=trace_path)
            list_result = registry.invoke("trace_list", {"limit": 5})
            show_result = registry.invoke("trace_show", {"trace_id": "trace-one"})
            last_result = registry.invoke("trace_show", {})
            missing_result = registry.invoke("trace_show", {"trace_id": "unknown"})

            self.assertTrue(list_result.success)
            self.assertIn("trace-one", list_result.content)
            self.assertEqual(list_result.data["traces"][0]["trace_id"], "trace-one")
            self.assertTrue(show_result.success)
            self.assertIn("Agent trace: trace-one", show_result.content)
            self.assertIn("mediator_postprocess", show_result.content)
            self.assertEqual(show_result.data["trace"]["linked_event_count"], 1)
            self.assertIn("Agent trace: trace-one", last_result.content)
            self.assertIn("找不到 Agent trace：unknown", missing_result.content)

    def test_log_format_turns_jsonl_logs_into_readable_text(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            log_path = Path(temp_dir) / "logs.jsonl"
            log_path.write_text(
                "\n".join(
                    [
                        json.dumps(
                            {
                                "trace_id": "trace-one",
                                "timestamp": "2026-08-11T00:00:00+00:00",
                                "user_message": "run task",
                                "selected_tools": ["file_write"],
                                "selected_skills": ["create-skill"],
                                "tool_calls": [
                                    {
                                        "tool_name": "file_write",
                                        "status": "executed",
                                        "success": True,
                                        "intent": "创建文件",
                                    }
                                ],
                                "stop_reason": "final_response",
                                "final_response": "done",
                            },
                            ensure_ascii=False,
                        ),
                        json.dumps(
                            {
                                "timestamp": "2026-08-11T00:00:01+00:00",
                                "provider": "deepseek",
                                "model": "deepseek-v4-flash",
                                "kind": "tool_planning",
                                "labels": {"step": "0"},
                                "user_visible": False,
                                "input_tokens": 10,
                                "output_tokens": 3,
                                "total_tokens": 13,
                                "estimated_total_tokens": 20,
                                "total_cost": "0.001",
                                "currency": "USD",
                            },
                            ensure_ascii=False,
                        ),
                        json.dumps(
                            {
                                "timestamp": "2026-08-11T00:00:02+00:00",
                                "provider": "deepseek",
                                "model": "deepseek-v4-flash",
                                "kind": "agent_tool_or_response",
                                "labels": {"step": "1"},
                                "user_visible": True,
                                "messages": [
                                    {"role": "system", "content": "系统提示"},
                                    {"role": "user", "content": "用户请求"},
                                ],
                                "response_content": "模型回复",
                                "usage": {"total_tokens": 30},
                            },
                            ensure_ascii=False,
                        ),
                    ]
                )
                + "\n",
                encoding="utf-8",
            )

            registry = build_default_registry(
                workspace_root=temp_dir,
                allowed_read_roots=["."],
            )
            result = registry.invoke(
                "log_format",
                {"path": "logs.jsonl", "limit": 3, "max_chars": 120},
            )

            self.assertTrue(result.success)
            self.assertIn("Agent Trace：trace-one", result.content)
            self.assertIn("Cost：tool_planning", result.content)
            self.assertIn("LLM 对话：agent_tool_or_response", result.content)
            self.assertIn("system: 系统提示", result.content)
            self.assertEqual(result.data["record_count"], 3)

    def test_log_format_rejects_path_outside_workspace(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            registry = build_default_registry(
                workspace_root=temp_dir,
                allowed_read_roots=["."],
            )

            result = registry.invoke("log_format", {"path": "../outside.jsonl"})

            self.assertFalse(result.success)
            self.assertIn("路径超出工作区", result.error)


class DefaultRegistryTest(unittest.TestCase):
    def test_default_registry_contains_practical_tools(self):
        tool_names = {tool.name for tool in build_default_registry().list()}

        self.assertIn("file_read", tool_names)
        self.assertIn("file_diff", tool_names)
        self.assertIn("file_write", tool_names)
        self.assertIn("git_status", tool_names)
        self.assertIn("git_diff", tool_names)
        self.assertIn("git_log", tool_names)
        self.assertIn("git_show", tool_names)
        self.assertIn("git_branch", tool_names)
        self.assertIn("command", tool_names)
        self.assertIn("python_run", tool_names)
        # 路线 A：旧三档 + 旧兼容入口不再注册。
        self.assertNotIn("command_read", tool_names)
        self.assertNotIn("command_write", tool_names)
        self.assertNotIn("command_run", tool_names)
        self.assertNotIn("command_danger", tool_names)
        self.assertIn("trace_list", tool_names)
        self.assertIn("trace_show", tool_names)
        self.assertIn("log_format", tool_names)


if __name__ == "__main__":
    unittest.main()
