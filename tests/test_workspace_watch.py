"""工作区外部改动检测（`agent/workspace_watch.py`）的定向测试。

覆盖：

- **非 git 工作区 → 不检测**（`take_snapshot` 返回 None，与"检测过且干净"必须区分开：
  前者是"不知道"，后者是"知道没变"）；
- 真 git 仓库工作区里的窗口差异：新增文件、修改既有脏文件（mtime/大小兜住）、删除文件；
- `unattributed_paths` 的两类豁免：**声明产物**（含"声明的是目录"）与**编排自身账目**
  （产物命名空间 / 进度索引 / 分片 / 锁文件）；
- HEAD 在窗口内移动 → `changed_paths` 报 `moved=True`（调用方据此提示"检测不可靠"）；
- 条目超过上限 → 放弃检测（宁可没有检测，也不要几百行噪声）；
- 路径归一：Windows 反斜杠 / 前导 `./` 必须收敛成 POSIX 相对路径（否则"同一个文件两种
  写法、匹配不上"会变成静默漏报）。

真仓库用例需要 git；没有 git 时按 `skipUnless` **显式跳过**（AGENTS.md 第四节）。
临时仓库只建在 `data/_t12_scratch/`（该目录被 `.gitignore` 忽略，不会污染仓库自身状态），
清理用 `tests.helpers.force_rmtree`——git 在 Windows 上把对象文件置为只读，
`rmtree(ignore_errors=True)` 会**静默留下**整个临时仓库、污染下一个用例。
"""

from __future__ import annotations

import pathlib
import shutil
import subprocess
import tempfile
import time
import unittest
from unittest.mock import patch

from agent.workspace_watch import (
    MAX_ENTRIES,
    changed_paths,
    normalize_relpath,
    take_snapshot,
    unattributed_paths,
)
from tests.helpers import force_rmtree

SCRATCH = pathlib.Path("data") / "_t12_scratch"
HAS_GIT = shutil.which("git") is not None


def _git(repo: pathlib.Path, *args: str) -> None:
    """在临时仓库里跑一条 git 命令（失败即测试失败，不静默）。"""
    completed = subprocess.run(
        ["git", "-C", str(repo), *args],
        capture_output=True,
        check=False,
    )
    if completed.returncode != 0:
        raise AssertionError(
            f"git {' '.join(args)} 失败：{completed.stderr.decode('utf-8', 'replace')}"
        )


def _write(path: pathlib.Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


class NormalizeRelpathTest(unittest.TestCase):
    """路径归一：跨平台比较的统一口径。"""

    def test_windows_separators_and_prefixes(self):
        cases = {
            "app\\db.py": "app/db.py",
            "./app/db.py": "app/db.py",
            "././app\\db.py": "app/db.py",
            "/app/db.py": "app/db.py",
            "app/db.py": "app/db.py",
            "": "",
            None: "",
        }
        for raw, expected in cases.items():
            with self.subTest(raw=raw):
                self.assertEqual(normalize_relpath(raw), expected)


@unittest.skipUnless(HAS_GIT, "需要 git 才能建临时仓库")
class TakeSnapshotTest(unittest.TestCase):
    """真仓库里的快照与差异检测。"""

    def setUp(self) -> None:
        force_rmtree(SCRATCH)
        self.repo = SCRATCH / "repo"
        self.repo.mkdir(parents=True, exist_ok=True)
        _git(self.repo, "init", "-q")
        _write(self.repo / "app.py", "x = 1\n")
        _write(self.repo / ".gitignore", "ignored/\n")
        _git(self.repo, "add", ".")
        _git(
            self.repo,
            "-c",
            "user.email=test@example.com",
            "-c",
            "user.name=test",
            "commit",
            "-qm",
            "init",
        )

    def tearDown(self) -> None:
        force_rmtree(SCRATCH)

    def test_directory_outside_any_repo_is_not_watched(self):
        """不在任何 git 仓库里的工作区 → None（= 不检测），不能伪装成"干净"。"""
        outside = pathlib.Path(tempfile.gettempdir())
        probe = subprocess.run(
            ["git", "-C", str(outside), "rev-parse", "--show-toplevel"],
            capture_output=True,
            check=False,
        )
        if probe.returncode == 0:
            self.skipTest("系统临时目录位于某个仓库内，无法在此验证「不检测」路径")
        self.assertIsNone(take_snapshot(outside))
        self.assertIsNone(take_snapshot(SCRATCH / "not_exists"))

    def test_subdirectory_of_repo_watches_only_that_subtree(self):
        """工作区是仓库子目录时：路径按**工作区**相对给出，且仓库别处的改动不进来。"""
        sub = self.repo / "sub"
        _write(sub / "inner.py", "v = 1\n")
        before = take_snapshot(sub)
        self.assertIsNotNone(before)

        time.sleep(0.02)
        _write(sub / "inner.py", "v = 2\n")  # 工作区内
        _write(self.repo / "app.py", "x = 999\n")  # 工作区外（仓库内）
        changed, _ = changed_paths(before, take_snapshot(sub))

        self.assertEqual(changed, ["inner.py"])

    def test_clean_repo_has_empty_entries(self):
        snapshot = take_snapshot(self.repo)
        self.assertIsNotNone(snapshot)
        self.assertEqual(snapshot.entries, {})
        self.assertTrue(snapshot.head)

    def test_new_modified_and_deleted_files_are_detected(self):
        before = take_snapshot(self.repo)
        time.sleep(0.02)
        _write(self.repo / "helper.py", "y = 2\n")  # 新增
        _write(self.repo / "app.py", "x = 2\n")  # 修改（此前是干净的）
        after = take_snapshot(self.repo)

        changed, moved = changed_paths(before, after)
        self.assertEqual(changed, ["app.py", "helper.py"])
        self.assertFalse(moved)

        # 删掉一个已跟踪文件同样算"窗口内动过"。
        _write(self.repo / "third.py", "z = 3\n")
        _git(self.repo, "add", "third.py")
        mid = take_snapshot(self.repo)
        (self.repo / "third.py").unlink()
        later = take_snapshot(self.repo)
        deleted, _ = changed_paths(mid, later)
        self.assertEqual(deleted, ["third.py"])

    def test_already_dirty_file_is_detected_on_second_edit(self):
        """**本仓库日常就脏**：只比 porcelain 状态会漏掉"脏文件又被改一次"。"""
        _write(self.repo / "app.py", "x = 100\n")  # 先弄脏
        before = take_snapshot(self.repo)
        self.assertIn("app.py", before.entries)

        time.sleep(0.02)
        _write(self.repo / "app.py", "x = 101\n")  # 同样处于 M 状态，但内容变了
        after = take_snapshot(self.repo)

        changed, _ = changed_paths(before, after)
        self.assertEqual(changed, ["app.py"])

    def test_head_move_is_reported(self):
        before = take_snapshot(self.repo)
        _write(self.repo / "app2.py", "a = 1\n")
        _git(self.repo, "add", "app2.py")
        _git(
            self.repo,
            "-c",
            "user.email=test@example.com",
            "-c",
            "user.name=test",
            "commit",
            "-qm",
            "second",
        )
        after = take_snapshot(self.repo)

        _, moved = changed_paths(before, after)
        self.assertTrue(moved)

    def test_ignored_files_are_invisible(self):
        """被 gitignore 的路径根本不进 porcelain —— 这条边界必须是**已知**的。"""
        _write(self.repo / "ignored" / "secret.txt", "hidden\n")
        before = take_snapshot(self.repo)
        time.sleep(0.02)
        _write(self.repo / "ignored" / "secret.txt", "hidden again\n")
        after = take_snapshot(self.repo)

        changed, _ = changed_paths(before, after)
        self.assertEqual(changed, [])

    def test_too_many_entries_means_no_detection(self):
        _write(self.repo / "helper.py", "y = 1\n")
        with patch("agent.workspace_watch.MAX_ENTRIES", 0):
            self.assertIsNone(take_snapshot(self.repo))
        self.assertEqual(MAX_ENTRIES, 5000)  # 默认上限是个正数（不是被改成 0 了）


class UnattributedPathsTest(unittest.TestCase):
    """豁免规则：声明产物（含目录）与编排自身账目。"""

    def test_declared_files_and_directories_are_exempt(self):
        changed = ["app/db.py", "docs/guide.md", "docs/api/ref.md", "other.py"]
        result = unattributed_paths(
            changed, declared=["app/db.py", "docs"], ignore_prefixes=[]
        )
        self.assertEqual(result, ["other.py"])

    def test_windows_style_declarations_still_match(self):
        """契约里的路径按仓库约定是 POSIX，但真出现反斜杠也不能漏判。"""
        result = unattributed_paths(
            ["app/db.py"], declared=["app\\db.py"], ignore_prefixes=[]
        )
        self.assertEqual(result, [])

    def test_orchestration_bookkeeping_is_exempt(self):
        """豁免集合里既有目录也有**单个文件**（索引 / 锁 / 租约）——两者都要匹配。"""
        changed = [
            "artifacts/orch-1/a.handoff.json",
            "data/task_state.json",
            "data/task_state.json.lock",
            "data/task_state.d/orch-1.json",
            "data/task_workspace.lock",
            "app/db.py",
        ]
        result = unattributed_paths(
            changed,
            declared=[],
            ignore_prefixes=[
                "artifacts/orch-1",
                "data/task_state.json",
                "data/task_state.json.lock",
                "data/task_state.d",
                "data/task_workspace.lock",
            ],
        )
        self.assertEqual(result, ["app/db.py"])

    def test_prefix_match_does_not_leak_across_siblings(self):
        """`data/task_state.d` 不该豁免 `data/task_state_data/x`（前缀要按目录边界匹配）。"""
        result = unattributed_paths(
            ["data/task_state_data/x.json"],
            declared=[],
            ignore_prefixes=["data/task_state.d"],
        )
        self.assertEqual(result, ["data/task_state_data/x.json"])


if __name__ == "__main__":
    unittest.main()
