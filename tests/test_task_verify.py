"""确定性验收器测试（M3 T2，agent/task_verify.py）。

覆盖：
- 通过命令（真实解释器打印 ok）与失败命令（exit 1）的判定；
- 命令超时被捕获为 passed=False（不抛出）；
- 产物存在 + contains 命中 / 未命中、不存在路径、must_exist=False 语义；
- ok 汇总（全过 / 混合失败 / 空验收条件）；
- output_tail 截断（≤2000 字符，stdout+stderr 合并）；
- 三个结果 dataclass 的 to_dict → from_dict JSON 往返无损。

临时目录固定建在工作区内 data/_t2_scratch/（本会话沙箱对系统 tempfile
清理不友好），用 shutil.rmtree(ignore_errors=True) 清理，不用 tempfile。
"""

import json
import shutil
import sys
import unittest
from pathlib import Path

from agent.task_plan import ArtifactCheck, VerifySpec
from agent.task_verify import (
    OUTPUT_TAIL_CHARS,
    ArtifactResult,
    CommandResult,
    VerifyReport,
    run_verify,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRATCH_ROOT = REPO_ROOT / "data" / "_t2_scratch" / "test_task_verify"

# 真实解释器拼命令（cwd 设为 scratch，命令本身用绝对解释器路径不受影响）。
OK_COMMAND = f'"{sys.executable}" -c "print(\'ok\')"'
FAIL_COMMAND = f'"{sys.executable}" -c "import sys; sys.exit(1)"'
SLOW_COMMAND = f'"{sys.executable}" -c "import time; time.sleep(2)"'
# stdout 与 stderr 各 ~1.5KB，验证合并后尾部截断。
NOISY_COMMAND = (
    f'"{sys.executable}" -c "import sys; '
    f"print('OUT' + 'a' * 1500); "
    f"print('ERR' + 'b' * 1500, file=sys.stderr)\""
)


class TaskVerifyTestCase(unittest.TestCase):
    """每个用例独立的 scratch 目录（用例名命名，tearDown 清理）。"""

    def setUp(self) -> None:
        self.scratch = SCRATCH_ROOT / self._testMethodName
        self.scratch.mkdir(parents=True, exist_ok=True)

    def tearDown(self) -> None:
        shutil.rmtree(SCRATCH_ROOT, ignore_errors=True)

    def write_file(self, relative: str, content: str) -> Path:
        """在 scratch 下按 POSIX 相对路径写文件，返回绝对路径。"""
        target = self.scratch / Path(relative)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        return target


class CommandTests(TaskVerifyTestCase):
    def test_passing_command(self) -> None:
        report = run_verify(VerifySpec(commands=[OK_COMMAND]), workspace_root=self.scratch)
        self.assertEqual(len(report.command_results), 1)
        result = report.command_results[0]
        self.assertTrue(result.passed)
        self.assertEqual(result.exit_code, 0)
        self.assertEqual(result.command, OK_COMMAND)
        self.assertIn("ok", result.output_tail)
        self.assertGreaterEqual(result.duration_ms, 0)
        self.assertTrue(report.ok)
        self.assertEqual(report.failures, [])

    def test_failing_command_exit_one(self) -> None:
        report = run_verify(VerifySpec(commands=[FAIL_COMMAND]), workspace_root=self.scratch)
        result = report.command_results[0]
        self.assertFalse(result.passed)
        self.assertEqual(result.exit_code, 1)
        self.assertFalse(report.ok)
        self.assertEqual(len(report.failures), 1)
        self.assertIn("命令 1/1", report.failures[0])
        self.assertIn("exit=1", report.failures[0])
        self.assertIn(FAIL_COMMAND, report.failures[0])

    def test_command_timeout_captured_not_raised(self) -> None:
        report = run_verify(
            VerifySpec(commands=[SLOW_COMMAND]),
            workspace_root=self.scratch,
            command_timeout_seconds=0.2,
        )
        result = report.command_results[0]
        self.assertFalse(result.passed)
        self.assertEqual(result.exit_code, -1)
        self.assertFalse(report.ok)
        self.assertEqual(len(report.failures), 1)
        self.assertIn("超时", report.failures[0])
        self.assertIn(SLOW_COMMAND, report.failures[0])

    def test_timeout_of_one_command_does_not_block_rest(self) -> None:
        report = run_verify(
            VerifySpec(commands=[SLOW_COMMAND, OK_COMMAND]),
            workspace_root=self.scratch,
            command_timeout_seconds=0.2,
        )
        self.assertEqual(len(report.command_results), 2)
        self.assertFalse(report.command_results[0].passed)
        self.assertTrue(report.command_results[1].passed)
        self.assertEqual(len(report.failures), 1)
        self.assertIn("命令 1/2", report.failures[0])

    def test_output_tail_merged_and_truncated(self) -> None:
        report = run_verify(VerifySpec(commands=[NOISY_COMMAND]), workspace_root=self.scratch)
        tail = report.command_results[0].output_tail
        self.assertLessEqual(len(tail), OUTPUT_TAIL_CHARS)
        # stderr 内容也被合并进尾部（ERR 段在 stdout 之后，必然保留在尾部）。
        self.assertIn("ERR", tail)
        self.assertIn("bbbb", tail)

    def test_multiple_commands_reported_individually(self) -> None:
        report = run_verify(
            VerifySpec(commands=[OK_COMMAND, FAIL_COMMAND]), workspace_root=self.scratch
        )
        self.assertTrue(report.command_results[0].passed)
        self.assertFalse(report.command_results[1].passed)
        self.assertEqual(len(report.failures), 1)
        self.assertIn("命令 2/2", report.failures[0])


class ArtifactTests(TaskVerifyTestCase):
    def test_artifact_exists_and_contains_hit(self) -> None:
        self.write_file("app/db.py", "class Db:\n    pass\n")
        report = run_verify(
            VerifySpec(artifacts=[ArtifactCheck(path="app/db.py", contains=["class Db"])]),
            workspace_root=self.scratch,
        )
        result = report.artifact_results[0]
        self.assertTrue(result.exists)
        self.assertTrue(result.contains_ok)
        self.assertEqual(result.missing_substrings, [])
        self.assertTrue(report.ok)

    def test_artifact_contains_miss(self) -> None:
        self.write_file("app/db.py", "class Db:\n    pass\n")
        report = run_verify(
            VerifySpec(artifacts=[ArtifactCheck(path="app/db.py", contains=["def migrate"])]),
            workspace_root=self.scratch,
        )
        result = report.artifact_results[0]
        self.assertTrue(result.exists)
        self.assertFalse(result.contains_ok)
        self.assertEqual(result.missing_substrings, ["def migrate"])
        self.assertFalse(report.ok)
        self.assertEqual(len(report.failures), 1)
        self.assertIn("app/db.py", report.failures[0])

    def test_artifact_missing_path(self) -> None:
        report = run_verify(
            VerifySpec(artifacts=[ArtifactCheck(path="missing/thing.txt")]),
            workspace_root=self.scratch,
        )
        result = report.artifact_results[0]
        self.assertFalse(result.exists)
        self.assertFalse(report.ok)
        self.assertIn("产物不存在", report.failures[0])
        self.assertIn("missing/thing.txt", report.failures[0])

    def test_missing_file_with_contains_marks_all_missing(self) -> None:
        report = run_verify(
            VerifySpec(
                artifacts=[
                    ArtifactCheck(path="nope/x.py", contains=["A_SIGNATURE", "B_SIGNATURE"])
                ]
            ),
            workspace_root=self.scratch,
        )
        result = report.artifact_results[0]
        self.assertFalse(result.exists)
        self.assertEqual(result.missing_substrings, ["A_SIGNATURE", "B_SIGNATURE"])
        self.assertEqual(len(report.failures), 2)  # 不存在 + 无法检查包含

    def test_optional_artifact_without_contains_may_be_absent(self) -> None:
        # must_exist=False 且 contains 为空：文件不存在不算失败（"允许不存在"）。
        report = run_verify(
            VerifySpec(
                artifacts=[ArtifactCheck(path="optional/summary.md", must_exist=False)]
            ),
            workspace_root=self.scratch,
        )
        self.assertFalse(report.artifact_results[0].exists)
        self.assertTrue(report.ok)
        self.assertEqual(report.failures, [])

    def test_posix_slash_path_resolved(self) -> None:
        self.write_file("deep/nested/file.txt", "SENTINEL_42")
        report = run_verify(
            VerifySpec(artifacts=[ArtifactCheck(path="deep/nested/file.txt", contains=["SENTINEL_42"])]),
            workspace_root=self.scratch,
        )
        self.assertTrue(report.ok)

    # ---------- 目录型产物断言（2026-10 修正） ----------

    def make_dir(self, relative: str) -> Path:
        """在 scratch 下建目录，返回绝对路径。"""
        target = self.scratch / Path(relative)
        target.mkdir(parents=True, exist_ok=True)
        return target

    def test_directory_artifact_exists_passes(self) -> None:
        """目录满足 must_exist=True——修复前这里恒判"产物不存在"（is_file 之误）。"""
        self.make_dir("deliver")
        report = run_verify(
            VerifySpec(artifacts=[ArtifactCheck(path="deliver", must_exist=True)]),
            workspace_root=self.scratch,
        )
        result = report.artifact_results[0]
        self.assertTrue(result.exists)
        self.assertTrue(result.contains_ok)
        self.assertEqual(result.missing_substrings, [])
        self.assertTrue(report.ok)
        self.assertEqual(report.failures, [])

    def test_missing_directory_artifact_fails(self) -> None:
        report = run_verify(
            VerifySpec(artifacts=[ArtifactCheck(path="no_such_dir", must_exist=True)]),
            workspace_root=self.scratch,
        )
        self.assertFalse(report.artifact_results[0].exists)
        self.assertFalse(report.ok)
        self.assertIn("产物不存在", report.failures[0])

    def test_optional_missing_directory_may_be_absent(self) -> None:
        report = run_verify(
            VerifySpec(artifacts=[ArtifactCheck(path="opt_dir", must_exist=False)]),
            workspace_root=self.scratch,
        )
        self.assertFalse(report.artifact_results[0].exists)
        self.assertTrue(report.ok)

    def test_directory_with_contains_is_spec_error_not_missing(self) -> None:
        """目录带非空 contains = 契约写错：要报"断言不适用"，**不能**报"产物不存在"。

        报"不存在"会把模型引向"去创建/修复那个产物"，而它明明存在、且改不动——
        真跑实测中正是这条误导让人烧掉了两个修复周期的预算。
        """
        self.make_dir("deliver")
        report = run_verify(
            VerifySpec(
                artifacts=[
                    ArtifactCheck(path="deliver", must_exist=True, contains=["import unittest"])
                ]
            ),
            workspace_root=self.scratch,
        )
        result = report.artifact_results[0]
        self.assertTrue(result.exists)  # 它确实存在
        self.assertFalse(result.contains_ok)
        self.assertEqual(result.missing_substrings, ["import unittest"])
        self.assertFalse(report.ok)
        self.assertEqual(len(report.failures), 1)
        self.assertIn("断言不适用", report.failures[0])
        self.assertIn("是目录", report.failures[0])
        self.assertNotIn("产物不存在", report.failures[0])

    def test_directory_path_with_trailing_slash_resolves(self) -> None:
        """契约里目录路径可能带尾斜杠（POSIX 写法），也要判为存在。"""
        self.make_dir("deliver")
        report = run_verify(
            VerifySpec(artifacts=[ArtifactCheck(path="deliver/", must_exist=True)]),
            workspace_root=self.scratch,
        )
        self.assertTrue(report.artifact_results[0].exists)
        self.assertTrue(report.ok)


class AggregateTests(TaskVerifyTestCase):
    def test_empty_spec_passes(self) -> None:
        report = run_verify(VerifySpec(), workspace_root=self.scratch)
        self.assertTrue(report.ok)
        self.assertEqual(report.command_results, [])
        self.assertEqual(report.artifact_results, [])
        self.assertEqual(report.failures, [])

    def test_mixed_failures_aggregated(self) -> None:
        report = run_verify(
            VerifySpec(
                commands=[OK_COMMAND, FAIL_COMMAND],
                artifacts=[ArtifactCheck(path="gone.txt")],
            ),
            workspace_root=self.scratch,
        )
        self.assertFalse(report.ok)
        self.assertEqual(len(report.failures), 2)
        self.assertTrue(any("命令 2/2" in failure for failure in report.failures))
        self.assertTrue(any("gone.txt" in failure for failure in report.failures))

    def test_all_pass_ok_true(self) -> None:
        self.write_file("out/result.txt", "DONE")
        report = run_verify(
            VerifySpec(
                commands=[OK_COMMAND],
                artifacts=[ArtifactCheck(path="out/result.txt", contains=["DONE"])],
            ),
            workspace_root=self.scratch,
        )
        self.assertTrue(report.ok)
        self.assertGreaterEqual(report.duration_ms, 0)


class RoundTripTests(TaskVerifyTestCase):
    def test_command_result_round_trip(self) -> None:
        original = CommandResult(
            command="python -m pytest tests/",
            exit_code=0,
            passed=True,
            output_tail="tail" * 10,
            duration_ms=1234,
        )
        restored = CommandResult.from_dict(json.loads(json.dumps(original.to_dict())))
        self.assertEqual(restored, original)

    def test_artifact_result_round_trip(self) -> None:
        original = ArtifactResult(
            path="app/db.py", exists=True, contains_ok=False, missing_substrings=["x"]
        )
        restored = ArtifactResult.from_dict(json.loads(json.dumps(original.to_dict())))
        self.assertEqual(restored, original)

    def test_verify_report_round_trip(self) -> None:
        report = run_verify(
            VerifySpec(commands=[OK_COMMAND], artifacts=[ArtifactCheck(path="gone.txt")]),
            workspace_root=self.scratch,
        )
        restored = VerifyReport.from_dict(json.loads(json.dumps(report.to_dict())))
        self.assertEqual(restored, report)
        self.assertIsInstance(restored.command_results[0], CommandResult)
        self.assertIsInstance(restored.artifact_results[0], ArtifactResult)


if __name__ == "__main__":
    unittest.main()
