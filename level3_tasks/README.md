# Level 3 任务定义

每个任务一个目录：

```text
level3_tasks/<task_id>/
  prompt.md         任务提示词
  expected.json     期望产物和验收规则
  setup.sh          可选：准备初始代码/失败测试
```

`expected.json` 字段：

```json
{
  "git_repo": false,
  "expected_files": ["workspace/src/word_stats.py"],
  "test_command": ["python3", "-m", "unittest", "discover", "-s", "tests", "-v"],
  "test_cwd": "workspace",
  "require_summary": true
}
```

已支持：

- `word_stats_no_git`
- `read_only_summary`
- `csv_stats`
- `fix_failing_test`
- `multi_file_module`
