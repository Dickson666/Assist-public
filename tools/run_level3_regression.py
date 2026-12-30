"""Level 3 回归集 harness。

用法（Windows / macOS 通用，解释器自动解析）：
  python tools/run_level3_regression.py --task word_stats_no_git
  python tools/run_level3_regression.py --all

解释器解析顺序：环境变量 LEVEL3_PYTHON → 项目 `.venv`（按平台选 Scripts/bin）
→ 当前解释器。setup.sh 用 bash 执行（Windows 会自动找 Git for Windows）。

该脚本会：
  1. 准备隔离运行目录和任务提示词。
  2. 临时开启 test mode 并调整 workspace root。
  3. 通过真实 CLI 执行任务——M4 起不再使用 /task 编排：任务 prompt 作为
     普通用户消息直接喂给 agent 单轮 tool-call loop（HarnessRunner），
     由模型自行完成文件/测试工作。
  4. 恢复 config.json。
  5. 后验文件、测试，并从 cost 日志汇总调用/token/缓存指标。
  6. 写出 report.md 和 summary.jsonl。

注意：本脚本会临时修改项目根目录的 config.json，并调用真实 LLM。

现状说明（2026-09，与 docs/development-progress.md / 内部重构记录 一致，
不要照着旧文档改本文件）：

- **不再有 `/task` 编排**：`TaskPlanner` / `TaskOrchestrator` / `StepVerifier` /
  `TaskEvidenceRequirement` 这一套已整体下线，任务 prompt 现在只作为一条普通
  用户消息喂给单轮 tool-call loop（`HarnessRunner` + LoopEngine 新语义：
  全量工具 schema 静态前缀、不做逐轮工具选择、无 evidence/next_step）；
- **`task_state` 已是空串**：`evaluate_failure` 里传给评估模型的 `task_state`
  恒为 `""`，因为 `TaskStateStore` 与任务状态工具随子系统下线了。字段保留只是
  为了不改变评估 prompt 的形状；
- **不再做 git 断言**：`TaskSpec.git_repo` 现在唯一的作用是在工作区里
  `git init -q`（给需要版本控制的任务一个干净仓库），`_verify` **只校验
  期望文件与测试命令**，不检查提交、分支或工作区状态。评估 prompt 的
  `problem_category` 里仍留着 `"git"` 取值，属于历史枚举；
- 因此本脚本的"通过"定义是：期望文件齐全 **且** 验证命令退出码为 0。

关于 `stop_reason`（2026-11 公开整理时补上）：

- 脚本此前**完全看不见**停止原因，只按期望文件 + 测试命令判 `status`，于是
  "破坏性命令等人工确认而挂起"这种**不是任务失败**的情况会被报成 `failed`
  （"缺少期望文件"），看报告的人会去排查模型能力，而不是去看确认门禁；
- 现在起 CLI 前后各取一次 `logging.trace_path` 的行号水位，读本次新增的
  **turn 级** trace 记录取 `stop_reason`（口径同 agent/trace.py：带 `trace_id`、
  无 `event_type`）。命中挂起态（`pending_confirmation` / `pending_more_steps`，
  与 `harness/session.py::PENDING_STOP_REASONS` 同集合）就把 `status` 置为
  `blocked_by_confirmation`，`reason` 单列"因需确认而中止（非任务失败）"；
- 这只是**诊断口径**：通过与否的判定本身没有放松（挂起轮照旧不算通过）。
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from config import create_llm, load_config, load_env  # noqa: E402
from cost.aggregate import aggregate_cost_events  # noqa: E402
from llm.json_repair import json_loads_single_object  # noqa: E402


TASKS_ROOT = PROJECT_ROOT / "level3_tasks"
RUNS_ROOT = PROJECT_ROOT / ".agent-test-runs"
CONFIG_PATH = PROJECT_ROOT / "config.json"
EXAMPLE_CONFIG_PATH = PROJECT_ROOT / "config.example.json"
CHAT_ENTRY = PROJECT_ROOT / "chat.py"

# `status` 取值里唯一一个"不是任务失败"的判定：模型撞上确认门禁后挂起，非交互
# 运行无人可确认。与 "failed" 分开是为了让人一眼看出该去看确认门禁而不是模型能力。
BLOCKED_BY_CONFIRMATION = "blocked_by_confirmation"


def _ensure_config_file() -> None:
    """保证 `config.json` 存在：本机没有就从公开模板复制一份。

    为什么需要它：`config.json` 不进库（`.gitignore`），全新克隆里
    只有 `config.example.json`。本脚本要**临时改写再还原**配置，因此不能直接改
    受跟踪的模板——先复制成 `config.json`（未跟踪），改的、还原的、`chat.py`
    子进程读的都是这一份。模板也在缺失时报错自然发生（`chat.py` 会给出可读提示）。
    """
    if CONFIG_PATH.is_file() or not EXAMPLE_CONFIG_PATH.is_file():
        return
    CONFIG_PATH.write_text(
        EXAMPLE_CONFIG_PATH.read_text(encoding="utf-8"), encoding="utf-8"
    )


def _resolve_python() -> Path:
    """跨平台解析执行 chat.py 的解释器。

    原实现硬编码 `.venv/bin/python`（POSIX 布局），Windows 下不存在。
    优先级：环境变量 LEVEL3_PYTHON > 项目 venv（按平台选 Scripts/bin）> 当前解释器。
    """
    override = os.getenv("LEVEL3_PYTHON")
    if override:
        return Path(override)
    if os.name == "nt":
        candidate = PROJECT_ROOT / ".venv" / "Scripts" / "python.exe"
    else:
        candidate = PROJECT_ROOT / ".venv" / "bin" / "python"
    if candidate.is_file():
        return candidate
    return Path(sys.executable)


def _resolve_bash() -> str | None:
    """跨平台解析 bash：PATH 优先，Windows 上补常见 Git for Windows 路径。"""
    found = shutil.which("bash")
    if found:
        return found
    candidates = [
        Path(r"C:\Program Files\Git\bin\bash.exe"),
        Path(r"C:\Program Files (x86)\Git\bin\bash.exe"),
        Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "Git" / "bin" / "bash.exe",
    ]
    for candidate in candidates:
        if candidate.is_file():
            return str(candidate)
    return None


PYTHON = _resolve_python()
BASH = _resolve_bash()


# 任务**失败后**由 utility 模型做的一次归因（`--evaluate` 才启用，默认关闭）。
# 输出被强制为单个 JSON 对象，因此提示词里把「只输出 JSON、不要 Markdown」
# 写死，并要求分类落在固定枚举里——`problem_category` 里的 planning/evidence
# 是旧编排语义的遗留取值（相关子系统已下线），"git" 同理，本脚本不再产生
# git 断言，保留这些枚举只是为了不改评估 prompt 的形状。
EVALUATOR_SYSTEM_PROMPT = """你是 Level 3 回归评估员。
你的职责是总揽一次失败任务的整体流程，定位问题所在，并给出可执行建议。

只输出一个 JSON 对象，不要输出 Markdown 或额外解释：
{
  "summary": "一句话总结失败",
  "root_cause": "最可能的根因",
  "problem_category": "planning | tool_protocol | evidence | test_generation | recovery | git | other",
  "evidence": ["支持判断的关键证据"],
  "suggestions": ["按优先级排列的建议"]
}

要求：
- 基于给定的任务提示词、任务状态、stdout/stderr 和报告内容判断。
- 不要臆造证据。
- suggestions 必须可执行、可验证。
"""


@dataclass
class TaskSpec:
    """一个任务的运行契约，来自 `level3_tasks/<id>/`（prompt.md + 可选 expected.json）。

    字段即"怎么跑、怎么判"：
    - `prompt`：任务提示词原文（run_task 会折叠成单行喂给 CLI）；
    - `git_repo`：仅表示是否在工作区 `git init`（**不再**触发任何 git 断言）；
    - `expected_files`：相对 `run_root/workspace` 的期望产物路径，缺一即判失败；
    - `test_command` / `test_cwd`：可选的验证命令与它相对工作区的执行目录；
    - `require_summary`：任务定义里的字段，当前 `_verify` 未消费（保留给重写）。

    `expected.json` 缺省时全部取默认值：`expected_files` 为空即"不检查产物"，
    于是"没写 expected.json"= 只跑不看（适合观察性用例）。
    """

    task_id: str
    prompt: str
    git_repo: bool = False
    expected_files: list[str] = field(default_factory=list)
    test_command: list[str] = field(default_factory=list)
    test_cwd: str = "workspace"
    require_summary: bool = True


def load_task(task_id: str) -> TaskSpec:
    """从 `level3_tasks/<task_id>/` 读任务定义；目录或 prompt.md 缺失即报错。

    `expected.json` 是可选的（不存在就用 TaskSpec 的默认值），但 `prompt.md`
    必须有——它是这个任务存在的理由。
    """
    task_dir = TASKS_ROOT / task_id
    prompt_path = task_dir / "prompt.md"
    expected_path = task_dir / "expected.json"
    if not task_dir.is_dir() or not prompt_path.is_file():
        raise ValueError(f"任务不存在：{task_id}")
    prompt = prompt_path.read_text(encoding="utf-8")
    expected: dict[str, Any] = {}
    if expected_path.is_file():
        expected = json.loads(expected_path.read_text(encoding="utf-8"))
    # 逐字段 `or 默认值`：expected.json 里显式写的 null/空列表也应落回默认，
    # 而不是让 test_cwd 变成 None 再去拼路径。
    return TaskSpec(
        task_id=task_id,
        prompt=prompt,
        git_repo=bool(expected.get("git_repo", False)),
        expected_files=list(expected.get("expected_files") or []),
        test_command=list(expected.get("test_command") or []),
        test_cwd=str(expected.get("test_cwd") or "workspace"),
        require_summary=bool(expected.get("require_summary", True)),
    )


def list_tasks() -> list[str]:
    """列出所有可运行任务：目录 + prompt.md 齐备者；排序保证 `--all` 可复现。"""
    if not TASKS_ROOT.is_dir():
        return []
    return sorted(
        p.name
        for p in TASKS_ROOT.iterdir()
        if p.is_dir() and (p / "prompt.md").is_file()
    )


def _apply_test_mode(config: dict[str, Any], workspace_root: Path) -> None:
    """就地改写配置为"隔离运行"形态；由 run_task 在调用 CLI 前应用。

    隔离的两个维度：
    - **空间隔离**：workspace root 指到本次 run 的目录，读写白名单收紧为 `.`，
      于是模型只能在这个沙箱里活动，不会碰到仓库其它文件；
    - **状态隔离**：打开 test_mode（工具 prompt 会声明测试模式、重要记忆切到
      测试库），关掉记忆维护与人格更新，避免这次运行污染长期记忆。
    """
    config["workspace"]["root"] = str(workspace_root)
    config["workspace"]["allowed_read_roots"] = ["."]
    config["workspace"]["allowed_write_roots"] = ["."]
    config["runtime"]["test_mode"] = True
    # 钉死可用解释器：Windows 上 "python3" 是 Microsoft Store 占位符（退出码
    # 9009），且 CreateProcess 不解析 .bat 垫片；agent 的 python_run 与
    # _verify 的测试命令都必须用真实解释器。
    config["runtime"]["python_command"] = str(PYTHON)
    config["memory"]["maintenance_enabled"] = False
    config["memory"]["persona_update_enabled"] = False
    # TDD 任务实测 10 步不够（模型在探索/写/跑测试间耗尽预算），放宽到 24 步。
    config["agent"]["max_tool_steps"] = max(
        int(config.get("agent", {}).get("max_tool_steps") or 0), 24
    )


def _cost_path_from_config(payload: dict[str, Any]) -> Path:
    """从配置里取 cost 日志路径；缺失时回默认值。

    必须在改写配置**之前**调用：改写只动 workspace/runtime/memory/agent 四段，
    不动 logging，所以这里读的是原始配置——它才是真正会被 cost tracker 使用的
    路径（token 统计就靠这个文件增量行数来算）。
    """
    return Path(str(payload.get("logging", {}).get("cost_path") or "logs/costs.jsonl"))


def _trace_path_from_config(payload: dict[str, Any]) -> Path:
    """从配置里取 trace 日志路径；缺失时回默认值。

    与 `_cost_path_from_config` 同一条理由（改写前读原始配置）：`stop_reason`
    就落在这个 JSONL 的 turn 级记录里。
    """
    return Path(
        str(payload.get("logging", {}).get("trace_path") or "logs/agent_traces.jsonl")
    )


def _is_pending_stop_reason(stop_reason: str) -> bool:
    """该 `stop_reason` 是否表示"挂起等人工确认"（而不是任务失败）。

    取值集合与 `harness/session.py::PENDING_STOP_REASONS` 对齐：`pending_confirmation`
    是待审批某个工具调用，`pending_more_steps` 是步数上限后等确认继续。两者都
    需要一个 `/confirm` 才能继续，因此非交互运行时都停在半路。
    """
    return stop_reason in {"pending_confirmation", "pending_more_steps"}


def _last_turn_stop_reason(lines: Iterable[str], start_line: int) -> str:
    """从 `start_line` 之后的 trace 行里取**最后一条 turn 级记录**的 stop_reason。

    纯函数（只吃行、不碰文件系统），便于单测覆盖字段判定规则。

    turn 级记录与事件级记录靠字段区分而不是顺序（`agent/trace.py` 的不变量）：
    `AgentTraceLogger.write()` 写的记录带 `trace_id`、**没有** `event_type`。
    坏行跳过——日志被中断截断不该让整个回归脚本挂掉。
    """
    stop_reason = ""
    for index, line in enumerate(lines):
        if index < start_line:
            continue
        line = line.strip()
        if not line:
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(record, dict):
            continue
        if "event_type" in record or "trace_id" not in record:
            continue
        stop_reason = str(record.get("stop_reason") or "")
    return stop_reason


def _read_turn_stop_reason(path: Path, start_line: int) -> str:
    """读 `start_line` 之后新增的 trace 行并取 turn 级 stop_reason（规则见上）。

    取不到（文件不存在 / 没有新增记录 / trace 被关掉）时回空串，调用方据此
    保持"不知道停止原因"的老行为，不误报成确认中止。
    """
    if not path.is_file():
        return ""
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        return _last_turn_stop_reason(handle, start_line)


def _count_lines(path: Path) -> int:
    """数一个文件的行数（不存在算 0），用作"本次运行前"的水位标记。"""
    if not path.is_file():
        return 0
    return sum(1 for _ in path.open("r", encoding="utf-8", errors="replace"))


def _read_cost_events(path: Path, start_line: int) -> list[dict[str, Any]]:
    """只读 `start_line` 之后的新增行并解析成事件（坏行跳过）。

    用"行号水位"而不是时间戳来切分：同一秒内可能有多次调用，时间戳会漏；
    行号则是 append-only 文件上唯一可靠的增量标记。
    """
    if not path.is_file():
        return []
    events: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for index, line in enumerate(handle):
            if index < start_line:
                continue
            line = line.strip()
            if not line:
                continue
            try:
                events.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return events


def _aggregate_cost(events: list[dict[str, Any]]) -> dict[str, Any]:
    """把 cost 事件累加成调用次数 / token / 缓存命中率 / 费用。

    聚合本体在 `cost/aggregate.py`（本处、webapp 用量页、`CostTracker` 三处共用
    一份桶结构与累加口径）。这里显式取 `decimal=False`：报表直接把这些数字写进
    JSON，用 float 与既有报表格式保持一致。
    """
    return aggregate_cost_events(events, decimal=False)


def run_task(task: TaskSpec, *, dry_run: bool = False) -> dict[str, Any]:
    """跑一个任务：准备沙箱 → 改配置 → 起 CLI → 还原配置 → 后验 → 写报告。

    关键顺序与不变量（改动时最容易踩的地方）：
    - `original_config` 必须在改写前读出来，`finally` 里无条件还原：中途任何
      异常（含超时、Ctrl-C）都不能把项目留在测试配置上；
    - cost 水位（`cost_lines_before`）要在起 CLI **之前**取，之后只统计新增行，
      否则会把历史调用的 token 算进本次任务；
    - 会话记录文件在起 CLI 前删掉：test 模式的 CLI 会话是跨任务共享的
      （`data/sessions/cli-test.jsonl`），而历史会被注入 prompt，不清就会让模型
      以为"这任务上一轮已经做完了"（见下方注释与 2026-09 实测）；
    - `_apply_test_mode` 的 workspace root 传的是 `run_root` 而不是
      `run_root/workspace`，理由见下方注释（影响 `_verify` 的相对路径基准）。
    """
    run_id = f"{task.task_id}-{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:4]}"
    run_root = RUNS_ROOT / run_id
    workspace_root = run_root / "workspace"
    run_root.mkdir(parents=True, exist_ok=True)
    workspace_root.mkdir(parents=True, exist_ok=True)
    (run_root / "prompt.md").write_text(task.prompt, encoding="utf-8")

    # git_repo 的唯一作用：给任务一个干净的 git 仓库（有些任务会用到
    # git_status/git_diff 之类的工具）。`check=False` + 短超时是刻意的——
    # 目标环境没有 git 时应当让任务照跑，而不是让 harness 自己炸掉；
    # 注意这里**不做任何 git 断言**（旧版的后验已随编排子系统下线）。
    if task.git_repo:
        subprocess.run(
            ["git", "init", "-q"],
            cwd=str(workspace_root),
            capture_output=True,
            text=True,
            check=False,
            timeout=30,
        )

    setup_script = TASKS_ROOT / task.task_id / "setup.sh"
    # setup.sh 负责铺任务原料（数据文件、脚手架等），在 workspace 里执行。
    # 缺 bash 是**硬错误**而不是跳过：静默跳过会让任务因为"文件不存在"失败，
    # 而真正的原因（环境缺 bash）在报告里完全看不出来。
    if setup_script.is_file():
        if BASH is None:
            raise RuntimeError(
                "任务需要执行 setup.sh，但本机找不到 bash"
                "（Windows 请安装 Git for Windows，或把 bash 放进 PATH）。"
            )
        subprocess.run(
            [BASH, str(setup_script)],
            cwd=str(workspace_root),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
            timeout=120,
        )

    # dry-run 在改配置、起 CLI 之前返回：它的语义是"只验任务定义与环境准备"，
    # 因此不碰 config.json、不烧 token，但照样写 report.md 保持产物齐全。
    if dry_run:
        result = {
            "task_id": task.task_id,
            "run_id": run_id,
            "status": "dry_run",
            "reason": "dry-run 未调用 LLM。",
            "stop_reason": "",
            "tests_pass": False,
            "expected_files": list(task.expected_files),
            "calls": 0,
            "total_tokens": 0,
            "total_cost": 0.0,
        }
        _write_report(run_root, task, result, "", "")
        return result

    # `config.json` 不进库：全新克隆里要先从公开模板复制一份再来改（见函数 docstring）。
    _ensure_config_file()
    original_config = CONFIG_PATH.read_text(encoding="utf-8")
    # 水位与真实 cost / trace 路径都取自**原始**配置（见 _cost_path_from_config、
    # _trace_path_from_config）。
    cost_path = _cost_path_from_config(json.loads(original_config))
    cost_lines_before = _count_lines(cost_path)
    trace_path = _trace_path_from_config(json.loads(original_config))
    trace_lines_before = _count_lines(trace_path)
    stdout = ""
    stderr = ""
    try:
        # 会话隔离：test 模式的 CLI 会话记录是跨任务共享的（data/sessions/cli-test.jsonl），
        # 而历史会注入 prompt——不清掉的话，模型会把"以前跑过的同类任务"当成
        # "本任务已完成"，直接 0 次工具调用交差（2026-09 level3 实测）。
        session_log = PROJECT_ROOT / "data" / "sessions" / "cli-test.jsonl"
        if session_log.is_file():
            session_log.unlink()
        config = json.loads(original_config)
        # agent 的根 = run_root：任务 prompt 写的是"在 workspace/ 目录内……"，
        # 相对路径 workspace/... 恰好落在 run_root/workspace，与 _verify 的期望
        # 路径一致（此前把 root 设成 run_root/workspace，模型会写出嵌套的
        # workspace/workspace/，期望文件永远"缺失"）。
        _apply_test_mode(config, run_root)
        CONFIG_PATH.write_text(
            json.dumps(config, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

        # M4：不再使用 /task 编排。任务 prompt 折叠成单行作为普通用户消息，
        # 直接驱动 agent 单轮 tool-call loop 自行完成。
        # stdin 显式按 UTF-8 编解码：Windows 管道默认 GBK，父进程 GBK 编码 /
        # 子进程 UTF-8 解码会在读入第一条消息时抛 UnicodeDecodeError（calls=0）。
        one_line_prompt = " ".join(
            line.strip() for line in task.prompt.splitlines() if line.strip()
        )
        stdin = f"{one_line_prompt}\n/quit\n"
        completed = subprocess.run(
            [str(PYTHON), str(CHAT_ENTRY)],
            input=stdin,
            cwd=str(PROJECT_ROOT),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=600,
            check=False,
        )
        stdout = completed.stdout
        stderr = completed.stderr
    finally:
        # 无条件还原：CLI 超时、被 Ctrl-C 打断、或上面任何一步抛异常，
        # 项目都必须回到运行前的配置（否则后续人工调试会莫名跑在测试模式里）。
        CONFIG_PATH.write_text(original_config, encoding="utf-8")

    # 只取本次新增的 cost 行（水位之后），因此并发跑别的任务也不会互相串账。
    cost_events = _read_cost_events(cost_path, cost_lines_before)
    # 同理只认本次新增的 trace 记录：跑完才读，此时 CLI 已经把自己的 turn 级
    # 记录（含 stop_reason）落盘了。
    stop_reason = _read_turn_stop_reason(trace_path, trace_lines_before)
    result: dict[str, Any] = {
        "task_id": task.task_id,
        "run_id": run_id,
        "status": "failed",
        "reason": "",
        "stop_reason": stop_reason,
        "tests_pass": False,
        "expected_files": [],
        "calls": 0,
        "input_tokens": 0,
        "output_tokens": 0,
        "total_tokens": 0,
        "cache_hit_tokens": 0,
        "cache_miss_tokens": 0,
        "cache_hit_rate": 0.0,
        "total_cost": 0.0,
    }
    result.update(_verify(task, run_root, cost_events, stop_reason=stop_reason))
    _write_report(run_root, task, result, stdout, stderr)
    return result


def _verify(
    task: TaskSpec,
    run_root: Path,
    cost_events: list[dict[str, Any]],
    *,
    stop_reason: str = "",
) -> dict[str, Any]:
    """判定任务是否通过，并组装结果字典（指标 + 判定 + 验证命令回显）。

    判定顺序与短路规则：
    1. 先把 cost 指标写进结果 —— **无论成败都上报**（早退会让人误以为 agent
       根本没跑，见下方注释）；
    1.5 挂起等确认（`stop_reason` 命中 `pending_confirmation` / `pending_more_steps`）
       → 单列 `status="blocked_by_confirmation"`，**不当作任务失败**（见下）；
    2. 期望文件缺一即失败（这类失败不再跑验证命令，因为没有可验证的东西）；
    3. 有 `test_command` 就跑它，退出码非 0 即失败；
    4. 全过才置 `status="completed"`。

    `stop_reason` 缺省为空串（trace 被关掉 / 读不到）：此时行为与改造前完全一致，
    不会把"不知道原因"误报成"因需确认而中止"。

    路径基准：期望文件与测试目录都相对 `run_root/"workspace"`，与
    `_apply_test_mode` 把 agent 根设为 `run_root` 是配套的（任务 prompt 里写的
    "workspace/…" 正好落在那里）。
    """
    result: dict[str, Any] = {
        "status": "failed",
        "reason": "",
        "stop_reason": stop_reason,
        "tests_pass": False,
        "expected_files": [],
        "calls": 0,
        "input_tokens": 0,
        "output_tokens": 0,
        "total_tokens": 0,
        "cache_hit_tokens": 0,
        "cache_miss_tokens": 0,
        "cache_hit_rate": 0.0,
        "total_cost": 0.0,
    }

    # 指标无论成败都上报：此前失败路径提前 return，把真实调用量全部丢成 0，
    # "缺少期望文件 + calls=0" 会让人误以为 agent 根本没跑。
    cost = _aggregate_cost(cost_events)
    result.update(
        {
            "calls": int(cost.get("requests") or 0),
            "input_tokens": int(cost.get("input_tokens") or 0),
            "output_tokens": int(cost.get("output_tokens") or 0),
            "total_tokens": int(cost.get("total_tokens") or 0),
            "cache_hit_tokens": int(cost.get("cache_hit_tokens") or 0),
            "cache_miss_tokens": int(cost.get("cache_miss_tokens") or 0),
            "cache_hit_rate": float(cost.get("cache_hit_rate") or 0.0),
            "total_cost": float(cost.get("total_cost") or 0),
        }
    )

    # 挂起等确认：这一轮**不是任务失败**——模型撞上破坏性命令的确认门禁，非交互
    # 运行无人可确认，于是停在半路。此前这里会被下面的"缺少期望文件"盖住，看报告
    # 的人因此去排查模型能力（2026-11 补上）。判定本身不放松：`status` 不是
    # `completed`，照旧不算通过；只是把原因单列出来。
    if _is_pending_stop_reason(stop_reason):
        result.update(
            {
                "status": BLOCKED_BY_CONFIRMATION,
                "reason": (
                    f"因需确认而中止（非任务失败）：stop_reason={stop_reason}。"
                    "非交互运行无人可确认，破坏性命令按权限策略挂起；"
                    "确认门禁触发的用例请改用 auto_allow_tools / 降低风险档，"
                    "或人工确认后重跑。已跳过期望文件与验证命令检查。"
                ),
            }
        )
        return result

    missing_files = []
    for relative in task.expected_files:
        # 期望路径一律相对**工作区**解析（task.expected_files 里写的是
        # "workspace/xxx" 或 "xxx" 两种风格，都落在 run_root/workspace 下）。
        path = (run_root / "workspace" / relative).resolve()
        if not path.is_file():
            missing_files.append(relative)
    if missing_files:
        result["reason"] = f"缺少期望文件：{', '.join(missing_files)}"
        return result
    # 文件齐了才回填 expected_files，让结果里这一项本身就代表"检查通过"。
    result["expected_files"] = list(task.expected_files)

    if task.test_command:
        # test_cwd 是**相对工作区目录**（run_root/workspace，即 prompt 里的 workspace/；
        # expected.json 里写的是 "."），因此这里必须补上 "workspace" 这一段。
        test_dir = (run_root / "workspace" / task.test_cwd).resolve()
        # 任务定义里写的是 "python3"/"python"（POSIX 惯例）；Windows 的
        # CreateProcess 不解析 .bat 垫片、又会命中 Store 占位符，统一替换成
        # 已解析的真实解释器。
        command = list(task.test_command)
        if command and command[0] in {"python", "python3"}:
            command[0] = str(PYTHON)
        completed = subprocess.run(
            command,
            cwd=str(test_dir),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=120,
            check=False,
        )
        result["tests_pass"] = completed.returncode == 0
        result["test_command_run"] = " ".join(command)
        result["test_cwd"] = str(test_dir)
        # stdout / stderr 只留末尾若干字符：完整输出可能有几十万字符，
        # 报告文件会被撑爆，而排查失败通常只需要看最后的报错。
        result["test_stdout"] = (completed.stdout or "")[-4000:]
        result["test_stderr"] = (completed.stderr or "")[-2000:]
        if not result["tests_pass"]:
            result["reason"] = "测试未通过。"
            return result

    # 走到这里说明期望文件齐全、且（若有）验证命令通过。
    result.update({"status": "completed", "reason": ""})
    return result


def _write_report(
    run_root: Path,
    task: TaskSpec,
    result: dict[str, Any],
    stdout: str,
    stderr: str,
) -> None:
    """把一次运行写成 `run_root/report.md`（人读的失败复盘材料）。

    报告是**纯文本拼接**而不是模板引擎：产物要在没有依赖的环境里也能读，
    而且它同时会被 `evaluate_failure` 当作评估模型的输入（取末尾若干字符），
    因此段序固定为"结论 → 指标 → 验证输出 → agent 输出"。
    """
    lines = [
        f"# Level 3 回归运行报告：{task.task_id}",
        "",
        f"- run_id: {result.get('run_id')}",
        f"- status: {result.get('status')}",
        f"- stop_reason: {result.get('stop_reason') or '(未知)'}",
    ]
    if result.get("reason"):
        lines.append(f"- reason: {result['reason']}")
    lines.extend(
        [
            f"- tests_pass: {result.get('tests_pass')}",
            f"- calls: {result.get('calls')}",
            f"- input_tokens: {result.get('input_tokens')}",
            f"- output_tokens: {result.get('output_tokens')}",
            f"- total_tokens: {result.get('total_tokens')}",
            f"- cache_hit_tokens: {result.get('cache_hit_tokens')}",
            f"- cache_miss_tokens: {result.get('cache_miss_tokens')}",
            f"- cache_hit_rate: {result.get('cache_hit_rate')}",
            f"- total_cost: {result.get('total_cost')}",
            "",
        ]
    )
    if result.get("test_command_run"):
        lines.extend(
            [
                "## 验证命令",
                "",
                f"- cwd: {result.get('test_cwd')}",
                f"- command: {result.get('test_command_run')}",
                "",
                "### 验证 stdout（末尾）",
                "",
                "```text",
                (result.get("test_stdout") or "(空)")[-3000:],
                "```",
                "",
                "### 验证 stderr（末尾）",
                "",
                "```text",
                (result.get("test_stderr") or "(空)")[-1500:],
                "```",
                "",
            ]
        )
    lines.extend(
        [
            "## stdout（末尾）",
            "",
            "```text",
            (stdout[-4000:] if stdout else "(空)"),
            "```",
            "",
            "## stderr（末尾）",
            "",
            "```text",
            (stderr[-2000:] if stderr else "(空)"),
            "```",
            "",
        ]
    )
    (run_root / "report.md").write_text("\n".join(lines), encoding="utf-8")


def _read_tail(path: Path, max_chars: int) -> str:
    """读文件末尾若干字符（不存在回空串）；文件比上限短就整体返回。"""
    if not path.is_file():
        return ""
    text = path.read_text(encoding="utf-8", errors="replace")
    return text[-max_chars:] if len(text) > max_chars else text


def evaluate_failure(task: TaskSpec, result: dict[str, Any]) -> dict[str, Any]:
    """任务失败后请 utility 模型做一次归因，写出 `evaluation.md` 并挂进结果。

    只在 `--evaluate` 时调用；任何失败都降级成结果里的 `evaluation` 字段，
    不改动原有判定：
    - LLM 调用异常 → `{"status": "error", ...}`（网络/鉴权问题，与任务无关）；
    - 返回内容不是单个 JSON 对象 → `{"status": "parse_error", ...}`，
      并把原始输出末尾附上便于人工看模型到底说了什么。

    注意喂给模型的 `task_state` **恒为空串**：旧的任务状态工具
    （TaskStateStore）已随编排子系统下线，字段保留只为维持 prompt 形状。
    同理 `problem_category` 里的 planning/evidence/git 是历史枚举，
    评估模型仍可能返回它们，不代表对应子系统还在。
    """
    run_id = str(result.get("run_id") or "")
    # 没有 run_id 说明任务连运行目录都没建起来（如 load_task 之后立刻抛错），
    # 此时没有报告可读，直接原样返回。
    if not run_id:
        return result
    run_root = RUNS_ROOT / run_id

    # 只给评估模型必要信息：prompt 截 3000 字符、报告取末尾 6000 字符。
    # "result" 里刻意只挑六个判据字段，避免把冗长的 test_stdout 重复喂一遍。
    context = {
        "task_id": task.task_id,
        "prompt": task.prompt[:3000],
        "result": {
            key: result.get(key)
            for key in (
                "status",
                "reason",
                "stop_reason",
                "tests_pass",
                "calls",
                "total_tokens",
                "total_cost",
            )
        },
        "stdout_stderr": _read_tail(run_root / "report.md", 6000),
        "task_state": "",
    }

    try:
        load_env()
        cfg = load_config()
        # 用 utility 角色：归因是后台杂活，不该占用主模型额度，也不该继承
        # primary 的 reasoning 档位。
        llm = create_llm(cfg, role="utility")
        response = llm.chat(
            [
                {"role": "system", "content": EVALUATOR_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": json.dumps(context, ensure_ascii=False),
                },
            ]
        )
    except Exception as exc:  # noqa: BLE001
        result["evaluation"] = {
            "status": "error",
            "reason": f"{type(exc).__name__}: {exc}",
        }
        return result

    try:
        payload, _ = json_loads_single_object(response)
        evaluation = {
            "status": "completed",
            "summary": str(payload.get("summary") or ""),
            "root_cause": str(payload.get("root_cause") or ""),
            "problem_category": str(payload.get("problem_category") or "other"),
            "evidence": list(payload.get("evidence") or []),
            "suggestions": list(payload.get("suggestions") or []),
        }
    except Exception as exc:  # noqa: BLE001
        evaluation = {
            "status": "parse_error",
            "reason": f"{type(exc).__name__}: {exc}",
            "raw": response[-4000:],
        }
    result["evaluation"] = evaluation
    evaluation_path = run_root / "evaluation.md"
    # 逐段拼接归档文件；各段都只在有值时出现，保证"没这条信息"就是没有这一段，
    # 而不是留下一行空标题让读者以为内容丢了。
    lines = [
        f"# 失败评估：{task.task_id}",
        "",
        f"- status: {evaluation.get('status')}",
    ]
    if evaluation.get("summary"):
        lines.append(f"- summary: {evaluation['summary']}")
    if evaluation.get("root_cause"):
        lines.append(f"- root_cause: {evaluation['root_cause']}")
    if evaluation.get("problem_category"):
        lines.append(f"- problem_category: {evaluation['problem_category']}")
    if evaluation.get("evidence"):
        lines.extend(["", "## evidence", ""])
        lines.extend(f"- {item}" for item in evaluation["evidence"])
    if evaluation.get("suggestions"):
        lines.extend(["", "## suggestions", ""])
        lines.extend(f"- {item}" for item in evaluation["suggestions"])
    if evaluation.get("raw"):
        lines.extend(["", "## raw", "", "```text", evaluation["raw"], "```"])
    evaluation_path.write_text("\n".join(lines), encoding="utf-8")
    return result


def main() -> int:
    """CLI 入口：`--task <id>` 或 `--all` 二选一，逐任务跑并把汇总追加落盘。

    返回值约定：没有可用任务时回 1（让调用方/CI 能看出"什么都没跑"），
    否则回 0 —— 任务本身失败**不算**脚本失败，失败信息在每条 result 里，
    由人工或上层工具判断（这与"脚本崩了"必须区分开）。
    """
    parser = argparse.ArgumentParser(description="Level 3 回归集 harness")
    # --task / --all 互斥且必填：不给参数时应当报用法错误，而不是默认跑全部
    # （每个任务都是真实 LLM 费用，默认全跑太危险）。
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--task", help="运行单个任务 id")
    group.add_argument("--all", action="store_true", help="运行全部任务")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="只准备运行目录并检查任务定义，不调用 LLM。",
    )
    parser.add_argument(
        "--evaluate",
        action="store_true",
        help="任务失败后调用评估 LLM 分析问题（默认关闭）。",
    )
    args = parser.parse_args()

    RUNS_ROOT.mkdir(parents=True, exist_ok=True)
    tasks = [args.task] if args.task else list_tasks()
    if not tasks:
        print("没有可用任务，请检查 level3_tasks/ 目录。")
        return 1

    summary: list[dict[str, Any]] = []
    for task_id in tasks:
        print(f"== 运行任务：{task_id} ==")
        task = load_task(task_id)
        try:
            result = run_task(task, dry_run=args.dry_run)
            # 只在"真的失败"时评估：completed（成功）、dry_run（没跑）、
            # skipped（未实现）、blocked_by_confirmation（挂起等确认，不是模型
            # 能力问题，归因结果只会是"它被门禁拦住了"）都不需要调评估 LLM，
            # 避免白烧一次 utility 调用。
            if (
                args.evaluate
                and result.get("status")
                not in {"completed", "dry_run", "skipped", BLOCKED_BY_CONFIRMATION}
            ):
                result = evaluate_failure(task, result)
        except Exception as exc:  # noqa: BLE001
            # 单个任务的准备/运行异常不能中断整批：把它降级成一条 status=error
            # 的结果，继续跑下一个任务，最后一起写进 summary。
            result = {
                "task_id": task_id,
                "run_id": "",
                "status": "error",
                "reason": f"{type(exc).__name__}: {exc}",
            }
        summary.append(result)
        print(json.dumps(result, ensure_ascii=False))

    # 汇总用**追加**写 summary.jsonl：多次运行的历史都留在一处，便于看趋势
    # （run_id 里带时间戳，能区分是哪一次）。每次运行也会各自落一份 report.md。
    summary_path = RUNS_ROOT / "summary.jsonl"
    with summary_path.open("a", encoding="utf-8") as handle:
        for item in summary:
            handle.write(json.dumps(item, ensure_ascii=False) + "\n")
    print(f"汇总已追加：{summary_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
