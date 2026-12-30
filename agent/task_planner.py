"""宏观 Planner（M3 T4，AGENTS.md §3 / §3.4 / §5 / §13）。

职责边界（§3.1 计划层，不执行任务）：

- 干净会话调用 LLM：system = 宏观规划提示词（``prompt/task_plan_macro.prompt``，
  以本文件位置锚定、不依赖 cwd）+ 可选的本机环境事实段（``env_facts``，见
  ``describe_planning_environment``），user = 用户目标原文；
- 前置确定性准入判断（§3.4）：LLM 判定不可编排（``admissible=false``）时直接
  拒绝、不硬拆，调用方据此降级为普通 tool call loop；
- ``admissible=true`` 时经 ``TaskPlan.from_dict`` 重建计划，交 ``validate_plan``
  做确定性校验（拓扑排序，有环拒绝——"无回环"是机械保证，§3.3）；
- 校验 / 解析失败进入**有界修复轮**（至多 ``max_repair_rounds`` 轮）：把错误
  逐条与上一轮原输出拼回 user 消息重调——提示词层面的有界重试，不是编排层
  回边；连续失败返回 ``ok=False``，不无限重试（§10 精神）。

错误面：

- prompt 文件缺失 / 不可读 → ``PlannerError``；
- LLM 调用异常 → ``PlannerError``（包装原异常）；
- 输出解析失败 / 计划结构畸形 / 校验失败不抛错，返回
  ``PlannerResult(ok=False, errors=...)``。

硬边界：仅标准库 + ``agent.task_plan``；LLM 只需实现
``.chat(messages: list[dict]) -> str``，不依赖 llm 包的具体类型。
"""

from __future__ import annotations

import json
import os
import platform
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

from agent.task_plan import TaskPlan, validate_plan
# 模型输出的围栏剥离只有一份实现（`agent/llm_json.py`）：本模块与 task_handoff
# （交接物）、memory.consolidation（记忆整理）此前各写一份且口径不同。
from agent.llm_json import strip_json_fence

# 缺省提示词相对仓库根的位置；以本文件（agent/）锚定，不依赖 cwd。
_DEFAULT_PROMPT_RELPATH = Path("prompt") / "task_plan_macro.prompt"

# 环境事实段的标题：模型据此知道"本节与上文示例冲突时以本节为准"。
_ENV_SECTION_HEADING = "# 本机运行环境（事实）"

# admissible=false 但未给出可读原因时的兜底文案。
_FALLBACK_REJECTION_REASON = "规划器判定该目标不适合拆阶段编排（未给出原因）。"


class PlannerError(Exception):
    """宏观 Planner 的运行错误：prompt 缺失 / 不可读、LLM 调用失败等。"""


@dataclass(frozen=True)
class PlannerResult:
    """一次 ``TaskPlanner.plan()`` 的结果。

    三种结局互斥：``ok=True``（产出合法计划）；准入拒绝（``rejection_reason``
    非空）；解析 / 校验失败（``errors`` 非空）。
    """

    # 是否产出了通过校验的计划。
    ok: bool
    # ok=True 时的计划；其余场景为 None。
    plan: TaskPlan | None = None
    # 准入拒绝原因（admissible=false 时面向用户的说明）；其余场景为空串。
    rejection_reason: str = ""
    # 准入拒绝时 Planner 附带的调研目标：拒绝但"先做一轮有界调研就有可能让目标
    # 变得可规划"时非空。编排器据此决定是否先派调研子任务、拿到结论再重新规划
    # （开关 task.research_then_replan 控制，编排层负责）；调研也帮不上时为空串，
    # 此时拒绝是最终结论。
    research_goal: str = ""
    # 最后一轮的解析 / 结构 / 校验错误（ok=False 且非准入拒绝时非空）。
    errors: list[str] = field(default_factory=list)
    # 全部 LLM 原始输出（含修复轮），按调用顺序。
    raw_outputs: list[str] = field(default_factory=list)
    # 实际发生的 LLM 调用次数（准入拒绝 = 1；连续失败 = 1 + 修复轮数）。
    llm_calls: int = 0


def parse_llm_payload(raw: str) -> tuple[dict | None, str | None]:
    """把 LLM 原始输出解析为 JSON 对象。

    成功返回 ``(payload, None)``；失败返回 ``(None, 面向修复轮的错误说明)``。
    """
    candidate = strip_json_fence(raw)
    try:
        payload = json.loads(candidate)
    except json.JSONDecodeError as exc:
        return None, (
            f"输出不是合法 JSON：第 {exc.lineno} 行第 {exc.colno} 列附近解析失败"
            f"（{exc.msg}）。请重新输出完整、可被 json.loads 直接解析的 JSON 对象。"
        )
    if not isinstance(payload, dict):
        return None, "输出必须是单个 JSON 对象（以 { 开始、以 } 结束）。"
    return payload, None


def repair_user_message(user_goal: str, errors: list[str], previous_output: str) -> str:
    """构造修复轮 user 消息：原目标 + 逐条错误 + 上一轮原输出。"""
    numbered = "\n".join(f"{index}. {error}" for index, error in enumerate(errors, 1))
    return (
        f"{user_goal}\n"
        "\n"
        "---\n"
        "上一轮输出未通过校验，存在如下问题：\n"
        f"{numbered}\n"
        "\n"
        "请针对以上问题修正，重新只输出一个完整 JSON 对象"
        "（禁止 Markdown 围栏与解释）。\n"
        "\n"
        "上一轮输出原文（仅供对照，不要原样重复）：\n"
        f"{previous_output}"
    )


def describe_planning_environment(python_command: str) -> list[str]:
    """把本机运行环境写成规划器可用的"事实"行（P1：环境事实注入规划 prompt）。

    为什么需要它：规划器是**干净无工具**会话——探测不到环境、读不到配置，
    却要产出 ``verify.commands``（验收命令，由执行器直接跑）。此前它只能照
    提示词示例写 ``python -m pytest …``，在本机（Store 占位符解释器、无
    pytest）必然失败，验收必挂、任务白跑。把本机事实直接讲给规划器，是不引入
    "命令翻译层"的可靠手段——与 ``agent_tools.command_tools.describe_shell_environment``
    给执行 agent 声明环境同一思路，但**内容刻意不同**：规划器没有工具，故不提
    工具白名单 / 工具优先级，只讲它写命令真正需要的三件事（环境与路径形态 /
    解释器 / 测试运行器）。

    只包含两类内容，且都跨机器成立：

    - **探测到的本机事实**：OS / shell，以及调用方（经
      ``config.resolve_python_command``）解析好的解释器命令——本函数不自行
      读配置，保持纯函数、无配置依赖；
    - **项目规则**：验收命令的书写形态（直接写解释器命令、统一用标准库
      unittest）。规则在任何机器上都成立，因此不会说谎；反之把"本机没有
      pytest"写成对探测结果的断言，在别的机器上就会变成假话。

    ``python_command`` 为空（调用方未解析出解释器）→ 返回空列表：此时宁可不
    注入，也不给规划器一段没有可执行内容可依的说明（system 与提示词文件保持
    字节一致）。
    """
    command = str(python_command or "").strip()
    if not command:
        return []
    if os.name == "nt":
        shell = "cmd.exe"
    else:
        # 与 describe_shell_environment 同口径：报真实 shell 名而非写死 sh。
        shell = Path(os.environ.get("SHELL") or "sh").name
    system = platform.system() or os.name
    return [
        f"- 运行环境：{system}；命令经 {shell} 执行，验收命令里的路径一律用 "
        "POSIX 相对路径（以工作区根为基准）。",
        f"- 本机 Python 解释器：`{command}`。凡涉及 Python 的验收命令必须直接"
        "写这个完整命令；不要写 `python` / `python3` / `py`——它们在本机是否"
        "可用未经解析确认，按习惯写会必然失败。",
        "- 测试运行器：统一用标准库 unittest（`-m unittest` / "
        "`unittest discover`）。本机不保证 pytest 可用，因此不要写 "
        "`-m pytest` 或 `pytest` 形态的验收命令。",
        f"- 据此，Python 验收命令的正确形态是：`{command} -m unittest discover "
        '-s tests -p "test_x.py"`（或 `-m unittest tests.test_x`）。',
    ]


class TaskPlanner:
    """宏观 Planner：干净会话生成 TaskPlan + 前置确定性准入判断（§3.4）。"""

    def __init__(
        self,
        llm,
        *,
        max_repair_rounds: int = 1,
        prompt_path: str | Path | None = None,
        env_facts: Sequence[str] | None = None,
    ) -> None:
        """``llm`` 只需实现 ``.chat(messages: list[dict]) -> str``。

        ``prompt_path`` 缺省指向仓库 ``prompt/task_plan_macro.prompt``（以本
        文件位置锚定）；``max_repair_rounds`` 为校验失败后的修复轮数上限。

        ``env_facts``（P1）：本机运行环境事实行（見
        ``describe_planning_environment``），非空时追加到 system 提示词末尾。
        缺省 / 空列表 → system 与提示词文件**字节一致**（既有调用方与测试的
        消息契约不变）；注入是纯追加，不改动提示词正文，修复轮沿用同一
        system（前缀稳定）。
        """
        self._llm = llm
        self._max_repair_rounds = max(0, int(max_repair_rounds))
        self._env_facts = tuple(
            str(line) for line in (env_facts or []) if str(line).strip()
        )
        if prompt_path is None:
            self._prompt_path = (
                Path(__file__).resolve().parent.parent / _DEFAULT_PROMPT_RELPATH
            )
        else:
            self._prompt_path = Path(prompt_path)

    # ---- 内部步骤 -------------------------------------------------------

    def _system_content(self, prompt_text: str) -> str:
        """system 消息正文：提示词正文（+ 非空时的环境事实段）。

        环境事实段追加在末尾并自称"事实"，是为了压过正文示例里的写法——
        提示词示例只是结构示意，本机能不能跑由事实段说了算。
        """
        if not self._env_facts:
            return prompt_text
        return (
            prompt_text.rstrip()
            + "\n\n"
            + _ENV_SECTION_HEADING
            + "\n\n"
            + "\n".join(self._env_facts)
        )

    def _load_prompt(self) -> str:
        """读取规划提示词；缺失 / 不可读 / 非 UTF-8 一律抛 ``PlannerError``。"""
        try:
            return self._prompt_path.read_text(encoding="utf-8")
        except OSError as exc:
            raise PlannerError(
                f"规划提示词文件缺失或不可读：{self._prompt_path}（{exc}）"
            ) from exc
        except UnicodeDecodeError as exc:
            raise PlannerError(
                f"规划提示词文件不是有效 UTF-8：{self._prompt_path}（{exc}）"
            ) from exc

    def _chat(self, messages: list[dict]) -> str:
        """调用 LLM 并统一错误面：任何异常包装为 ``PlannerError`` 上抛。"""
        try:
            return self._llm.chat(messages)
        except PlannerError:
            raise
        except Exception as exc:
            raise PlannerError(f"规划 LLM 调用失败：{exc!r}") from exc

    # ---- 对外入口 -------------------------------------------------------

    def plan(self, user_goal: str) -> PlannerResult:
        """生成宏观计划；准入拒绝 / 校验失败返回结果对象，绝不抛结构性错误。"""
        prompt_text = self._load_prompt()
        system_message = {
            "role": "system",
            "content": self._system_content(prompt_text),
        }
        raw_outputs: list[str] = []
        llm_calls = 0
        errors: list[str] = []

        user_content = user_goal
        # 1 次正式调用 + 至多 max_repair_rounds 轮修复；总调用数有界。
        for round_index in range(self._max_repair_rounds + 1):
            raw = self._chat([system_message, {"role": "user", "content": user_content}])
            llm_calls += 1
            raw_outputs.append(raw)

            payload, parse_error = parse_llm_payload(raw)
            if parse_error is not None:
                errors = [parse_error]
            elif payload.get("admissible") is False:
                # 前置确定性准入拒绝（§3.4）：探索型 / 试错型目标不硬拆。
                reason = payload.get("reason")
                if not isinstance(reason, str) or not reason.strip():
                    reason = _FALLBACK_REJECTION_REASON
                # 拒绝时可附带调研目标（"先调研就有可能让目标变得可规划"）；
                # 缺失 / 非字符串 / 空白一律视为未附带——编排层不会凭空编造调研目标。
                research_goal = payload.get("research_goal")
                if not isinstance(research_goal, str):
                    research_goal = ""
                return PlannerResult(
                    ok=False,
                    plan=None,
                    rejection_reason=reason,
                    research_goal=research_goal.strip(),
                    errors=[],
                    raw_outputs=raw_outputs,
                    llm_calls=llm_calls,
                )
            elif payload.get("admissible") is not True:
                errors = ['输出缺少布尔字段 "admissible"（必须为 true 或 false）。']
            else:
                try:
                    plan = TaskPlan.from_dict(payload)
                    validation = validate_plan(plan)
                except Exception as exc:  # 结构畸形（如 verify 不是对象）转修复轮，不崩溃
                    errors = [f"计划结构不符合契约模式：{exc!r}"]
                else:
                    if validation.ok:
                        return PlannerResult(
                            ok=True,
                            plan=plan,
                            rejection_reason="",
                            errors=[],
                            raw_outputs=raw_outputs,
                            llm_calls=llm_calls,
                        )
                    errors = list(validation.errors)

            if round_index < self._max_repair_rounds:
                user_content = repair_user_message(user_goal, errors, raw)

        return PlannerResult(
            ok=False,
            plan=None,
            rejection_reason="",
            errors=errors,
            raw_outputs=raw_outputs,
            llm_calls=llm_calls,
        )
