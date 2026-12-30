"""CLI 入口：本地 AI Agent 原型的交互式命令行前端。

职责：
- REPL 主循环（`main`）：加载 `.env` / `config.json` → 装配 LLM、工具注册表、
  记忆、人格、Skill 与 mediator → 构造 `HarnessSession` → 逐行读入用户输入，
  交给 `handle_message`；
- `handle_message` 里的**斜杠命令路由**（`/`、`/quit`、`/cost`、`/memory`、
  `/rollback`、`/pending`、`/trace`、`/confirm`、`/reject`、`/skills`、`/mode`、
  `/voice`、`/tools`、`/tool`、`/task`、`/run-file`）；
- 普通输入的产品侧流水线：mediator 预处理 → 交给
  `HarnessSession.run_turn` 跑完一轮 → 打印最终回复 → 登记挂起的会话；
- CLI 专属的展示函数（成本汇总、trace 列表/详情、pending 列表、重要记忆、
  技能与工具清单）。

架构现状（**不要**照 `README.md` 里任务编排/evidence/旧循环的章节理解）：
- turn 生命周期（trace / cost / progress / pending / postprocess / 收尾钩子）已
  收敛到 `harness/session.py:HarnessSession`，本文件只做命令分发与提示打印；
- **mediator 前后处理整块已搬到 `旧版实现`**（2026-11，约 660 行；
  生产上三个开关在配置解析层恒为 `false`，所以那条流水线实际是"原样透传"，连本地
  闲聊分类器都走不到——见该模块的 docstring）。本文件只从那里取自己真正用到的 3 个
  名字（`MediatorPostprocessor` 与预处理两个函数），测试直接从 `deprecated` 导入；
- 运行时 prompt 适配 `build_runtime_tool_use_prompt` 已搬到根模块
  `runtime_prompt.py`（两个服务端入口也要用它，不能让它们 import 整个 CLI 入口）；
- agent 走 `harness/runner.py:HarnessRunner` + `harness/loop.py:LoopEngine`：
  全量工具 schema 作为**静态前缀**（会话级 `PrefixProfile` 快照固化），不做逐轮
  工具选择、无 evidence / next_step 嵌入式决策，允许名单 = 全部注册工具；
- **`/task` 与 `/run-file` 已恢复为新编排入口（M3）**：把目标（或文件内容）交给
  `agent/task_orchestrator.py:TaskOrchestrator` 同步拆解执行，结局呈现见
  `handle_task_command`（设计见 `AGENTS.md`）；
- 权限/步数暂停有两条恢复路径：进程内（`_PAUSED_SESSIONS` 复用同一个 session
  与 runner）与重启级（`data/pending_loop.json` 的 `LoopState` 快照重建 runner）。

不变量：
- 只有 `handle_message` 识别斜杠命令，且每条必须是"精确匹配 或
  `startswith("/cmd ")`"成对书写，否则带参写法会掉进兜底分支；
- 挂起的会话在**调用点**登记（`handle_message` / `handle_confirm_command`），
  不在 `main` 里登记——必须登记真正跑出该轮 pending 的那个 session。

相关文档：`docs/development-progress.md`（现状基线）、`docs/config-reference.md`（配置项）、
`内部重构记录`（重构进度）。
"""

import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from agent import AgentErrorEvent, AgentErrorType
from agent import AgentTraceLogger, AgentTraceStore
from agent import CliProgressSink
from agent import CompositeProgressSink
from agent import NoopProgressSink
from agent import ProgressSink
from agent.trace_format import CLI_STYLE, one_line as _one_line, trace_detail_lines
# 挂起项的确认恢复（四象限状态机）唯一实现在 harness/resume.py，与 webapp 共用。
from harness.resume import complete_pending, resume_pending
from agent.task_orchestrator import OrchestrationResult
# 目标长度上限与编排服务层：`task` 工具与 /task 共用同一份装配与同一个上限
# （常量定义已迁到 agent/task_service.py，本模块继续从自己的命名空间导出它，
# 既有 `from chat import TASK_GOAL_MAX_CHARS` 的引用不受影响）。
from agent.task_service import (
    TASK_GOAL_MAX_CHARS,
    TaskOrchestrationService,
    TaskServiceError,
)
from agent import format_user_error
from agent import ToolPermissionPolicy
from agent_tools import ToolRegistry
# task 工具从**子模块**直接导入，不经 `agent_tools/__init__`：那个包入口一旦在
# import 期拉起 task_tools，就会形成 agent_tools → agent → harness.adapters →
# agent_tools 的循环（见 agent_tools/__init__.py 的说明第 5 点）。
from agent_tools.task_tools import register_task_tools
from agent_modes import ModeRouter, ModeRuntime
from harness.pending import LoopState, LoopStateStore
from harness.conversation import ConversationLog
from rollback import (
    describe_plan,
    pending_states_block_rollback,
    rollback_conversation,
    rollback_keep_turns_from_args,
)
from harness.session import (
    HarnessSession,
    TurnContext,
    TurnRequest,
)
from config import (
    ConfigFileNotFoundError,
    TaskConfig,
    create_llm,
    credential_hint,
    load_config,
    load_env,
    missing_credentials,
    resolve_python_command,
)
from cost import ConversationTraceLogger, CostTracker, CostTrackingLLM
from llm import BaseLLM, LLMError
from memory import ConversationMemory, ImportantMemoryStore
from memory.important import MEMORY_TYPES
from post_turn import restore_memory_from_log, update_persona_at_session_end
from prompt import (
    load_memory_consolidation_prompt,
    load_persona_update_prompt,
)
from prompt.assembler import TemplatePromptAssembler
# 三入口共用的装配构造器（运行时 prompt 适配、注册表、模式运行时、收尾钩子、
# 存储路径、会话线）。抽出的原因见该模块的 docstring。
from runtime_assembly import (
    build_agent_run_config,
    build_mode_runtimes_for,
    build_persona_profile,
    build_registry_from_config,
    build_turn_hooks_for,
    build_verification_policy,
    new_mode_line,
    resolve_engine_paths,
)
from skills import MultiRootSkillProvider, SkillProvider
from time_context import attach_time_stamp
from voice_host import VoiceHost, VoiceTurnOutcome


# `/` 命令清单：既是帮助文本，也是"已实现命令"的唯一登记处（新增命令时改这里
# 与 handle_message 的分发两处）。带参命令的用法写在描述里。
COMMANDS = {
    "/cost": "查看当前进程内 LLM 调用成本和分阶段统计",
    "/memory": "查看重要记忆；可用：/memory add <type> <content>，/memory delete <id>",
    "/pending": "查看等待确认的工具调用",
    "/rollback": "回滚对话记录到指定轮（只撤历史、不动文件）；用法：/rollback 撤上一轮，或 /rollback --to-turn <N> 保留前 N 轮",
    "/task": "把目标交给任务编排器拆解执行；用法：/task <目标>，或 /task --resume 从落盘安全点续跑",
    "/run-file": "把文件内容作为目标交给任务编排器；用法：/run-file <路径>",
    "/trace": "查看 Agent trace 日志；用法：/trace help",
    "/confirm": "确认执行等待中的工具调用；用法：/confirm <id>",
    "/reject": "拒绝等待中的工具调用；用法：/reject <id>",
    "/skills": "查看已发现 Skills（技能不再参与自动选择，仅列出）",
    "/mode": "查看/切换 agent 模式；用法：/mode [名称]",
    "/voice": "语音会话：按住 PTT 键说话、回复自动播报；Ctrl+C 退出（用法：/voice [on|config]，config=查看当前生效语音配置）",
    "/tools": "查看已注册 Agent 工具；/tools for <query> 查看相关工具",
    "/tool": "调用工具；用法：/tool <name> <json 参数>",
    "/quit": "退出 chat",
}


# 进程内权限/步数暂停注册表：action_id -> HarnessSession。
# 暂停现场同时经 LoopStateStore 落盘，重启后 /confirm 从 store 恢复。
# 之所以还要这张进程内表：只有复用"跑出该轮 pending 的那个 session"才能沿用同一个
# runner 续跑（模型不必重看历史）；落盘快照只是重启后的降级路径。
_PAUSED_SESSIONS: dict[str, HarnessSession] = {}

# CLI 的会话 id（决定 data/sessions/<id>.jsonl）。同一 id 重启后继续同一会话；
# 测试模式会追加 -test 后缀，避免回归流程污染日常对话记录。
CLI_SESSION_ID = "cli"


@dataclass(frozen=True)
class _CliModeContext:
    """CLI 侧一个模式的完整会话现场（M2 多模式）。

    `ModeRuntime`（agent_modes.py）持有入口无关产物；本类绑定入口级对象：
    每条模式线一份会话记录（session_id 带 `#<模式名>` 后缀）与一份会话记忆。
    **记忆按线隔离是刻意的**：`post_turn` 的压缩前沿不变量假设
    `ConversationMemory` 与 `ConversationLog` 一一对应（compact 标记声明的
    前沿必须与摘要覆盖范围一致），两条线共享一份记忆会让标记互相踩；
    长期重要记忆（`ImportantMemoryStore`）与人格仍全局共享。
    """

    runtime: ModeRuntime
    memory: ConversationMemory
    conversation_log: ConversationLog
    session: HarnessSession


@dataclass(frozen=True)
class CliRuntime:
    """CLI 的**入口级**依赖（与模式无关、整场会话共享的那部分）。

    `handle_message` 改造前收 **31 个参数**：其中"模式相关"的（session、会话记忆、
    前缀快照、人格、system / tool_use prompt、字符预算）已经由 `_CliModeContext`
    带；本类装剩下的入口级对象，于是调用点从"抄 30 个实参"变成 `runtime` 一个参数。

    字段分成三组（都只是搬运，本类不做任何推导）：

    - **LLM / 记账**：`cost_tracker`、`trace_logger`；
    - **持久化与展示**：`important_memory_store`、`loop_state_store`、
      `tool_registry`、`progress_sink`、`skill_provider`；
    - **任务编排与配置**：`llm_client`（编排器的主 LLM）、`task_config`、
      `workspace_root`（`/task` 的工作区根）、`tool_permission_policy`、
      `python_command`、`test_mode`、`mode_router` 与 `retry_config`。

    默认值一律是"未注入也不崩"：`/task` 相关项为 None 时不报错、只给"不可用"提示
    （测试与历史调用方就是这样用的）。
    """

    # ---- LLM / 记账 ----
    cost_tracker: Any
    trace_logger: Any
    # ---- 持久化与展示 ----
    important_memory_store: Any
    loop_state_store: Any
    tool_registry: Any
    progress_sink: Any
    skill_provider: Any
    # ---- 配置与任务编排 ----
    retry_config: Any
    # workspace_root：M3 起 `/task`、`/run-file` 用它作为任务编排的工作区根
    # （路径归一化/守卫其余都仍在工具注册表内部完成）。
    workspace_root: str = "."
    test_mode: bool = False
    # 多模式（M2）：`/mode` 命令的路由器。仅用于命令分发——本函数跑的 turn 一律用
    # 传入的 `mode_context`（REPL 每轮从 router 取当前模式现场，切换下一轮生效）。
    mode_router: ModeRouter | None = None
    # 任务编排（M3）：`llm_client` 是主 LLM 客户端（规划/把控共用它）；未注入时
    # `/task`、`/run-file` 只给"不可用"提示，不会崩溃。
    llm_client: BaseLLM | None = None
    task_config: TaskConfig | None = None
    # 任务执行 agent 的工具授权策略（P0 接线）：不注入时任务会话只剩"只读"
    # 缺省门禁（写不了文件、跑不了命令）。
    tool_permission_policy: Any = None
    # 本机解析出的 Python 解释器命令（P1）：进规划器的环境事实段，使验收命令按
    # 本机解释器与测试运行器（unittest）书写，而不是照提示词示例写 pytest。
    python_command: str = ""


def print_pending_notice(ctx: TurnContext, state: LoopState) -> None:
    """CLI 专属提示：打印 /confirm、/reject 用法（经 on_pending_notice 注入）。

    内容与改造前 `_pause_agent_run_for_confirmation` / `..._for_continuation`
    的打印段逐行等价；会话注册改由调用方在 run_turn/resume 返回后完成。

    `state.id` 是用户后续要敲进 `/confirm <id>` 的动作 id；两类挂起（approval /
    continuation）只是提示语不同，命令格式一致。这里只打印、不落盘也不登记，
    因为它由 `TurnHooks.on_turn_pending` 触发，此刻调用方还没拿到 ctx。
    """
    if state.action_type == "continuation":
        # continuation 类挂起没有具体工具，因此不显示参数，只说明"还能继续几轮"。
        lines = [
            "工具调用已达到步数上限，等待确认后继续。",
            "确认继续请输入：",
            f"/confirm {state.id}",
            "拒绝请输入：",
            f"/reject {state.id}",
        ]
        print("\n".join(lines))
        return

    pending_request = state.tool_call
    # approval 类挂起必须挂着一个具体工具请求；Defensive 地对 None 做容错，
    # 使快照损坏时只显示 `?` 而不是在这里抛异常（提示打印不该让 turn 失败）。
    tool_name = pending_request.tool_name if pending_request is not None else "?"
    arguments = (
        json.dumps(pending_request.arguments, ensure_ascii=False)
        if pending_request is not None
        else "{}"
    )
    lines = [
        f"工具调用等待确认：{tool_name}。",
        f"参数：{arguments}",
        "确认执行请输入：",
        f"/confirm {state.id}",
        "拒绝请输入：",
        f"/reject {state.id}",
    ]
    print("\n".join(lines))


def register_paused_session(session: HarnessSession, ctx: TurnContext) -> None:
    """把挂起中的会话登记进进程内注册表，供 /confirm 走同 runner 续跑。"""
    if ctx.pending_action_id:
        _PAUSED_SESSIONS[ctx.pending_action_id] = session


def show_commands() -> None:
    """打印 `/` 命令清单（内容取自 COMMANDS，保证帮助与实现同源）。"""
    print("可用功能：")
    for command, description in COMMANDS.items():
        print(f"  {command}  {description}")


def _is_command(message: str, command: str) -> bool:
    """这条输入是否是该命令：裸命令或"命令 + 空格 + 参数"两种写法都算。

    分发处一律调它，不手写 `message == "/x" or message.startswith("/x ")` ——
    那个 idiom 在 `handle_message` 里重复了十几次，且**只写一半就漏**：只写
    `startswith` 会漏掉裸命令，只写精确匹配会漏掉带参写法（本模块的不变量）。
    """
    return message == command or message.startswith(f"{command} ")


def handle_message(
    message: str,
    mode_context: _CliModeContext,
    runtime: CliRuntime,
    *,
    voice_controller: VoiceHost | None = None,
) -> VoiceTurnOutcome | None:
    """处理一条 CLI 输入；turn 生命周期全部交给 HarnessSession。

    入参只有三个对象（2026-11 收口）：

    - `mode_context`：**模式相关**的现场（该模式的 session / 会话记忆 / 运行时
      产物：前缀快照、人格、system / tool_use prompt、字符预算）；
    - `runtime`：**入口级**依赖（三个入口共享的那些对象，见 `CliRuntime`）；
    - `voice_controller`：唯一的调用点差异 —— 只有 REPL 传（语音回调不传，
      否则语音循环里识别出 `/voice` 会递归进会话）。

    改造前这里有 **31 个参数**，两个调用点各抄了 30 个实参、只差一个
    `voice_controller`；而参数里大部分是**位置**传的，漏一个就是静默错位。

    分发结构（顺序敏感，新增命令时照此模式插入）：
    1. 无参命令走精确匹配（`/`、`/quit`、`/cost`、`/pending`）；
    2. 可能带参的命令一律写 `_is_command(message, "/cmd")`（精确匹配与带参写法
       一次覆盖；别手写 `startswith` 那一半，会漏掉裸命令）；
    3. `/task`、`/run-file` 交给任务编排器同步拆解执行（M3 新入口）；
    4. `/mode` 走多模式路由器（未启用时给出配置提示）；`/voice` 走语音会话宿主；
    5. 普通输入（不以 `/` 开头）落到函数末尾的 agent 流水线；
    6. 其余 `/xxx` 由最后的兜底分支提示"未知功能"。

    返回值：agent 轮 / 降级轮 / 闲聊轮返回 `VoiceTurnOutcome`（response 给语音
    播报、pending_action_id 给语音确认映射），纯展示类命令返回 None。

    普通输入的流水线：
    重要记忆上下文（测试模式恒为空）→ mediator 预处理（未启用则原样透传）→
    若 mediator 判定不该跑 agent 则直接答复并记入记忆并返回 →
    `session.run_turn` 完成一轮（trace/cost/postprocess/收尾钩子都在里面）→
    打印最终回复 → 登记可能产生的挂起会话。

    【2026-09】技能规划与选择已从本流水线删除（技能不再进 prompt，见
    docs/development-progress.md）；`skill_provider` 参数只服务 `/skills` 命令的展示。
    """
    # 局部别名：本函数正文长，模式现场的两个高频对象取短名，其余一律
    # `runtime.<字段>` 直读（哪半边是模式相关的、哪半边是入口级的，一眼可分）。
    session = mode_context.session
    memory = mode_context.memory
    mode = mode_context.runtime

    if message == "/":
        show_commands()
        return

    # `/quit` 用抛异常通知 main 的 REPL 收尾，与 Ctrl-C/EOF 走同一条退出路径。
    if message == "/quit":
        raise EOFError

    # 成本与 pending 都读进程内状态（CostTracker / LoopStateStore），不发请求。
    if message == "/cost":
        show_cost_summary(runtime.cost_tracker)
        return

    # `/memory` 的写操作在测试模式下被自身的 test_mode 参数拦下。
    if _is_command(message, "/memory"):
        handle_memory_command(
            message,
            runtime.important_memory_store,
            test_mode=runtime.test_mode,
        )
        return

    if message == "/pending":
        show_pending_actions(runtime.loop_state_store)
        return

    # 回滚对话记录（v1：只撤消息流的历史注入，不动文件）。有未确认挂起时拒绝：
    # 挂起轮的消息还没落盘，下一轮开头会被 close_abandoned_turn 补写回流。
    if _is_command(message, "/rollback"):
        handle_rollback_command(
            message,
            session=session,
            memory=memory,
            loop_state_store=runtime.loop_state_store,
        )
        return

    # 任务编排（M3）：/task、/run-file 交给 TaskOrchestrator 同步拆解执行；
    # llm_client / task_config 未注入（历史调用方）时由命令函数给"不可用"提示。
    if _is_command(message, "/task"):
        handle_task_command(
            message,
            llm_client=runtime.llm_client,
            tool_registry=runtime.tool_registry,
            task_config=runtime.task_config,
            workspace_root=runtime.workspace_root,
            permission_policy=runtime.tool_permission_policy,
            python_command=runtime.python_command,
            progress_sink=runtime.progress_sink,
        )
        return
    if _is_command(message, "/run-file"):
        handle_run_file_command(
            message,
            llm_client=runtime.llm_client,
            tool_registry=runtime.tool_registry,
            task_config=runtime.task_config,
            workspace_root=runtime.workspace_root,
            permission_policy=runtime.tool_permission_policy,
            python_command=runtime.python_command,
            progress_sink=runtime.progress_sink,
        )
        return

    # trace 读取器挂在 trace_logger 上的落盘路径（与写 trace 用的是同一份配置）。
    if _is_command(message, "/trace"):
        handle_trace_command(message, runtime.trace_logger.log_path)
        return

    # confirm/reject 需要 session 与 LoopStateStore：前者用于进程内恢复，
    # 后者用于重启级恢复与状态流转。/confirm 的恢复轮回复要返回给语音循环播报。
    if _is_command(message, "/confirm"):
        confirmed_reply = handle_confirm_command(
            message,
            runtime.loop_state_store,
            session,
        )
        return VoiceTurnOutcome(response=confirmed_reply or "")
    if _is_command(message, "/reject"):
        handle_reject_command(message, runtime.loop_state_store)
        return

    if _is_command(message, "/skills"):
        handle_skills_command(message, runtime.skill_provider)
        return

    if _is_command(message, "/mode"):
        handle_mode_command(message, runtime.mode_router)
        return

    # 语音会话（v1）：/voice 的宿主由 main() 构造注入；嵌套调用（语音循环里
    # 再来一条 /voice）拿到 None，只会得到提示而不会递归进入会话。
    if _is_command(message, "/voice"):
        if voice_controller is None:
            print("语音功能不可用：未注入 voice 控制器（仅 CLI 入口可用）。")
        else:
            voice_controller.handle_command(message)
        return

    # `/tools` 只做清单/关键词检索，**不会**触发 LLM 的逐轮工具选择
    # （新语义下工具 schema 全量静态进前缀，没有可切换的候选集）。
    if _is_command(message, "/tools"):
        handle_tools_command(message, runtime.tool_registry)
        return

    if _is_command(message, "/tool"):
        handle_tool_command(message, runtime.tool_registry)
        return

    # 兜底：任何未识别的 `/xxx` 都在此结束，不会误当作用户消息送进 agent。
    if message.startswith("/"):
        print("未知功能。输入 / 查看可用功能。")
        return

    try:
        # 测试模式不注入重要记忆（隔离长期记忆，见 RuntimeConfig）。
        important_memory_context = (
            ""
            if runtime.test_mode
            else runtime.important_memory_store.build_prompt_context()
        )
        # 当前时间戳只挂在这份"模型可见"的文本上（见 time_context.py）：`message`
        # 原话继续用于会话记录与 cost 标签，展示与历史都不受影响；且它落在当轮
        # tail，稳定前缀字节不变。
        agent_task = attach_time_stamp(message)
        # 不做逐轮工具选择：全量工具 schema 静态放入前缀（system/safety 之后），
        # 保证跨轮/跨请求前缀字节稳定；允许名单 = 全部可用工具。
        # 前缀输入优先取自会话级 PrefixProfile 快照（system/safety/schema 冻结，
        # 会话中不受注册表/文件变化影响）；未提供快照时回退到每次重新组装。
        # 技能同理：技能选择（规划 → 打分 → 注入技能段）已于 2026-09 整体下线，
        # 仓库里只保留技能文本；prompt 不再注入任何技能段。
        if mode.prefix_profile is not None:
            fallback_tool_specs: list[dict] = []
        else:
            fallback_tool_specs = runtime.tool_registry.specs_for_names(
                [
                    tool.name
                    for tool in runtime.tool_registry.list()
                ]
            )
        ctx = session.run_turn(
            TurnRequest(
                message=message,
                # agent_task 给 prompt 与 trace 用；message 是原话（会话记录与
                # cost scope 的标签都以原话为准，便于回看用户到底说了什么）。
                agent_task=agent_task,
                persona=mode.persona,
                prefix=mode.prefix_profile,
                system_prompt=mode.definition.system_prompt,
                tool_use_prompt=mode.definition.tool_use_prompt,
                tool_specs=fallback_tool_specs,
                important_memory_context=important_memory_context,
                conversation_summary=memory.conversation_summary,
                active_constraints=memory.active_constraints,
                recent_messages=memory.recent_messages,
                # 批次标签只进 cost / trace 元数据，不影响请求内容。
                # 多模式下记一份模式名（trace 侧的 mode 标记由
                # HarnessSession(mode_name=...) 写进 trace.config）。
                cost_scope_kind="agent_turn",
                cost_scope_labels={
                    **(
                        {"mode": runtime.mode_router.current_name}
                        if runtime.mode_router is not None
                        else {}
                    ),
                },
                # 输出端 mediator 的 trace 事件类型（CLI 用这个专属名字，
                # 默认值 "postprocess" 留给其他入口）。
                postprocess_event_type="mediator_postprocess",
                # 0 在配置里表示"不限制"，而 TurnRequest 用 None 表达同一语义。
                max_prompt_characters=mode.max_prompt_characters or None,
            )
        )
        print(ctx.final_response)
        # 挂起轮：登记进程内会话，等 /confirm 或 /reject（提示由钩子打印）。
        # 只有 ctx.pending_action_id 非空时才真的入表。注意落盘时机由门面决定：
        # 完成轮在本行之前已追加进会话记录，挂起轮则**不记**（等恢复轮产出真实
        # 回复再记，免得把"需要确认"的过程提示写进对话）。
        register_paused_session(session, ctx)
        return VoiceTurnOutcome(
            response=ctx.final_response,
            pending_action_id=ctx.pending_action_id,
        )
    except LLMError as exc:
        # LLM 调用失败：写 error trace 并降级成用户可读文案，**不**中断 REPL
        # （单轮失败不该让整个会话退出）。注意 response 在 try 之外使用，
        # 因此成功路径必须先 return，否则会 NameError。
        error = AgentErrorEvent(
            error_type=AgentErrorType.LLM_CALL.value,
            phase="chat_turn",
            message=str(exc),
            user_message=message,
            retryable=True,
            degraded=False,
            exception_type=type(exc).__name__,
        )
        runtime.trace_logger.write_error(error)
        response = format_user_error(error)

    print(response)
    # LLM 失败的用户可读提示也返回：语音循环会把它读出来。
    return VoiceTurnOutcome(response=response)


def handle_memory_command(
    message: str,
    store: ImportantMemoryStore,
    *,
    test_mode: bool = False,
) -> None:
    """`/memory` 子命令分发：查看 / types / add / delete。

    `maxsplit=3` 是为了让 `add` 的 content 能带空格（`/memory add pref a b c`）。
    测试模式下 **写入类子命令被拦下**（`add` / `delete`），读取不受影响：
    重要记忆库在测试模式本来就是另一个文件（`data/test_important_memories.sqlite`），
    但仍要挡住手动写入，避免用测试模式"临时记一笔"污染库。
    """
    parts = message.split(maxsplit=3)

    # 裸 `/memory` 与 `/memory list|show` 等价，都走列表展示。
    if len(parts) == 1 or (len(parts) == 2 and parts[1] in {"list", "show"}):
        show_important_memories(store)
        return

    command = parts[1]
    if command == "types":
        print("可用重要记忆类型：")
        for memory_type in sorted(MEMORY_TYPES):
            print(f"  {memory_type}")
        return

    if command == "add":
        if test_mode:
            # 见 docstring：测试模式只挡写、不挡读。
            print("测试模式不写入重要记忆。")
            return

        # parts[2] 是 type、parts[3] 是 content（因为 maxsplit=3，content 可含空格）。
        if len(parts) < 4:
            print("用法：/memory add <type> <content>")
            print(f"可用类型：{', '.join(sorted(MEMORY_TYPES))}")
            return

        memory_type = parts[2]
        content = parts[3]
        try:
            # store 负责校验 type 是否在 MEMORY_TYPES 内，非法就抛 ValueError；
            # 这里只做展示层转换，不重复实现校验规则。
            memory = store.add(memory_type=memory_type, content=content)
        except ValueError as exc:
            print(str(exc))
            return

        print(f"已保存重要记忆：{memory.id} [{memory.type}] {memory.content}")
        return

    if command == "delete":
        if test_mode:
            print("测试模式不修改重要记忆。")
            return

        if len(parts) < 3:
            print("用法：/memory delete <id>")
            return

        memory_id = parts[2]
        # delete 是软删除（置为 deleted 而非物理删除），因此删不存在的 id 只提示
        # "找不到 active 状态"，不会报错。
        if store.delete(memory_id):
            print(f"已删除重要记忆：{memory_id}")
        else:
            print(f"找不到 active 状态的重要记忆：{memory_id}")
        return

    print("未知 memory 命令。可用：/memory、/memory types、/memory add、/memory delete")


def show_important_memories(store: ImportantMemoryStore) -> None:
    """列出全部重要记忆（id / 类型 / 优先级 / 敏感度 / 正文）。"""
    memories = store.list()
    if not memories:
        print("暂无重要记忆。")
        return

    print("重要记忆：")
    for memory in memories:
        print(
            f"  {memory.id}  [{memory.type}]  "
            f"priority={memory.priority} sensitivity={memory.sensitivity}"
        )
        print(f"    {memory.content}")


def show_cost_summary(tracker: CostTracker) -> None:
    """打印 `/cost`：**当前进程内**的成本汇总与分阶段（by_kind）明细。

    注意这是进程内统计（`CostTracker` 的内存态），重启即清零；落盘的历史成本在
    `logging.cost_path` 指向的 JSONL 里，需要跨进程统计请读那个文件。
    `cache_hit_rate` 未提供时按 0 显示，因此老版本 summary 也不会报 KeyError。
    """
    summary = tracker.summary()
    print("LLM 调用成本：")
    print(f"  requests: {summary['requests']}")
    print(f"  input_tokens: {summary['input_tokens']}")
    print(f"  output_tokens: {summary['output_tokens']}")
    print(f"  total_tokens: {summary['total_tokens']}")
    print(f"  cache_hit_tokens: {summary.get('cache_hit_tokens', 0)}")
    print(f"  cache_miss_tokens: {summary.get('cache_miss_tokens', 0)}")
    print(f"  cache_hit_rate: {summary.get('cache_hit_rate', 0.0):.2%}")
    print(f"  estimated_total_tokens: {summary['estimated_total_tokens']}")
    print(f"  total_cost: {summary['total_cost']} {summary['currency']}")

    by_kind = summary.get("by_kind") or {}
    # 没有任何分阶段记录时不打印空表头（by_kind 为空通常是本进程还没跑过 turn）。
    if not by_kind:
        return

    print("分阶段统计：")
    for kind, bucket in by_kind.items():
        print(
            f"  {kind}: requests={bucket['requests']} "
            f"tokens={bucket['total_tokens']} "
            f"estimated={bucket['estimated_total_tokens']} "
            f"cost={bucket['total_cost']} {summary['currency']}"
        )


def _drop_stale_paused_sessions(loop_state_store: LoopStateStore) -> None:
    """清掉进程内暂停表里已无 pending 状态的陈旧项。

    回滚之后，指向被撤回轮次的挂起现场（无论是否已被确认/拒绝）都再无恢复价值：
    它们的 context 快照里的消息已经不在流里。只按"当前仍 pending 的 id"保留，
    避免误删别人还能用的现场。
    """
    live = {state.id for state in loop_state_store.pending()}
    for action_id in [key for key in _PAUSED_SESSIONS if key not in live]:
        _PAUSED_SESSIONS.pop(action_id, None)


def handle_rollback_command(
    message: str,
    *,
    session: HarnessSession,
    memory: ConversationMemory,
    loop_state_store: LoopStateStore,
) -> None:
    """`/rollback`：把会话消息流撤回到第 N 轮（v1：只撤历史，不动文件）。

    语义：追加一条 retract 标记点名第 N+1..末轮的消息与轮标记（记录层原文一行
    不改），下一轮的历史注入立即按此重放；产品记忆随后用记录层重同步。详见
    `rollback.py` 的模块文档（动机、边界与"为什么拒绝挂起中回滚"）。

    所有拒绝/失败都只打印原因不抛异常——REPL 要继续收下一行输入。
    """
    log = session.conversation_log
    if log is None or not log.enabled:
        print("未配置会话记录（或记录被禁用），无法回滚。")
        return

    argument = message[len("/rollback"):].strip()
    try:
        keep_turns, _ = rollback_keep_turns_from_args(log.turn_count(), argument)
    except ValueError as exc:
        print(str(exc))
        return

    blocking = pending_states_block_rollback(loop_state_store)
    if blocking or _PAUSED_SESSIONS:
        print(
            "有等待确认的工具调用：先 /confirm 或 /reject 处理完再回滚"
            "（挂起轮的消息尚未落盘，直接回滚会被补写回流）。"
        )
        return

    try:
        plan = rollback_conversation(log, keep_turns)
    except ValueError as exc:
        print(str(exc))
        return

    # 记忆与记录层重同步（摘要/最近消息都从当前流重建），否则 memory 仍持有
    # 被撤回轮的残留，下一轮的 recent_messages 会把它们又 inject 回去。
    restore_memory_from_log(memory, log)
    _drop_stale_paused_sessions(loop_state_store)

    print(describe_plan(plan))
    if plan.marker is not None:
        print(
            "提示：下一轮起历史按此重放；已落盘字节不变（只减少注入），"
            "文件内容未动。"
        )


def show_pending_actions(loop_state_store: LoopStateStore) -> None:
    """打印 `/pending`：列出 `LoopStateStore` 里所有待确认的挂起现场。

    列出的是**落盘快照**（`data/pending_loop.json`），因此进程内暂停、以及上次
    进程遗留未处理的挂起都会出现——这正是重启后仍能 `/confirm` 的依据。
    `tool_call` 对 `continuation` 类挂起为 None（那类挂起不挂具体工具），
    所以取值处都要容错成 `?` / `{}`。
    """
    loop_states = loop_state_store.pending()
    if not loop_states:
        print("暂无等待确认的工具调用。")
        return

    print("等待确认的工具调用：")
    for state in loop_states:
        tool_call = state.tool_call
        name = tool_call.tool_name if tool_call is not None else "?"
        arguments = (
            json.dumps(tool_call.arguments, ensure_ascii=False)
            if tool_call is not None
            else "{}"
        )
        print(f"  {state.id}  {name}")
        print(f"    type: {state.action_type}")
        if state.reason:
            print(f"    reason: {state.reason}")
        print(f"    arguments: {arguments}")


# /task 目标长度上限：防止把大文件整段误贴进目标，超出直接拒绝。
# 定义在 agent/task_service.py（task 工具与 /task 共用同一份校验）；本模块顶部
# 已 import，此处不再重复定义——两处各写一份正是"入口与工具口径漂移"的来源。

# `/task` 的恢复开关：从 `task.state_path` 落盘的安全点续跑（不给目标）。
TASK_RESUME_FLAG = "--resume"


def _print_task_result(result: OrchestrationResult) -> None:
    """把 OrchestrationResult 的三种结局打印成人读中文（warnings 逐条附后）。

    completed 直接用编排器拼好的逐任务摘要（user_message）；rejected 给出拒绝
    原因并提示可走普通模式；failed 优先打 user_message（已内联 errors，见
    orchestrator 的 _build_user_message），为空时兜底逐条打 errors。
    """
    if result.mode == "completed":
        print(result.user_message)
    elif result.mode == "rejected":
        print(f"该目标不适合任务编排（前置确定性不足）：{result.rejection_reason}")
        print("可直接以普通模式输入该目标执行。")
    else:  # failed
        if result.user_message:
            print(result.user_message)
        elif result.errors:
            print("编排失败：")
            for error in result.errors:
                print(f"  - {error}")
    for warning in result.warnings:
        print(f"警告：{warning}")


def _run_task_goal(
    goal: str,
    *,
    llm_client: BaseLLM | None,
    tool_registry: ToolRegistry | None,
    task_config: TaskConfig | None,
    workspace_root: str = ".",
    permission_policy=None,
    python_command: str = "",
    orchestrator_factory=None,
    resume: bool = False,
    progress_sink: ProgressSink | None = None,
) -> None:
    """/task 与 /run-file 共用的编排执行路径：构建编排服务 → 同步 run → 呈现结果。

    `orchestrator_factory` 是测试注入口（无参调用，返回带 run(goal, resume=…) 的
    假编排器）；None 时构造 `TaskOrchestrationService` —— 与 `task` 工具**共用同一个
    装配入口**（此前这里自己拼一份 `TaskOrchestrator`，两处口径会漂移；而且那条路径
    绕过了服务层的"同一时刻只允许一次编排"不变量，后台编排跑着时敲 `/task` 会并发写
    同一个进度索引）。超长目标在这里统一拒绝（/run-file 读入的大文件同样受保护）。

    `permission_policy`（P0）：任务执行 agent 的工具授权策略，由入口从
    `app_config.tool_policy` 构造后注入——不传时任务会话只剩"只读"缺省门禁，
    执行 agent 写不了文件、跑不了命令。真实构造路径下未注入会打印显式警告，
    把"静默残废"变成可见问题。

    `python_command`（P1）：本机解析出的 Python 解释器命令，用于生成规划器的
    环境事实段（验收命令必须按本机实际解释器与测试运行器书写）。

    `resume`（§11 恢复）：True 时从 `task_config.state_path` 索引里取**最近一次可续跑**
    的编排续跑（不重新规划、不重跑已被接受的任务）；此时 `goal` 必须为空串。

    `progress_sink`（进度观测）：CLI / Web 入口已有的进度出口，原样转交给服务层。
    不注入时编排路径不发任何进度（观测缺失是合法状态）。
    """
    if orchestrator_factory is None and (llm_client is None or task_config is None):
        print("任务编排不可用：入口未注入主 LLM 客户端或 task 配置段。")
        return
    if len(goal) > TASK_GOAL_MAX_CHARS:
        print(
            f"目标过长（{len(goal)} 字符 > 上限 {TASK_GOAL_MAX_CHARS}），已拒绝；"
            "请拆小目标后重试。"
        )
        return

    service = None
    if orchestrator_factory is None:
        if permission_policy is None:
            print(
                "警告：任务编排未注入权限策略，执行 agent 将只能读、不能写文件或"
                "运行写类命令（应把 tool_policy 构造的策略传入 /task 路径）。"
            )
        service = TaskOrchestrationService(
            llm=llm_client,
            tool_registry=tool_registry,
            task_config=task_config,
            workspace_root=workspace_root,
            permission_policy=permission_policy,
            python_command=python_command,
            progress_sink=progress_sink,
        )
    if resume:
        print("任务编排恢复（从上次中断的安全点续跑，已完成的任务不重做）……")
    else:
        print("任务编排开始（同步执行，期间请耐心等待）……")
    if service is None:
        # 测试注入口：假编排器原样调用（不经服务层）。
        result = orchestrator_factory().run(goal, resume=resume)
    else:
        if resume:
            target = service.resolve(resumable_only=True)
            if target:
                print(f"续跑编排：{target}")
        try:
            result = service.run(goal, resume=resume)
        except TaskServiceError as error:
            # 服务层可预期失败（已有编排在跑 / 目标非法）：说清原因即可，不是崩溃。
            print(f"任务编排未启动：{error}")
            return
    _print_task_result(result)


def handle_task_command(
    message: str,
    *,
    llm_client: BaseLLM | None = None,
    tool_registry: ToolRegistry | None = None,
    task_config: TaskConfig | None = None,
    workspace_root: str = ".",
    permission_policy=None,
    python_command: str = "",
    orchestrator_factory=None,
    progress_sink: ProgressSink | None = None,
) -> None:
    """`/task <目标>`：把目标交给任务编排器拆解执行（同步，阻塞至跑完）。

    `/task --resume`：不重新规划，从 `task_config.state_path` 落盘的安全点续跑
    （已被把控接受的任务直接复用，只派发未完成的部分；目标取落盘进度里的原文）。

    三种结局的呈现见 `_print_task_result`；裸 `/task` / 空目标只打用法提示。
    `orchestrator_factory` 供测试注入假编排器；`permission_policy` /
    `python_command` / `progress_sink` 的用途见 `_run_task_goal`。
    """
    goal = message[len("/task") :].strip()
    if not goal:
        print("用法：/task <目标> —— 把目标交给任务编排器拆解执行。")
        print(
            f"      /task {TASK_RESUME_FLAG} —— 从上次中断的安全点续跑"
            "（读取 task.state_path 落盘的进度）。"
        )
        return
    parts = goal.split(maxsplit=1)
    resume = parts[0] == TASK_RESUME_FLAG
    if resume:
        if len(parts) > 1:
            print(
                f"用法：/task {TASK_RESUME_FLAG} —— 恢复不接受新目标："
                "续跑的目标就是落盘进度里的目标；要换目标请直接 /task <新目标>。"
            )
            return
        goal = ""
    _run_task_goal(
        goal,
        llm_client=llm_client,
        tool_registry=tool_registry,
        task_config=task_config,
        workspace_root=workspace_root,
        permission_policy=permission_policy,
        python_command=python_command,
        orchestrator_factory=orchestrator_factory,
        resume=resume,
        progress_sink=progress_sink,
    )


def handle_run_file_command(
    message: str,
    *,
    llm_client: BaseLLM | None = None,
    tool_registry: ToolRegistry | None = None,
    task_config: TaskConfig | None = None,
    workspace_root: str = ".",
    permission_policy=None,
    python_command: str = "",
    orchestrator_factory=None,
    progress_sink: ProgressSink | None = None,
) -> None:
    """`/run-file <路径>`：把文件内容作为目标交给任务编排器（同 /task 路径）。

    文件按 utf-8 读取（errors="replace"，坏字节不致命）；不存在 / 不可读给
    友好报错；空文件提示无可提交内容；其余与 /task 完全一致（含 `progress_sink`
    透传：编排进度与主聊天循环走同一个出口）。
    """
    raw_path = message[len("/run-file") :].strip()
    if not raw_path:
        print("用法：/run-file <路径> —— 把文件内容作为目标交给任务编排器。")
        return
    path = Path(raw_path).expanduser()
    try:
        goal = path.read_text(encoding="utf-8", errors="replace").strip()
    except OSError as error:
        print(f"无法读取文件 {raw_path}：{error}")
        return
    if not goal:
        print(f"文件 {raw_path} 为空，没有可作为目标的内容。")
        return
    _run_task_goal(
        goal,
        llm_client=llm_client,
        tool_registry=tool_registry,
        task_config=task_config,
        workspace_root=workspace_root,
        permission_policy=permission_policy,
        python_command=python_command,
        orchestrator_factory=orchestrator_factory,
        progress_sink=progress_sink,
    )


def handle_trace_command(message: str, trace_path) -> None:
    """`/trace` 子命令分发：help / list [limit] / last / show <trace_id>。

    只读 `trace_path` 指向的 JSONL（`AgentTraceStore` 按行懒加载），不会写文件。
    `list` 的 limit 非法时给用法提示而不抛异常；未知子命令同样只提示。
    """
    parts = message.split(maxsplit=2)
    command = parts[1] if len(parts) >= 2 else "help"
    store = AgentTraceStore(trace_path)

    if command in {"help", "-h", "--help"}:
        print("Trace 命令：")
        print("  /trace list [limit]      列出最近 trace")
        print("  /trace last              查看最近一次 Agent trace")
        print("  /trace show <trace_id>   查看指定 Agent trace")
        return

    if command == "list":
        # limit 默认 10；给了第三个 token 才尝试解析，解析失败退回用法提示。
        limit = 10
        if len(parts) == 3:
            try:
                limit = int(parts[2])
            except ValueError:
                print("用法：/trace list [limit]")
                return
        show_trace_list(store, limit=limit)
        return

    if command == "last":
        # `last` 取最后一条 trace，并顺带把它关联的事件（mediator/工具等）一并展示。
        trace = store.last_trace()
        if trace is None:
            print(f"暂无 Agent trace：{store.log_path}")
            return
        show_trace_detail(trace, store.events_for_trace(str(trace["trace_id"])))
        return

    if command == "show":
        # trace_id 必须显式给全（不支持前缀匹配），避免歧义。
        if len(parts) != 3 or not parts[2].strip():
            print("用法：/trace show <trace_id>")
            return
        trace_id = parts[2].strip()
        trace = store.find_trace(trace_id)
        if trace is None:
            print(f"找不到 Agent trace：{trace_id}")
            return
        show_trace_detail(trace, store.events_for_trace(trace_id))
        return

    print("未知 trace 命令。用法：/trace help")


def show_trace_list(store: AgentTraceStore, *, limit: int = 10) -> None:
    """打印最近 N 条 trace 的一行摘要（trace_id / 时间 / stop_reason / 工具数）。"""
    traces = store.list_traces(limit=limit)
    if not traces:
        print(f"暂无 Agent trace：{store.log_path}")
        return

    print(f"最近 {len(traces)} 条 Agent trace：")
    for trace in traces:
        tool_count = len(trace.get("tool_calls") or [])
        print(
            f"  {trace.get('trace_id', 'unknown')}  "
            f"{trace.get('timestamp', '')}  "
            f"stop={trace.get('stop_reason', '')}  tools={tool_count}"
        )
        print(f"    user: {_one_line(trace.get('user_message', ''))}")


def show_trace_detail(
    trace: dict,
    linked_events: list[dict] | None = None,
) -> None:
    """打印单条 trace 的详情，可选附带与之关联的事件流。

    渲染本体在 `agent/trace_format.py`（与 `trace_show` 工具共用一份实现）；
    本处用 `CLI_STYLE`：长文本保留多行、每条调用附 `error`、关联事件逐条列。
    与人看相比模型侧的三处差异见该模块的 docstring。
    """
    print(
        "\n".join(
            trace_detail_lines(trace, linked_events=linked_events, style=CLI_STYLE)
        )
    )


def handle_confirm_command(
    message: str,
    loop_state_store: LoopStateStore,
    session: HarnessSession,
) -> str | None:
    """`/confirm <id>`：进程内优先复用暂停会话，否则从 LoopState 重建。

    返回恢复轮的最终回复文本（语音循环播报用）；未找到待确认操作 / 状态非法
    时返回 None（只打印提示）。

    两条路径都经 HarnessSession，因此恢复轮同样获得
    trace / cost / postprocess / TurnHooks（旧实现只在进程内路径写 trace，
    重启恢复路径完全没有记账）。

    关键点：
    - 恢复**不重问模型**——审批类挂起直接执行被暂停的那个工具请求，continuation
      类挂起只临时抬高步数上限让模型接着决策（见 `harness/loop.py`）；
    - `mark_approved` 在续跑**之前**调用：因此续跑前落盘状态就已推进到 approved
      （续跑期间进程崩掉也不会回到 pending 状态）；
    - `request` 只带上原始用户消息（`user_message` 作 message 与 agent_task）——
      恢复轮不重新装配 prompt，这两项仅用于 trace 与成本标签。
    """
    parts = message.split(maxsplit=1)
    if len(parts) != 2:
        print("用法：/confirm <id>")
        return
    action_id = parts[1].strip()
    # 进程内现场先摘掉：现场已被消费，留着只会让下次 /confirm 拿到过期的 runner
    # （真正需要的恢复信息都在 LoopState 里）。
    paused_session = _PAUSED_SESSIONS.pop(action_id, None)
    try:
        # 四象限（approval/continuation × 进程内/快照重建）的唯一实现在
        # harness/resume.py，与 webapp 的 /confirm 端点共用。
        result = resume_pending(
            loop_state_store,
            action_id,
            paused_session=paused_session,
            fresh_session_factory=lambda: session,
        )
    except KeyError:
        # 不存在或已过期（默认 7 天，见 harness/pending.py DEFAULT_EXPIRE_HOURS）。
        print(f"找不到待确认操作：{action_id}")
        return
    except ValueError as exc:
        # 门面在没有可恢复现场时抛 ValueError；转成提示，不中断 REPL。
        print(str(exc))
        return

    ctx = result.context
    print(ctx.final_response)
    if not complete_pending(loop_state_store, action_id, result):
        # 恢复后又挂起：登记新现场，原动作保持 approved —— "确认一次只放行一个请求"。
        register_paused_session(result.session, ctx)
    return ctx.final_response


def handle_reject_command(
    message: str,
    loop_state_store: LoopStateStore,
) -> None:
    """`/reject <id>`：丢弃挂起现场并落库为 rejected（被拒的请求不会再执行）。

    两条查询路径合起来覆盖两种情况：进程内表里有现场（本次运行挂起的），
    或只有落盘快照（上次运行遗留的）。两种失败（KeyError 找不到 / ValueError
    状态非法）都按"找不到待确认操作"处理即可——拒绝本身是幂等的终态操作。
    """
    parts = message.split(maxsplit=1)
    if len(parts) != 2:
        print("用法：/reject <id>")
        return

    action_id = parts[1].strip()

    # 新语义 agent 路径的进程内暂停：直接丢弃暂停现场并落库为 rejected。
    session = _PAUSED_SESSIONS.pop(action_id, None)
    if session is not None:
        try:
            loop_state_store.reject(action_id)
        except (KeyError, ValueError):
            pass
        # 挂起轮的消息已经上网：拒绝时把流闭合（补进记录 + aborted 轮标记），
        # 否则下一轮的 prompt 里没有"模型当时看到过什么"，记录也不再等于流。
        session.close_abandoned_turn()
        print(f"已拒绝工具调用 {action_id}。")
        return

    # 重启级持久化的暂停现场：落库为 rejected。
    try:
        state = loop_state_store.reject(action_id)
    except (KeyError, ValueError):
        pass
    else:
        name = state.tool_call.tool_name if state.tool_call is not None else ""
        print(f"已拒绝工具调用：{action_id} {name}")
        return

    print(f"找不到待确认操作：{action_id}")


def handle_skills_command(
    message: str,
    provider: SkillProvider,
) -> None:
    """`/skills` 的分发：列出已发现的技能文本。

    【2026-09 下线】原先的 `/skills for <query>` 走 `SkillSelector` 打分检索，
    与运行时技能选择是同一套代码；技能选择整体删除后该分支不再有意义，这里只保留
    "列出"（技能文本仍然留在 `skills/<名称>/SKILL.md`，可由人或 agent 直接读）。
    """
    if message != "/skills":
        # 带参数的写法（含已下线的 `/skills for <query>`）：说清现状而不是静默。
        print(
            "用法：/skills\n"
            "（技能检索已下线：技能不再参与自动选择，只保留文本，见 docs/development-progress.md）"
        )
        return

    show_skills(provider)


def handle_mode_command(message: str, mode_router: ModeRouter | None) -> None:
    """`/mode [名称]`：无参列出全部模式（标记当前），带参切换当前模式。

    切换只改 `ModeRouter` 的当前指针：REPL 每轮从 router 取当前模式现场后传给
    `handle_message`，因此本命令返回后**下一轮对话**即用新模式（前缀快照、边界、
    工具名单、会话线整体切换）。本函数不跑 turn，也不重新装配 prompt。

    `mode_router` 为 None（调用方未接多模式，如旧测试）时给出配置提示。
    """
    if mode_router is None:
        print("多模式未启用：在 config.json 配置 agent_modes 段后可用。")
        return

    parts = message.split(maxsplit=1)
    if len(parts) == 1:
        lines = ["可用模式："]
        for name in mode_router.names():
            runtime = mode_router.runtime(name)
            marker = "*" if name == mode_router.current_name else "-"
            suffix = "（当前）" if name == mode_router.current_name else ""
            lines.append(
                f"  {marker} {name}{suffix}（工具 {runtime.tool_count} 个）"
            )
        lines.append("切换用法：/mode <名称>")
        print("\n".join(lines))
        return

    name = parts[1].strip()
    try:
        runtime = mode_router.switch(name)
    except ValueError as exc:
        print(str(exc))
        return
    print(
        f"已切换到模式：{name}（工具 {runtime.tool_count} 个）。"
        "下一轮对话生效。"
    )


def show_skills(provider: SkillProvider) -> None:
    """列出全部已发现 Skill（名称 + 说明 + 目录）。

    纯展示：不打分、不排序（顺序由 `FileSystemSkillProvider.list_skills` 的
    `sorted()` 固定），也不读取配置——技能已经不进 prompt，没有"禁用/优先级"
    这类运行时语义可展示。
    """
    skills = provider.list_skills()
    if not skills:
        print("暂无已发现 Skills。")
        return

    print("已发现 Skills：")
    for skill in skills:
        print(f"  {skill.name}")
        print(f"    {skill.description}")
        print(f"    正文：{skill.path / 'SKILL.md'}")


def handle_tools_command(message: str, registry: ToolRegistry) -> None:
    """`/tools` 与 `/tools for <query>` 的分发（纯查询，不触发任何 LLM 调用）。"""
    if message.startswith("/tools for "):
        query = message.removeprefix("/tools for ").strip()
        show_tools(registry, query=query)
        return

    if message != "/tools":
        print("用法：/tools 或 /tools for <query>")
        return

    show_tools(registry)


def show_tools(registry: ToolRegistry, *, query: str | None = None) -> None:
    """列出全部已注册工具，或按关键词检索（含分类与权限级别）。

    注意这是**注册表检索**而非"逐轮工具选择"：新语义下每轮都是全量 schema 静态
    进前缀，没有候选子集可切；`select_tools` 只用于命令行查看。
    """
    if query:
        tools = registry.select_tools(query)
        title = f"相关工具：{query}"
    else:
        tools = registry.list()
        title = "已注册工具："

    if not tools:
        print("暂无已注册工具。")
        return

    print(title)
    for tool in tools:
        print(
            f"  {tool.name}  category={tool.category} "
            f"permission={tool.permission.value}"
        )
        print(f"    {tool.description}")


def handle_tool_command(message: str, registry: ToolRegistry) -> None:
    """`/tool <name> <json>`：手工直接调用一个工具（调试用，绕过 agent 与权限门禁）。

    参数必须是一段合法 JSON 且顶层为对象；两者任一不满足都只提示、不抛异常。
    注意这条路径**不经过** LoopEngine 的允许名单/权限/去重门禁，也没有 trace
    记账——它的定位是排查工具本身，而不是模拟 agent 行为；风险操作不要靠它。
    """
    parts = message.split(maxsplit=2)
    if len(parts) < 2:
        print("用法：/tool <name> <json 参数>")
        print('示例：/tool echo {"text": "hello"}')
        return

    tool_name = parts[1]
    # 参数可省略（等价于 `{}`），因此 maxsplit=2 时可能没有 parts[2]。
    raw_arguments = parts[2] if len(parts) == 3 else "{}"
    try:
        arguments = json.loads(raw_arguments)
    except json.JSONDecodeError as exc:
        print(f"工具参数不是合法 JSON：{exc}")
        return

    if not isinstance(arguments, dict):
        print("工具参数 JSON 顶层必须是对象。")
        return

    result = registry.invoke(tool_name, arguments)
    # 工具失败不是异常：registry.invoke 返回失败结果，这里只把 error 文本呈现出来。
    if result.success:
        print(result.content or "工具执行成功。")
    else:
        print(f"工具执行失败：{result.error}")


def main() -> None:
    """CLI 装配与 REPL 主循环：把配置变成一组长期存活的运行时对象。

    装配顺序是有依赖的，改序要连带看这几条：
    1. `load_env()` 必须在 `load_config()` 之前——`config.json` 里的路径支持
       `$VAR`，靠的正是此刻已灌进 `os.environ` 的变量；
    2. 所有 LLM 客户端都被 `CostTrackingLLM` 包一层，共享同一个 `CostTracker` 与
       `ConversationTraceLogger`，`/cost` 与成本 JSONL 才完整；
    3. 每个模式的 `PrefixProfile` 必须在会话开始前、用当时的 system/safety/
       工具 schema 固化一次（`build_mode_runtimes`）；之后注册表或磁盘文件的
       改动不再影响前缀字节（前缀缓存友好）；
    4. `restore_memory_from_log` 要在构造 hooks/session 之前做，让第一轮的
       prompt 就带上一份与记录层同步的摘要与最近消息——**每条模式线各做一次**
       （每模式独立的会话记录与会话记忆，见 `_CliModeContext`）。
    """
    # `.env` 先于配置加载：见 docstring 第 1 点。
    load_env()
    # 配置与凭据的可读失败（而不是让陌生人在第一次真实请求时看到堆栈）：
    # - 配置文件两个都不存在：`load_config` 抛 ConfigFileNotFoundError；
    # - 缺 key：`llm/*.py` 在构造期不报错、请求时才抛，这里提前拦下并给出
    #   "缺哪个环境变量 + 怎么补"的文案。两者都以 SystemExit 收场（退出码 1）。
    try:
        app_config = load_config()
    except ConfigFileNotFoundError as exc:
        print(str(exc), file=sys.stderr)
        raise SystemExit(1) from exc
    missing_keys = missing_credentials(app_config)
    if missing_keys:
        print(credential_hint(app_config, missing_keys), file=sys.stderr)
        raise SystemExit(1)
    # 成本与"完整 LLM 对话"两个日志器在这里先建：下面所有客户端都要挂上它们，
    # 包括 mediator/vision 这类可选客户端（否则这些调用的花费会漏统计）。
    cost_tracker = CostTracker(
        app_config.logging.cost_path,
        enabled=app_config.logging.cost_enabled,
    )
    conversation_logger = ConversationTraceLogger(
        app_config.logging.conversation_path,
        enabled=app_config.logging.conversation_enabled,
    )
    primary_llm_client = CostTrackingLLM(
        create_llm(app_config, role="primary"),
        provider=app_config.llm_provider,
        model=app_config.llm_model,
        tracker=cost_tracker,
        conversation_logger=conversation_logger,
    )
    utility_llm_client = CostTrackingLLM(
        create_llm(app_config, role="utility"),
        provider=app_config.utility_llm_provider,
        model=app_config.utility_llm_model,
        tracker=cost_tracker,
        conversation_logger=conversation_logger,
    )
    vision_llm_client = None
    # 视觉客户端按需创建：未启用时不构造，省掉一个必不会被用到的对象。
    if app_config.vision.enabled:
        vision_llm_client = CostTrackingLLM(
            create_llm(app_config, role="vision"),
            provider=app_config.vision.provider,
            model=app_config.vision.model,
            tracker=cost_tracker,
            conversation_logger=conversation_logger,
        )
    # 存储路径按 test_mode 切隔离库（第二道隔离，第一道在 load_config 的默认值），
    # 见 runtime_assembly.resolve_engine_paths 的说明。
    engine_paths = resolve_engine_paths(app_config)
    important_memory_store = ImportantMemoryStore(engine_paths.important_memory)
    # 注册表 + 备忘 / 记忆工具一次建好（三入口共用同一份装配，见 runtime_assembly）。
    tool_registry = build_registry_from_config(
        app_config,
        important_memory_store=important_memory_store,
        vision_client=vision_llm_client,
    )
    # 权限策略（三态：允许 / 需确认 / 拒绝）在 registry 之外单独持有，
    # 由 HarnessSession 注入 LoopEngine 的权限门禁。
    tool_permission_policy = ToolPermissionPolicy(app_config.tool_policy)
    # 挂起现场落盘存储（默认 data/pending_loop.json）：/pending、/confirm、/reject
    # 与 HarnessSession 共用同一个实例。
    loop_state_store = LoopStateStore()
    skill_provider = MultiRootSkillProvider(app_config.skills.roots)
    # CompositeProgressSink 目前只包一个 sink；保留组合形式是为了后续加 sink
    # （如 GUI/任务进度）时不必改所有调用点。
    progress_sink = CompositeProgressSink(
        [
            CliProgressSink()
            if app_config.logging.progress_enabled
            else NoopProgressSink(),
        ]
    )
    agent_run_config = build_agent_run_config(app_config)
    verification_policy = build_verification_policy(app_config)
    # trace 日志器：下面会同时用于写 AgentTrace 与若干 error/event 事件。
    trace_logger = AgentTraceLogger(
        app_config.logging.trace_path,
        enabled=app_config.logging.trace_enabled,
    )
    memory_consolidation_prompt = load_memory_consolidation_prompt()
    persona_update_prompt = load_persona_update_prompt()
    # 解释器解析结果同时进 prompt（声明式适配）与 python_run 的命令归一化。
    python_command = resolve_python_command(app_config.runtime)
    # 任务编排服务层（task 工具的依赖注入点）：与 /task 入口共用同一份装配
    # （llm / 注册表 / 工作区 / 权限策略 / 环境事实 / 进度落盘与出口）。
    # 必须在 build_mode_runtimes 之前注册工具：模式前缀快照要固化工具 schema。
    task_service = TaskOrchestrationService(
        llm=primary_llm_client,
        tool_registry=tool_registry,
        task_config=app_config.task,
        workspace_root=app_config.workspace.root,
        permission_policy=tool_permission_policy,
        python_command=python_command,
        progress_sink=progress_sink,
    )
    register_task_tools(tool_registry, task_service)
    persona_profile = build_persona_profile(app_config)
    # 多模式（M2）：定义 → 运行时 → 每模式一套会话现场。
    # - 每个模式的 PrefixProfile 在此固化（system/safety/工具子集 schema），
    #   会话中不受注册表/磁盘文件更新影响（前缀缓存友好）；
    # - 每模式独立的 ConversationLog（session_id 带 `#<模式名>`，文件名经
    #   safe_session_id 净化）与 ConversationMemory（压缩前沿不变量要求
    #   memory 与 log 一一对应）；长期重要记忆与人格全局共享；
    # - HarnessSession 按模式构造：绑定该模式的 prompt_mode / mode_name /
    #   权限覆盖 / 循环覆盖；LLM 客户端、注册表、挂起存储、trace/cost 全共享。
    mode_runtimes = build_mode_runtimes_for(
        app_config,
        registry=tool_registry,
        persona_profile=persona_profile,
        python_command=python_command,
        base_agent_run_config=agent_run_config,
        base_permission_policy=tool_permission_policy,
    )
    # 测试模式用独立的会话 id 前缀，避免回归流程污染日常对话记录。
    cli_session_id = CLI_SESSION_ID + ("-test" if app_config.runtime.test_mode else "")
    mode_router = ModeRouter(mode_runtimes, app_config.agent_modes.default_mode)

    mode_contexts: dict[str, _CliModeContext] = {}
    for mode_name, runtime in mode_runtimes.items():
        # 每条模式线：独立会话记录 + 对应产品记忆（重启后按线回灌）。
        conversation_log, mode_memory = new_mode_line(
            app_config,
            session_id_prefix=cli_session_id,
            mode_name=mode_name,
        )
        mode_contexts[mode_name] = _CliModeContext(
            runtime=runtime,
            memory=mode_memory,
            conversation_log=conversation_log,
            session=HarnessSession(
                llm_client=primary_llm_client,
                tool_registry=tool_registry,
                prompt_assembler=TemplatePromptAssembler(),
                permission_policy=runtime.permission_policy or tool_permission_policy,
                agent_run_config=runtime.agent_run_config,
                trace_logger=trace_logger,
                cost_tracker=cost_tracker,
                progress_sink=progress_sink,
                loop_state_store=loop_state_store,
                # 收尾钩子：记忆保存/压缩、重要记忆候选都在这里（见 post_turn.py）；
                # 人格更新已移至会话结束（main 退出路径）。绑定该模式的记忆与记录线。
                # `on_pending_notice` 只有 CLI 传（就地打印"等待确认"提示）。
                hooks=build_turn_hooks_for(
                    app_config,
                    memory=mode_memory,
                    important_memory_store=important_memory_store,
                    utility_llm_client=utility_llm_client,
                    memory_consolidation_prompt=memory_consolidation_prompt,
                    trace_logger=trace_logger,
                    progress_sink=progress_sink,
                    conversation_log=conversation_log,
                    on_pending_notice=print_pending_notice,
                ),
                verification_policy=verification_policy,
                # 会话记录：既是历史来源，也是落盘对话日志（harness/conversation.py）。
                conversation_log=conversation_log,
                prompt_mode=runtime.definition.builder_mode,
                mode_name=mode_name,
                # 流式增量开关（P1）：与 GUI 侧注入的是同一个配置项
                # （webapp/backend/app/service.py 同款）。CLI **只接开关、不消费
                # 增量**——打字机按设计不做（逐 token 的增量是数据不是进度行，
                # 见 harness/events.py 的 ProgressBackfill），增量在 CliProgressSink
                # 被显式跳过。因此开启后 CLI 的可见
                # 输出与从前一致，只是底层改走 respond_streaming 请求路径。
                streaming_enabled=app_config.agent.streaming_enabled,
            ),
        )
    # `handle_message` 的入口级依赖（与模式无关、整场会话共享的那些）：建一次，
    # 两个调用点共用同一个对象（转成更少的参数 —— 见 CliRuntime 的 docstring）。
    cli_runtime = CliRuntime(
        cost_tracker=cost_tracker,
        trace_logger=trace_logger,
        important_memory_store=important_memory_store,
        loop_state_store=loop_state_store,
        tool_registry=tool_registry,
        progress_sink=progress_sink,
        skill_provider=skill_provider,
        retry_config=app_config.retry,
        workspace_root=app_config.workspace.root,
        test_mode=app_config.runtime.test_mode,
        mode_router=mode_router,
        # 任务编排（M3）：/task、/run-file 的运行依赖。
        llm_client=primary_llm_client,
        task_config=app_config.task,
        # 权限策略用全局 tool_policy（P0）：/task 路径走全量注册表、与模式工具子集
        # 无关，因此也不套模式级权限覆盖；解释器命令（P1）供规划器声明本机环境。
        tool_permission_policy=tool_permission_policy,
        python_command=python_command,
    )

    # 语音会话（v1）：/voice 的宿主。turn 回调与 REPL 主循环走同一条
    # handle_message 流水线（每轮取当前模式现场），因此语音说的每句话与打字
    # 等价：同样的前缀快照、会话记录线、会话记忆与权限策略。嵌套调用（语音循环
    # 里识别出 /voice）不传 voice_controller，避免递归进入语音会话。
    def voice_turn(text: str) -> VoiceTurnOutcome | None:
        current = mode_contexts[mode_router.current_name]
        return handle_message(text, current, cli_runtime)

    voice_controller = VoiceHost(
        config=app_config.voice,
        turn_handler=voice_turn,
        # stderr 观测日志与 trace 同目录（logs/），便于一起排查。
        log_dir=os.path.dirname(app_config.logging.trace_path) or "logs",
        # 语音会话自动切到 voice 模式、退出时恢复（只改内存指针）。
        mode_router=mode_router,
    )

    print("AI Agent Chat")
    print("输入 / 查看功能，输入 /quit 退出。")
    for mode_name in mode_router.names():
        context = mode_contexts[mode_name]
        turns = context.conversation_log.turn_count()
        marker = "（当前）" if mode_name == mode_router.current_name else ""
        restored = f"，已载入 {turns} 轮对话" if turns else ""
        print(
            f"模式 {mode_name}{marker}：会话记录 {context.conversation_log.path}"
            f"{restored}。"
        )

    # REPL：单轮异常不应结束会话，因此只捕获退出信号（EOF / Ctrl-C）。
    # LLM 级错误已在 handle_message 内部降级成用户可读提示。
    while True:
        try:
            message = input("> ").strip()
            # 空行直接重来，不进入任何分发（避免把空串当用户消息送进 agent）。
            if not message:
                continue
            # 每轮从 router 取当前模式现场：/mode 切换只改指针，下一轮自然生效。
            current = mode_contexts[mode_router.current_name]
            # 与 voice_turn 唯一的差别就是要注入 voice_controller（语音回调不传，
            # 否则语音循环里识别出 /voice 会递归进会话）。
            handle_message(message, current, cli_runtime, voice_controller=voice_controller)
        except (EOFError, KeyboardInterrupt):
            # Ctrl-C 与 Ctrl-D（或 `/quit` 抛出的 EOFError）走同一条退出路径：
            # 打印提示后跳出循环，正常返回（退出码 0）。
            print("\n已退出。")
            break

    # 语音会话的常驻 TTS 进程随 app 退出回收（重启后首次 /voice 重新加载；
    # ASR 进程在每次语音会话结束时已回收）。
    voice_controller.shutdown()

    # 会话结束（2026-09）：人格更新从"每轮收尾"移到这里——人格段已进装配静态头
    # （工具 schema 之前），会话内严格稳定才不破坏前缀缓存。人格全局共享而交流
    # 记忆按线隔离，因此每个有交流记录的模式线各更新一次（多次调用按序复合）；
    # 由 memory.persona_update_enabled 门控（测试模式默认关闭）。
    if app_config.memory.persona_update_enabled:
        for mode_name in mode_router.names():
            mode_context = mode_contexts[mode_name]
            if not mode_context.memory.recent_messages:
                continue
            update_persona_at_session_end(
                memory=mode_context.memory,
                persona_profile=persona_profile,
                utility_llm_client=utility_llm_client,
                persona_update_prompt=persona_update_prompt,
                trace_logger=trace_logger,
                progress_sink=progress_sink,
            )


if __name__ == "__main__":
    main()
