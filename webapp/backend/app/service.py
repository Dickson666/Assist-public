"""GUI 后端的服务层：`AgentService` —— 进程内唯一的 Agent 装配与调度中心。

它做的事可以概括成四件，理解这四条就理解了本文件：

1. **装配一次、复用到死**：构造时建 LLM（primary / utility / 可选 vision）、
   `ToolRegistry`、`ToolPermissionPolicy`、`CostTracker` +
   `ConversationTraceLogger`、`AgentTraceLogger`，以及每个 agent 模式的前缀快照
   （`build_mode_runtimes`，M3 多模式）和管理后台的 `AdminStore`。之后每个 turn
   只是重新拼一个 `HarnessSession`（见 `_build_session`）。
2. **把 turn 交给 harness 门面**：循环语义（decision → 门禁 → 执行 → 观测）
   全在 `harness/loop.py`，本层不判断工具该不该跑、不解析模型输出。所以
   `service.py` 里看不到 AgentRunner / ToolPlanner / TaskPlanner 这类旧类型
   —— 它们已随重构下线，任务编排待重写（见 AGENTS.md 第二节）。
3. **按会话隔离运行现场**：`_memories`（每个 conversation_id 一份
   `ConversationMemory`）、每个会话一份 `ConversationLog`（jsonl 落盘）、
   以及 `_cancel_events`（停止生成用）。
4. **挂起与恢复**：工具需要用户确认、或步数上限触发 continuation 时，
   门面会把现场落成 `LoopState`（`data/pending_loop.json`）。进程内用
   `_paused_runs` 记住「哪个 action_id 对应哪个 HarnessSession」以便沿用同一
   runner 续跑；重启后 `_paused_runs` 为空，改由快照重建 runner。

与 `web/server.py` 的关系：那条入口用同一套门面装配，但没有成本记账、没有
按会话隔离（固定单会话）、没有 pending 确认接口；本文件是功能完整的那个。

依赖边界：本文件归 `webapp/` 子系统，因此**允许**依赖该子系统的第三方依赖
（FastAPI / pydantic，见 `requirements.txt`）。不过它当前实际一个都没用——
连余额查询也是用标准库 `urllib` 发的。真正受"只用标准库"约束的是
`agent / harness / config / chat / web/server.py` 这条主路径，它们不得
反向 import 本文件。
"""

from __future__ import annotations

import json
import os
import base64
import binascii
import uuid
from decimal import Decimal
from pathlib import Path
import threading
import urllib.error
import urllib.request
from typing import Any

from agent import AgentTraceLogger, ToolPermissionPolicy
from agent.progress import ProgressEvent, ProgressSink
from agent_modes import ModeRuntime
from agent_tools import ToolRegistry
from config import create_llm, load_config, load_env, resolve_python_command
from cost import ConversationTraceLogger, CostTracker, CostTrackingLLM
from cost.aggregate import accumulate_usage_event, empty_usage_bucket, usage_public_dict
from harness.pending import LoopStateStore
from harness.resume import complete_pending, resume_pending
from harness.conversation import ConversationLog
from harness.protocol import STOP_CANCELLED
from harness.session import HarnessSession, TurnRequest
from memory import ConversationMemory, ImportantMemoryStore
from model_switch import ModelSwitch
from llm.catalog import query_provider_models
from post_turn import restore_memory_from_log
from prompt import load_memory_consolidation_prompt
# 三入口共用的装配构造器（与 chat.py / web/server.py 走同一份实现，
# 见该模块 docstring）。
from runtime_assembly import (
    build_agent_run_config,
    build_mode_runtimes_for,
    build_persona_profile,
    build_registry_from_config,
    build_turn_hooks_for,
    build_verification_policy,
    resolve_engine_paths,
)
from prompt.assembler import TemplatePromptAssembler
from skills.filesystem import MultiRootSkillProvider
from time_context import attach_time_stamp

from .admin_state import AdminStore
from .sessions import ConversationStore


# 「参数刻意没传」的哨兵值。用于 admin_upsert_user 的 token_quota：该字段的
# None 是**合法值**（不限额），所以不能用 None 表示「不修改」。
_UNSET = object()


class RoutingProgressSink(ProgressSink):
    """可换目标的进度汇：把事件转发给「当前那一轮的 sink」。

    为什么需要它：`HarnessSession` 的 progress_sink 在构造时就固定了，而
    `confirm_pending` 里的恢复轮**没有**注入当轮 sink（它由 HTTP 触发，
    不经过 WebSocket 的队列）。这个类让门面始终持有同一个对象，实际目标由
    `current_sink` 在 `chat()` 运行期间临时指向当轮 sink；恢复轮则退化成
    指向 router 本身（见 confirm_pending），事件被静默丢弃而不是发错会话。
    """

    def __init__(self) -> None:
        self.current_sink: ProgressSink | None = None

    def emit(self, event: ProgressEvent) -> None:
        """转发；没有当前目标时整体丢弃（不是报错——无人监听是合法状态）。"""
        if self.current_sink is not None:
            self.current_sink.emit(event)


class AgentService:
    """FastAPI-friendly wrapper around the HarnessRunner (新语义 tool-call loop).

    生命周期：由 `main.lifespan` 构造一次，挂在 `app.state.agent_service`。
    所有公开方法都假定单进程内调用；带锁的只有 `_cancel_lock`（因为它要被
    WebSocket 事件循环与工作线程同时访问），其余字典的读写都发生在工作线程里。
    """

    def __init__(self) -> None:
        """装配全部进程级资源；顺序有耦合，见各段注释。

        一次构造里把所有东西建齐（而不是惰性建），是刻意的：本地 GUI 单进程、
        启动即用，把配置错误暴露在 lifespan 阶段比拖到第一次请求容易定位得多。
        """
        load_env()
        self.app_config = load_config()
        # cost 记账：CostTracker 收内存统计，ConversationTraceLogger 落盘逐次调用。
        # CostTrackingLLM 是装饰器，套在真实 LLM 客户端外面做记账——因此下面
        # create_llm 的返回值必须**先包一层再用**，漏包的那个模型就不计费。
        self.cost_tracker = CostTracker(
            self.app_config.logging.cost_path,
            enabled=self.app_config.logging.cost_enabled,
        )
        self.conversation_logger = ConversationTraceLogger(
            self.app_config.logging.conversation_path,
            enabled=self.app_config.logging.conversation_enabled,
        )
        # 模型切换（GUI 顶栏选择器）：目录来自 config 的 `models` 段，当前选择
        # 落 data/model_switch.json（测试模式隔离）。client_factory 与 utility 的
        # 包装方式同构（create_llm(primary) + CostTrackingLLM），启动时按**当前
        # 选择**（不是 config 默认）建 primary_llm——重启后记住上次切到哪个模型。
        # utility / vision 不在此列：后台模型刻意不随前台切换（见 models.py 段注释）。
        self.model_switch = ModelSwitch(
            self.app_config,
            client_factory=self._build_primary_client,
            # 查询入口（llm/catalog.py：OpenAI 兼容 /models，只用标准库）；
            # 供应商的模型集会变，写死的目录会过期，GUI 的「刷新模型列表」走这条。
            query_factory=query_provider_models,
        )
        self.primary_llm = self.model_switch.build_client()
        # 热替换 primary_llm 的锁：HTTP 线程之间互斥；turn 进行中的轮次不受影响
        # （_build_session 每轮才读该属性，已建好的 runner 持有自己的 backend）。
        self._model_lock = threading.Lock()
        self.utility_llm = CostTrackingLLM(
            create_llm(self.app_config, role="utility"),
            provider=self.app_config.utility_llm_provider,
            model=self.app_config.utility_llm_model,
            tracker=self.cost_tracker,
            conversation_logger=self.conversation_logger,
        )
        # vision 是按需的：未启用时保持 None，注册表也就不会挂 image_view。
        self.vision_llm: CostTrackingLLM | None = None
        if self.app_config.vision.enabled:
            self.vision_llm = CostTrackingLLM(
                create_llm(self.app_config, role="vision"),
                provider=self.app_config.vision.provider,
                model=self.app_config.vision.model,
                tracker=self.cost_tracker,
                conversation_logger=self.conversation_logger,
            )
        # 会话清单落 data/ 下；测试模式切独立文件，与本构造函数下方
        # ImportantMemoryStore 的做法一致 —— 避免自动化流程污染真实 GUI 会话列表。
        # （2026-09 修复：此前两个分支指向同一路径，测试模式分支形同虚设。）
        self.conversations = ConversationStore(
            "data/test_gui_conversations.json"
            if self.app_config.runtime.test_mode
            else "data/gui_conversations.json"
        )
        # 管理后台状态同样按测试模式隔离：它记录工具/技能开关与配额，测试期间的
        # 改动不应落到真实设置上。（2026-09 修复：此前完全不受测试模式影响。）
        self.admin_store = AdminStore(
            "data/test_admin_state.json"
            if self.app_config.runtime.test_mode
            else "data/admin_state.json"
        )
        self.skill_provider = MultiRootSkillProvider(self.app_config.skills.roots)
        # 每个会话一份产品记忆（摘要 / 约束 / 最近消息），惰性创建，见 _get_memory。
        self._memories: dict[str, ConversationMemory] = {}
        # 停止生成：conversation_id -> Event。begin_run / end_run 成对维护，
        # 由 _cancel_lock 保护（WebSocket 事件循环与工作线程都会碰它）。
        self._cancel_events: dict[str, threading.Event] = {}
        self._cancel_lock = threading.Lock()
        # 挂起现场的落盘存储：默认路径即 data/pending_loop.json（无独立配置段，
        # 见 docs/config-reference.md 的 pending 一节）。
        self.loop_state_store = LoopStateStore()
        # 进程内暂停注册表：action_id -> HarnessSession（同 runner 才能续跑）。
        self._paused_runs: dict[str, HarnessSession] = {}
        # 测试模式切独立重要记忆库与备忘库，避免自动化流程污染真实长期记忆。
        # （`load_config` 的默认值是第一道隔离，这里是第二道。）
        engine_paths = resolve_engine_paths(self.app_config)
        self.important_memory_store = ImportantMemoryStore(
            engine_paths.important_memory
        )

        self.persona_profile = build_persona_profile(self.app_config)

        # 工具使用 prompt 里要写本机真实可用的 python 命令（跨平台声明式适配）；
        # 该适配经 tool_use_prompt_adapter 在下面 build_mode_runtimes 里对所有
        # 模式统一生效（机器事实与模式无关）。
        python_command = resolve_python_command(self.app_config.runtime)

        # 视觉工具在注册表构造期一并装上：vision_client 为 None 时注册表不会
        # 暴露 image_view，模型也就看不到这个工具（比"看到但调用必失败"更好）。
        self.registry: ToolRegistry = build_registry_from_config(
            self.app_config,
            important_memory_store=self.important_memory_store,
            vision_client=self.vision_llm,
        )
        # 服务级进度路由：作为门面固定的 progress_sink，见 RoutingProgressSink。
        self.progress_router = RoutingProgressSink()
        self.permission_policy = ToolPermissionPolicy(self.app_config.tool_policy)
        # AgentRunConfig 是「被消费的运行配置集合」，会被 asdict 进 trace。
        self.agent_run_config = build_agent_run_config(self.app_config)
        # 验证回路：配置关闭时注入 None，让 LoopEngine 退回 Noop（行为不变）。
        self.verification_policy = build_verification_policy(self.app_config)
        self.trace_logger = AgentTraceLogger(
            self.app_config.logging.trace_path,
            enabled=self.app_config.logging.trace_enabled,
        )
        # 多模式（M3）：每模式一套入口无关产物，启动期一次建齐；管理后台的
        # 覆盖项在它之后应用（见 _apply_admin_overrides），语义与从前一致——
        # 后台禁用某工具只影响执行门禁，不改已固化的前缀 schema。
        # 会话记忆与记录线仍按 conversation_id 一比一（模式是会话的一个设置项，
        # 切换模式换前缀/工具/边界，不清历史）；默认模式的前缀快照保留为
        # self.prefix_profile，供与模式无关的展示路径复用（confirm_pending）。
        self.mode_runtimes = build_mode_runtimes_for(
            self.app_config,
            registry=self.registry,
            persona_profile=self.persona_profile,
            python_command=python_command,
            base_agent_run_config=self.agent_run_config,
            base_permission_policy=self.permission_policy,
        )
        self.prefix_profile = self.mode_runtimes[
            self.app_config.agent_modes.default_mode
        ].prefix_profile
        # 每个会话的模式设置：conversation_id -> 模式名（chat(mode=...) 传参时更新）。
        self._conversation_modes: dict[str, str] = {}
        # 管理后台的覆盖项最后应用：它要改的正是上面刚建好的注册表与权限策略，
        # 早于它们构造就无处可改。注意前缀快照在它之前拍下，因此**后台禁用某工具
        # 不会改变已固化的前缀 schema**（模型仍能看到它），只影响执行门禁。
        self._apply_admin_overrides()

    def _build_session(
        self,
        *,
        memory: ConversationMemory,
        progress_sink: ProgressSink,
        conversation_log: ConversationLog | None = None,
        runtime: ModeRuntime | None = None,
        mode_name: str = "",
    ) -> HarnessSession:
        """为一次 turn 组装门面：hooks 绑定该会话的 memory，端口绑定服务级资源。

        `runtime` 缺省用默认模式（恢复轮等与模式无关的路径）；显式传入时，
        门面的权限策略 / 循环配置 / 装配模式 / trace 模式标记都取自该模式。

        每个 turn 都新建一个 `HarnessSession`（而不是复用）：门面持有「最近一次
        turn 的现场」（runner / 允许名单 / LoopState），跨轮复用会把上一个会话的
        现场带到下一个会话；而 LLM 客户端、注册表、权限策略这些**无会话状态**的
        资源才由本服务持有并被共享。

        `conversation_log` 为 None 时门面不做会话记录，也不注入历史——恢复轮
        （`confirm_pending`）就是这样：那一轮没有新的用户输入，历史在挂起前
        早已装配进 LoopState 快照里。
        """
        runtime = runtime or self.mode_runtimes[self.app_config.agent_modes.default_mode]
        return HarnessSession(
            llm_client=self.primary_llm,
            tool_registry=self.registry,
            prompt_assembler=TemplatePromptAssembler(),
            permission_policy=runtime.permission_policy or self.permission_policy,
            agent_run_config=runtime.agent_run_config,
            trace_logger=self.trace_logger,
            # cost_tracker 与 loop_state_store 都挂在门面上：一次 run 的记账与
            # 挂起现场由它统一处理，本层不再自己写。
            cost_tracker=self.cost_tracker,
            progress_sink=progress_sink,
            loop_state_store=self.loop_state_store,
            # 该入口没有 mediator client：不做输出端后置处理。
            response_postprocessor=None,
            hooks=build_turn_hooks_for(
                self.app_config,
                memory=memory,
                important_memory_store=self.important_memory_store,
                utility_llm_client=self.utility_llm,
                memory_consolidation_prompt=load_memory_consolidation_prompt(),
                trace_logger=self.trace_logger,
                progress_sink=progress_sink,
                conversation_log=conversation_log,
            ),
            verification_policy=self.verification_policy,
            conversation_log=conversation_log,
            prompt_mode=runtime.definition.builder_mode,
            mode_name=mode_name,
            # 流式增量开关（P1）：经 session → runner → 引擎注入；默认关闭时
            # GUI 行为与从前一致（P2 才给 ws / 前端接 assistant_delta 消费）。
            streaming_enabled=self.app_config.agent.streaming_enabled,
        )

    def list_modes(self) -> dict[str, Any]:
        """模式清单（GET /api/modes）：名称 + 工具数 + 默认模式。"""
        return {
            "default": self.app_config.agent_modes.default_mode,
            "modes": [
                {"name": name, "tool_count": runtime.tool_count}
                for name, runtime in self.mode_runtimes.items()
            ],
        }

    def _resolve_conversation_mode(
        self,
        conversation_id: str,
        mode: str | None,
    ) -> str:
        """解析该会话本次要用的模式名：显式传参优先并持久化到会话。

        未知模式名抛 ValueError（调用方翻成 400/错误事件）；`mode=None` 时用
        该会话上次选定的模式，没有则用配置的默认模式。
        """
        if mode is not None:
            name = str(mode).strip()
            if name not in self.mode_runtimes:
                raise ValueError(
                    f"未知模式：{name}。可用：{', '.join(self.mode_runtimes)}"
                )
            self._conversation_modes[conversation_id] = name
            return name
        return self._conversation_modes.get(
            conversation_id, self.app_config.agent_modes.default_mode
        )

    def chat(
        self,
        conversation_id: str,
        user_message: str,
        *,
        progress_sink: ProgressSink,
        cancel_event: threading.Event | None = None,
        regenerate: bool = False,
        mode: str | None = None,
    ) -> dict[str, Any]:
        """跑一个 turn 并回前端要的扁平结果；在工作线程里被调用（同步阻塞）。

        返回值与 WebSocket 的 `done` 事件 payload 同构（见 `ws.py`）；出错时
        返回 `{"ok": False, "error": ...}` 而不是抛异常——调用方是线程，抛出去
        只会丢掉。

        挂起语义：若本轮因权限确认或步数上限挂起，则**只返回响应、不写 GUI
        会话消息**——过程提示（"需要确认"）不算对话内容，等确认续跑产出真实
        回复时再由恢复轮记录（门面里的会话记录也是同一套规则）。
        """
        message = user_message.strip()
        if not message:
            return {"ok": False, "error": "消息不能为空。"}

        # 模式（M3）：显式传入则切到该模式并记住（按会话），否则沿用上次选择。
        # 未知模式名是客户端错误，直接回 ok=False，不跑 turn。
        try:
            mode_name = self._resolve_conversation_mode(conversation_id, mode)
        except ValueError as exc:
            return {"ok": False, "error": str(exc)}
        runtime = self.mode_runtimes[mode_name]

        # 会话记录：按 conversation_id 隔离（一个会话一份落盘记录，可跨重启复用）。
        conversation_log = ConversationLog(
            directory=self.app_config.logging.session_log_dir,
            session_id=conversation_id,
        )
        memory = self._get_memory(conversation_id)
        if regenerate:
            # 重新生成的是同一轮：先撤掉落盘的上一轮，避免历史里出现重复问答。
            # 三处都要撤，因为它们各存一份：会话记录（jsonl，进 prompt）、
            # 产品记忆（memory，进摘要/最近消息）、GUI 展示消息（前端看到的）。
            # 撤不掉时（内容对不上）各处都会静默不动，见各自实现。
            conversation_log.retract_last_turn()
            memory.forget_last_exchange()
            self.conversations.remove_last_exchange(conversation_id, message)

        # 重要记忆不进测试模式 prompt（避免测试内容与真实长期记忆互相污染）。
        important_memory_context = (
            ""
            if self.app_config.runtime.test_mode
            else self.important_memory_store.build_prompt_context()
        )
        session = self._build_session(
            memory=memory,
            progress_sink=progress_sink,
            conversation_log=conversation_log,
            runtime=runtime,
            mode_name=mode_name,
        )
        # 把服务级 router 指向当轮 sink；必须在 run_turn 之前设、在 finally 里清，
        # 否则上一轮的 sink 会被后续恢复轮继续引用（事件发给已关闭的连接）。
        self.progress_router.current_sink = progress_sink
        try:
            ctx = session.run_turn(
                TurnRequest(
                    message=message,
                    # 模型可见的那份带当前时间戳（见 time_context.py）；message 保持原话。
                    agent_task=attach_time_stamp(message),
                    persona=runtime.persona,
                    prefix=runtime.prefix_profile,
                    system_prompt=runtime.definition.system_prompt,
                    tool_use_prompt=runtime.definition.tool_use_prompt,
                    important_memory_context=important_memory_context,
                    conversation_summary=memory.conversation_summary,
                    active_constraints=memory.active_constraints,
                    recent_messages=memory.recent_messages,
                    max_prompt_characters=runtime.max_prompt_characters,
                ),
                # 取消检查以回调形式进循环：命中后循环在**步与步之间**停下，不再
                # 发起新的 LLM / 工具调用（已发出的那一次会跑完，无法中途打断）。
                cancel_check=cancel_event.is_set if cancel_event is not None else None,
            )
        finally:
            self.progress_router.current_sink = None

        # 被取消的轮次：门面已按"未完成"处理（不写 ConversationLog、不跑收尾钩子、
        # 不做输出后置），这里同样不写 GUI 会话消息 —— 两侧口径一致。
        # （2026-09 修复前只有这一侧丢弃返回值，而门面已经把该轮写进了会话记录。）
        if ctx.stop_reason == STOP_CANCELLED:
            return {"ok": False, "cancelled": True}

        response: dict[str, Any] = {
            "ok": True,
            "mode": mode_name,
            "final_response": ctx.final_response,
            # selected_tools 来自当前模式的前缀快照（静态 schema，不做逐轮选择），
            # 因此它表示「该模式模型可见的工具集合」，不是本轮实际调用（那看 tool_calls）。
            "selected_tools": sorted(
                str(spec["name"]) for spec in runtime.prefix_profile.tool_specs
            ),
            "tool_calls": list(ctx.tool_calls),
            "stop_reason": ctx.stop_reason,
            "trace_id": ctx.trace_id,
            "pending_action_id": ctx.pending_action_id,
        }
        if ctx.pending_action_id:
            # 挂起：登记会话（同 runner 续跑），LoopState 已由门面落盘。
            # 这里的 session 带着「刚跑过这一轮」的现场，所以 /confirm 走
            # resume_after_approval 就能不重问模型直接续跑；进程重启后这个
            # 映射丢失，才退化成从 LoopState 重建（见 confirm_pending）。
            self._paused_runs[ctx.pending_action_id] = session
            return response

        # 只有产出真实回复的轮次才进 GUI 历史（与挂起分支对称）。
        self.conversations.add_message(conversation_id, "user", message)
        self.conversations.add_message(
            conversation_id,
            "assistant",
            ctx.final_response,
        )
        return response

    def begin_run(self, conversation_id: str) -> threading.Event:
        """登记一轮运行并返回它的 cancel_event（覆盖同会话的上一个）。

        同会话串行执行：一个会话同时只允许一个 cancel_event 存在，新的运行会
        顶掉旧的——前端不会并发发两条消息，因此这等价于「按会话限流」。
        """
        event = threading.Event()
        with self._cancel_lock:
            self._cancel_events[conversation_id] = event
        return event

    def end_run(self, conversation_id: str) -> None:
        """注销一轮运行；必须与 `begin_run` 成对，否则字典随会话数无限增长。"""
        with self._cancel_lock:
            self._cancel_events.pop(conversation_id, None)

    def request_stop(self, conversation_id: str) -> bool:
        """置位某会话的停止标志；返回是否命中（没在跑就返回 False）。

        取 event 与 set 分两步并在锁内只做取值，是为了不把 `set()` 也裹进临界区
        ——它本身是线程安全的，而锁只用于保护字典结构。
        """
        with self._cancel_lock:
            event = self._cancel_events.get(conversation_id)
        if event is None:
            return False
        event.set()
        return True

    def _build_primary_client(self, option) -> Any:
        """按模型条目造主客户端（切换器与启动装配共用的唯一入口）。

        与构造期 utility 的包装逐字节同构；provider / model 取自目录条目而不是
        config 顶层——这正是"切换"与"装配置"的唯一差别。
        """
        return CostTrackingLLM(
            create_llm(
                self.app_config,
                role="primary",
                provider=option.provider,
                model=option.model,
            ),
            provider=option.provider,
            model=option.model,
            tracker=self.cost_tracker,
            conversation_logger=self.conversation_logger,
        )

    def models_snapshot(self) -> dict[str, Any]:
        """模型目录 + 当前选择（GET /api/models）。"""
        return self.model_switch.snapshot()

    def select_model(self, model_id: str) -> dict[str, Any]:
        """切换主模型：校验 + 持久化 + 热替换 primary_llm。

        替换只影响**后续** turn：`_build_session` 每轮读 `self.primary_llm`，
        进行中的轮次已持有自己的 HarnessSession（runner 已建好 LLMChatBackend）。
        未知 id 由切换器抛 KeyError（路由层翻成 400）。
        """
        with self._model_lock:
            option = self.model_switch.select(model_id)
            self.primary_llm = self.model_switch.build_client(option)
            return self.model_switch.snapshot()

    def refresh_models(self, providers: list[str] | None = None) -> dict[str, Any]:
        """刷新模型目录：按供应商查询可用模型，合并进 GUI 的下拉列表。

        `providers` 为空时用目录里出现过的供应商。返回
        `{"snapshot": 新快照, "refresh": 逐供应商报告}`——某个供应商失败
        （缺 Key / 网络 / 结构异常）只让那一路 ok=False 并带上原因，不影响其他
        供应商，也不会擦掉上次查到的列表（见 ModelSwitch.refresh 的语义）。
        """
        with self._model_lock:
            report = self.model_switch.refresh(providers)
            return {
                "snapshot": self.model_switch.snapshot(),
                "refresh": report,
            }

    def admin_tools(self) -> list[dict[str, Any]]:
        """管理后台的工具清单：注册表事实 + 后台覆盖项。

        `enabled` 取的是注册表当前状态（后台点过 disable 后为 False），而
        `auto_allow` / `timeout` / `output_truncation` 直接回显 AdminStore 里的
        原始覆盖值（没有就回 False / None）。注意 `timeout` 与
        `output_truncation` **当前没有任何运行时消费者**：它们被存下、被回显，
        但不影响工具执行——读这三个字段时不要以为它们已生效。
        """
        tools: list[dict[str, Any]] = []
        for tool in self.registry.list_all():
            overrides = self.admin_store.tool_overrides(tool.name)
            tools.append(
                {
                    "name": tool.name,
                    "description": tool.description,
                    "category": tool.category,
                    "keywords": list(tool.keywords),
                    "permission": tool.permission.value,
                    # 参数 schema 原样流出：后台只做展示，不修改（工具 schema 是
                    # 类级常量，改它会击穿前缀缓存）。
                    "parameters": tool.parameters_schema,
                    "enabled": not self.registry.is_disabled(tool.name),
                    "auto_allow": bool(overrides.get("auto_allow", False)),
                    "timeout": overrides.get("timeout"),
                    "output_truncation": overrides.get("output_truncation"),
                }
            )
        return tools

    def _apply_admin_overrides(self) -> None:
        """把落盘的后台设置作用到运行时对象上（只在构造末尾调用一次）。

        两条规则刻意不对称：
        - `enabled is False` 才禁用（没设过 = 用注册表默认，不主动 enable）；
        - `auto_allow is True` 才放行（没设过 = 交给 `tool_policy` 配置判定）。

        于是「清除覆盖项」自然回到配置默认，无需在这里写回滚逻辑。副作用是
        运行时改后台设置**当场生效**（set_auto_allow / disable 都是即时改对象），
        只有重启才需要这条启动回放。
        """
        for tool in self.registry.list_all():
            overrides = self.admin_store.tool_overrides(tool.name)
            if overrides.get("enabled") is False:
                self.registry.disable(tool.name)
            if overrides.get("auto_allow") is True:
                self.permission_policy.set_auto_allow(tool.name, True)

    def admin_set_tool(
        self,
        name: str,
        *,
        enabled: bool | None = None,
        auto_allow: bool | None = None,
        timeout: int | None = None,
        output_truncation: int | None = None,
    ) -> dict[str, Any]:
        """改一个工具的后台设置：即时作用于运行时对象 + 落盘覆盖项。

        参数为 None 表示「这一项不动」（路由层用 exclude_unset 保证只透传用户
        真正改过的字段）；要清除某个覆盖项则由路由层显式传 null。返回更新后的
        整条工具记录，前端直接替换卡片即可。
        """
        tool = next(
            (item for item in self.registry.list_all() if item.name == name),
            None,
        )
        if tool is None:
            raise KeyError(f"找不到工具：{name}")

        updates: dict[str, Any] = {}
        if enabled is not None:
            # 先改运行时再落盘：注册表是当前生效的那个（next 声明全量工具 schema
            # 是静态前缀，禁用只影响执行门禁，不会把工具从模型视野里摘掉）。
            updates["enabled"] = bool(enabled)
            if enabled:
                self.registry.enable(name)
            else:
                self.registry.disable(name)
        if auto_allow is not None:
            updates["auto_allow"] = bool(auto_allow)
            self.permission_policy.set_auto_allow(name, bool(auto_allow))
        if timeout is not None:
            # max(0, ...) 归一：负超时对任何下游都没有意义，直接夹到 0。
            updates["timeout"] = max(0, int(timeout))
        if output_truncation is not None:
            updates["output_truncation"] = max(0, int(output_truncation))

        self.admin_store.set_tool_override(name, **updates)
        # 从 admin_tools() 里取回而不是自己拼 dict：保证返回结构与列表接口逐字段
        # 一致（前端用同一个渲染分支）。
        return next(item for item in self.admin_tools() if item["name"] == name)

    def admin_skills(self) -> list[dict[str, Any]]:
        """管理后台的 Skill 清单（**展示用**：技能已不参与运行时）。

        【2026-09 下线】技能选择（规划 → 打分 → 注入技能段）已整体删除，技能现在只是
        仓库里的文本（`skills/<name>/SKILL.md`）。因此这里列的是"有哪些技能文本"，
        `enabled` / `priority` 两个字段仅为兼容既有前端与覆盖项存储而保留——
        它们**不再影响任何运行时行为**（曾经由 `SkillSelector` 消费）。
        """
        skills: list[dict[str, Any]] = []
        for skill in self.skill_provider.list_skills():
            overrides = self.admin_store.skill_overrides(skill.name)
            skills.append(
                {
                    "name": skill.name,
                    "description": skill.description,
                    "path": str(skill.path),
                    "category": str(skill.metadata.get("category", "")),
                    "keywords": str(skill.metadata.get("keywords", "")),
                    "version": skill.metadata.get("version"),
                    "enabled": bool(overrides.get("enabled", True)),
                    "priority": int(overrides.get("priority", 0)),
                }
            )
        return skills

    def admin_set_skill(
        self,
        name: str,
        *,
        enabled: bool | None = None,
        priority: int | None = None,
    ) -> dict[str, Any]:
        """改一个 Skill 的后台设置；`load_skill` 兼作存在性校验。

        先 `load_skill(name)` 再落盘：加载失败会抛异常，路由层翻成 404，
        于是「改一个不存在的 Skill」不会往 AdminStore 里写垃圾覆盖项。
        """
        self.skill_provider.load_skill(name)
        updates: dict[str, Any] = {}
        if enabled is not None:
            updates["enabled"] = bool(enabled)
        if priority is not None:
            updates["priority"] = int(priority)
        self.admin_store.set_skill_override(name, **updates)
        return next(item for item in self.admin_skills() if item["name"] == name)

    def admin_users(self) -> list[dict[str, Any]]:
        """本地用户列表（无鉴权、无登录态，纯台账：见 admin_state 的说明）。"""
        return self.admin_store.users()

    def admin_upsert_user(
        self,
        user_id: str,
        *,
        name: str | None = None,
        role: str | None = None,
        token_quota: Any = _UNSET,
        enabled: bool | None = None,
    ) -> dict[str, Any]:
        """新增或局部更新用户；`token_quota` 用 `_UNSET` 而非 None 表示「不改」。

        这里必须用哨兵：`token_quota=None` 是合法值（表示不限额），拿 None
        当「没传」会让「设为不限额」变成「什么都不做」。其余字段的 None 沿用
        「不改」语义。
        """
        updates: dict[str, Any] = {}
        if name is not None:
            updates["name"] = name
        if role is not None:
            updates["role"] = role
        if token_quota is not _UNSET:
            updates["token_quota"] = token_quota
        if enabled is not None:
            updates["enabled"] = enabled
        return self.admin_store.upsert_user(user_id, **updates)

    def admin_usage(self) -> dict[str, Any]:
        """按 cost 日志聚合用量：总计 + 按模型 + 按调用类型 + 按天趋势。

        数据源是**落盘的 jsonl**（`logging.cost_path`），不是内存里的
        `CostTracker`：进程重启后内存统计清零，而后台用量页需要看历史。
        代价是每次请求都要把整个文件读一遍——本地单用户量级可以接受，
        真要长期跑需要改成增量读或预聚合。

        金额一律走 `Decimal`（见 `cost/aggregate.py`），只有出口才转成字符串
        给前端。桶结构与累加口径由 `cost/aggregate.py` 统一提供——三份聚合
        （本处 / 回归脚本 / `CostTracker`）此前各写一份，且金额一份用 Decimal
        一份用 float，两份报表"声称对得上"其实已经分叉。
        """
        events = self._read_jsonl(self.app_config.logging.cost_path)
        # 2026-11 修 bug：这里原本把 `requests` 预置成 `len(events)`，而
        # `_accumulate_usage` 又对每条事件 +1 —— 总计栏显示的是**实际请求数的两倍**
        # （而 by_model / by_kind / by_day 各自从 0 起算，本来是对的，于是总计与
        # 分项之和永远对不上）。桶必须从空桶开始累加：`requests` 就是事件数。
        summary = self._usage_bucket()
        by_model: dict[str, dict[str, Any]] = {}
        by_kind: dict[str, dict[str, Any]] = {}
        by_day: dict[str, dict[str, Any]] = {}
        currency = "USD"

        for event in events:
            self._accumulate_usage(summary, event)
            model = str(event.get("model") or "unknown")
            kind = str(event.get("kind") or "unclassified")
            day = str(event.get("timestamp") or "")[:10]
            currency = str(event.get("currency") or currency)
            self._accumulate_usage(by_model.setdefault(model, self._usage_bucket()), event)
            self._accumulate_usage(by_kind.setdefault(kind, self._usage_bucket()), event)
            self._accumulate_usage(by_day.setdefault(day, self._usage_bucket()), event)

        return {
            "currency": currency,
            "summary": self._usage_public(summary),
            "by_model": {
                key: self._usage_public(value)
                for key, value in sorted(by_model.items())
            },
            "by_kind": {
                key: self._usage_public(value)
                for key, value in sorted(by_kind.items())
            },
            "trend": [
                {
                    "date": day,
                    **self._usage_public(value),
                }
                for day, value in sorted(by_day.items())
            ],
        }

    def cost_balance(self) -> dict[str, Any]:
        """成本悬浮窗数据：用量汇总 + 预算 + 余额。

        `remaining = budget - spent` 只在设过预算时给出（没设预算时是 None
        而不是负数或 0，前端据此区分「未设预算」与「预算耗尽」）。
        `budget_raw` 从 JSON 读回来可能是字符串、数字甚至脏值，因此用
        try/except 兜住解析失败并降级为「没设预算」，不让后台页 500。
        """
        usage = self.admin_usage()
        spent = Decimal(str(usage["summary"]["total_cost"]))
        budget_raw = self.admin_store.get_budget()
        budget: Decimal | None = None
        if budget_raw is not None:
            try:
                budget = Decimal(str(budget_raw))
            except Exception:
                budget = None
        remaining = None if budget is None else budget - spent
        return {
            "currency": usage["currency"],
            "budget": str(budget) if budget is not None else None,
            "spent": str(spent),
            "remaining": str(remaining) if remaining is not None else None,
            "budget_set": budget is not None,
            "summary": usage["summary"],
            "by_model": usage["by_model"],
            "by_kind": usage["by_kind"],
            "trend": usage["trend"],
        }

    def set_cost_budget(self, budget: Any) -> dict[str, Any]:
        """设置预算；`None` 表示清除预算。

        先过一遍 `Decimal` 校验合法性，再**存字符串**：JSON 里存 float 会在
        读写往返中丢精度，而金额比较（`budget - spent`）必须是精确十进制。
        """
        normalized: Any = None
        if budget is not None:
            try:
                normalized = str(Decimal(str(budget)))
            except Exception as exc:
                raise ValueError("预算必须是有效数字。") from exc
        self.admin_store.set_budget(normalized)
        return self.cost_balance()

    def deepseek_balance(self) -> dict[str, Any]:
        """查询 DeepSeek 账户真实余额（唯一一处主动外呼）。

        用标准库 `urllib` 而不是 httpx/requests：本文件虽然身处 webapp 子系统，
        但这一处没有引入依赖的必要（后端 requirements 里的第三方依赖保持最小）。

        错误一律以 `{"available": False, "error": ...}` 表达而不抛异常：悬浮窗
        只是锦上添花的信息，key 没配 / 网络不通都不该让前端看到 500。三个
        except 分支分别对应「服务端返回非 2xx」「网络层失败」「其它（如 JSON
        解析失败）」，错误文案里保留 HTTP 状态码与响应体便于排查。
        """
        api_key = os.getenv("DEEPSEEK_API_KEY")
        if not api_key:
            return {"available": False, "error": "未配置 DEEPSEEK_API_KEY。"}

        request = urllib.request.Request(
            "https://api.deepseek.com/user/balance",
            headers={
                "Authorization": f"Bearer {api_key}",
                "Accept": "application/json",
            },
            method="GET",
        )
        try:
            with urllib.request.urlopen(request, timeout=20) as response:
                payload = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            return {"available": False, "error": f"HTTP {exc.code} {body}"}
        except urllib.error.URLError as exc:
            return {"available": False, "error": f"网络错误：{exc.reason}"}
        except Exception as exc:
            return {"available": False, "error": f"余额查询失败：{exc}"}

        balance_infos = payload.get("balance_infos")
        if not isinstance(balance_infos, list):
            balance_infos = []
        return {
            "available": True,
            "is_available": payload.get("is_available"),
            "balance_infos": balance_infos,
        }

    def upload_image(self, filename: str, data_base64: str) -> dict[str, Any]:
        """把前端传来的 base64 图片落盘，返回 `image_view` 能用的相对路径。

        三道校验缺一不可（图片内容会进模型上下文，也会落进工作区）：
        1. 视觉能力未启用直接拒绝，避免落下一堆没人能读的文件；
        2. 扩展名必须落在 `vision.allowed_formats` 白名单里 —— 白名单是配置项，
           与 `image_view` 的守卫共用一份，不要在这里另开一份判断；
        3. `b64decode(validate=True)` + 字节数上限，先解码再判大小（上限按**解码后**
           的字节算，base64 体积约是它的 4/3）。

        文件名被刻意丢弃：只取 `Path(...).name` 拿扩展名，落盘用 uuid 重命名，
        于是 `../../config.json` 之类的路径片段与同名覆盖都不成立。
        """
        if not self.app_config.vision.enabled:
            raise ValueError("视觉能力未启用。")

        safe_name = Path(str(filename or "")).name
        extension = Path(safe_name).suffix.lstrip(".").lower()
        if extension not in self.app_config.vision.allowed_formats:
            allowed = ", ".join(sorted(self.app_config.vision.allowed_formats))
            raise ValueError(
                f"不支持的图片格式：{extension or '<无扩展名>'}，允许：{allowed}"
            )

        try:
            data = base64.b64decode(data_base64, validate=True)
        except (binascii.Error, ValueError) as exc:
            raise ValueError("图片数据不是有效的 base64。") from exc

        if len(data) > self.app_config.vision.max_image_bytes:
            raise ValueError(
                f"图片过大：{len(data)} 字节，超过上限 "
                f"{self.app_config.vision.max_image_bytes} 字节。"
            )

        upload_dir = Path(self.app_config.workspace.root) / "data" / "uploads"
        upload_dir.mkdir(parents=True, exist_ok=True)
        saved_name = f"{uuid.uuid4().hex}.{extension}"
        target = upload_dir / saved_name
        target.write_bytes(data)
        return {
            "path": f"data/uploads/{saved_name}",
            "name": safe_name,
            "bytes": len(data),
        }

    def uploaded_image_path(self, name: str) -> Path:
        """把 `/api/uploads/{name}` 的文件名解析成一个安全的本地路径。

        越界防线是**解析后比对父目录**（`candidate.parent != upload_dir`），
        而不是字符串检查 `..`：`Path(...).name` 先剥掉所有目录部分，再 `resolve()`
        解掉符号链接，两道叠加才能保证结果落在 upload 目录内。不满足就抛
        KeyError，由路由层统一翻成 404 —— 不区分「不存在」与「越界」，
        避免把目录结构泄露给调用方。
        """
        upload_dir = (
            Path(self.app_config.workspace.root) / "data" / "uploads"
        ).resolve()
        candidate = (upload_dir / Path(str(name)).name).resolve()
        if candidate.parent != upload_dir or not candidate.is_file():
            raise KeyError("文件不存在。")
        return candidate

    def admin_export_conversation(self, conversation_id: str) -> dict[str, Any]:
        """导出单个会话的完整元数据与消息流（供下载为 JSON）。

        用 `get`（只读）而不是 `get_or_create`：导出不存在的会话应当 404，
        而不是顺手造一个空会话出来。
        """
        conversation = self.conversations.get(conversation_id)
        if conversation is None:
            raise KeyError("会话不存在。")
        return {
            "id": conversation.id,
            "title": conversation.title,
            "created_at": conversation.created_at,
            "updated_at": conversation.updated_at,
            "message_count": conversation.message_count,
            "messages": conversation.messages,
        }

    def admin_export_traces(self, limit: int = 100) -> list[dict[str, Any]]:
        """导出最近的 trace 原始记录（末尾 limit 条）。

        直接回原始 dict，不做字段裁剪或排序：trace 是排查用的原始事实，
        任何加工都可能掩盖证据。
        """
        return self._read_jsonl(self.app_config.logging.trace_path)[-limit:]

    def admin_export_costs(self, limit: int = 100) -> list[dict[str, Any]]:
        """导出最近的 cost 原始记录（末尾 limit 条）；与 `/api/admin/usage` 同源。"""
        return self._read_jsonl(self.app_config.logging.cost_path)[-limit:]

    @staticmethod
    def _usage_bucket() -> dict[str, Any]:
        """空用量桶（结构 / 字段名 / 金额口径的唯一真源在 `cost/aggregate.py`）。"""
        return empty_usage_bucket()

    @staticmethod
    def _accumulate_usage(bucket: dict[str, Any], event: dict[str, Any]) -> None:
        """把一个 cost 事件累加进桶（宽容口径见 `cost.aggregate.accumulate_usage_event`）。"""
        accumulate_usage_event(bucket, event)

    @staticmethod
    def _usage_public(bucket: dict[str, Any]) -> dict[str, Any]:
        """出口视图：把 Decimal 金额转成字符串（见 `cost.aggregate.usage_public_dict`）。"""
        return usage_public_dict(bucket)

    @staticmethod
    def _read_jsonl(path: str | Path) -> list[dict[str, Any]]:
        """逐行读 jsonl；文件不存在回空列表，坏行跳过。

        成本 / trace 日志是 append-only 的运行期产物：进程被强杀可能留下半行
        JSON，`json.JSONDecodeError` 直接 `continue` 是为了让整个文件仍可读
        （代价是那一行被静默丢弃，不做日志——这里是展示路径，不是审计路径）。
        """
        path = Path(path)
        if not path.exists():
            return []
        events: list[dict[str, Any]] = []
        with path.open("r", encoding="utf-8") as file:
            for line in file:
                if not line.strip():
                    continue
                try:
                    events.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
        return events

    def _get_memory(self, conversation_id: str) -> ConversationMemory:
        """取（或惰性建）某会话的产品记忆，并用落盘记录回灌。

        为什么需要回灌：`_memories` 是进程内的，重启即空；而 GUI 的历史消息
        来自另一条通路（门面按 conversation_id 读写 `ConversationLog`）。
        不把记录层的摘要与最近消息喂回来的话，重启后会出现「前端看得到历史、
        模型却完全不知道聊过什么」的割裂。
        """
        memory = self._memories.get(conversation_id)
        if memory is None:
            memory = ConversationMemory()
            # 新建会话记忆时用落盘记录回灌：重启后本会话的摘要与最近消息与记录层一致。
            restore_memory_from_log(
                memory,
                ConversationLog(
                    directory=self.app_config.logging.session_log_dir,
                    session_id=conversation_id,
                ),
            )
            self._memories[conversation_id] = memory
        return memory

    def list_pending(self) -> list[dict[str, Any]]:
        """待确认项清单：直接投影 `LoopStateStore.pending()` 的字段。

        数据源是**落盘快照**而不是 `_paused_runs`：这样重启后前端仍能看到
        「有一条工具调用在等确认」，而且能拿 id 去 `/confirm`（那条路径会
        走快照重建）。`continuation` 类型的挂起没有具体工具，因此 tool_name
        与 arguments 分别是 None 与空 dict。
        """
        items: list[dict[str, Any]] = []
        for state in self.loop_state_store.pending():
            tool_call = state.tool_call
            items.append(
                {
                    "id": state.id,
                    "action_type": state.action_type,
                    "tool_name": tool_call.tool_name if tool_call is not None else None,
                    "arguments": (
                        dict(tool_call.arguments) if tool_call is not None else {}
                    ),
                    "reason": state.reason,
                    "status": state.status,
                    "created_at": state.created_at,
                }
            )
        return items

    def conversation_messages(self, conversation_id: str) -> list[dict[str, Any]]:
        """回某会话的展示消息（GUI 自己那份，与实际进 prompt 的历史不同源）。"""
        return self.conversations.messages(conversation_id)

    def rename_conversation(self, conversation_id: str, title: str) -> dict[str, Any]:
        """重命名并把结果摊平成 dict（store 返回的是 dataclass，不能直接进响应）。"""
        conversation = self.conversations.rename(conversation_id, title)
        return {
            "id": conversation.id,
            "title": conversation.title,
            "created_at": conversation.created_at,
            "updated_at": conversation.updated_at,
            "message_count": conversation.message_count,
        }

    def delete_conversation(self, conversation_id: str) -> bool:
        """删会话（只删 GUI 元数据）；返回是否存在，供路由层决定 404/200。

        注意同时**不**清理 `_memories` 里该会话的 `ConversationMemory`：进程内
        留着它只是多占一点内存，而重建会话（同 id）时反而能延续摘要。
        """
        return self.conversations.delete(conversation_id)

    def confirm_pending(self, action_id: str) -> dict[str, Any]:
        """确认挂起项并续跑，返回与 `chat()` 同构的响应体。

        两条恢复路径，优先进程内：
        - `_paused_runs` 命中（挂起就发生在本进程且未重启）→ 沿用同一个
          `HarnessSession`，它持有当时的 runner 现场，于是能不重问模型直接
          执行那个待确认的请求并继续循环；这也是"同 runner 才能续跑"的含义；
        - 未命中（重启过，或挂起由 CLI 产生）→ 用 `state` 快照重建 runner
          再续跑（`resume_from_state`）；快照里带着上下文、步数、去重状态与
          策略配置，因此恢复出的循环与挂起前连续。

        `action_type == "continuation"` 是另一类挂起（步数上限待继续），
        它没有待确认的工具，走的也是对应的一组 resume 方法。

        续跑后若**再次**挂起（还有别的请求要确认），新现场会被重新登记；
        真正跑完才把原 action 标成 completed，形成 状态机
        `pending → approved → completed`（见 harness/pending.py）。

        四象限（approval/continuation × 进程内/快照重建）与"何时摘进程内现场"的
        唯一实现在 `harness/resume.py`，与 CLI 的 `/confirm <id>` 共用同一份。
        """
        # 进程内先摘现场（现场已被消费；恢复信息都在 LoopState 快照里）。
        paused = self._paused_runs.pop(action_id, None)
        result = resume_pending(
            self.loop_state_store,
            action_id,
            paused_session=paused,
            # 重启恢复：由门面从 LoopState 重建 runner 并补齐记账（惰性建，
            # 进程内命中时不白建一个门面）。
            fresh_session_factory=lambda: self._build_session(
                memory=self._get_memory(""),
                progress_sink=self.progress_router,
            ),
        )
        ctx = result.context
        response: dict[str, Any] = {
            "ok": True,
            "final_response": ctx.final_response,
            "selected_tools": sorted(
                str(spec["name"]) for spec in self.prefix_profile.tool_specs
            ),
            "tool_calls": list(ctx.tool_calls),
            "stop_reason": ctx.stop_reason,
            "trace_id": ctx.trace_id,
            "pending_action_id": ctx.pending_action_id,
        }
        if not complete_pending(self.loop_state_store, action_id, result):
            # 恢复后又挂起：登记新现场，原动作保持 approved。
            self._paused_runs[ctx.pending_action_id] = result.session
        return response

    def reject_pending(self, action_id: str) -> dict[str, Any]:
        """拒绝挂起项：只丢现场，不执行任何工具。

        同时把进程内登记的 session 移除，避免它一直攥着上一轮的 runner 现场
        （拒绝之后那个现场再无用处，留着只会让 `_paused_runs` 增长）。
        状态置 rejected 由 `LoopStateStore.reject` 负责，它也会校验当前状态。
        """
        self._paused_runs.pop(action_id, None)
        state = self.loop_state_store.reject(action_id)
        return {
            "ok": True,
            "action": {
                "id": state.id,
                "action_type": state.action_type,
            },
        }

    def cost_summary(self) -> dict[str, Any]:
        """进程内累计成本（`CostTracker` 的口径，自进程启动起算）。

        与 `admin_usage()` 的区别：那个按落盘日志聚合、跨重启；这个只看当前
        进程，因此重启后从零开始。`/api/cost/summary` 走这条，后台用量页走另一条。
        """
        return self.cost_tracker.summary()

    def recent_traces(self, limit: int = 20) -> list[dict[str, Any]]:
        """读 trace 落盘文件并回末尾 limit 条（Inspector 面板的 trace 列表）。

        与 `admin_export_traces` 读同一个文件、同样是「末尾 limit 条」，
        但这里没有复用 `_read_jsonl`，两份实现的容错行为目前一致（坏行跳过、
        文件不存在回空列表）；改容错策略时两处都要动。
        """
        path = Path(self.app_config.logging.trace_path)
        if not path.exists():
            return []

        traces: list[dict[str, Any]] = []
        with path.open("r", encoding="utf-8") as file:
            for line in file:
                if not line.strip():
                    continue
                try:
                    traces.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
        return traces[-limit:]
