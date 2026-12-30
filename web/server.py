"""内置单页 GUI 的 HTTP 后端（标准库实现，无第三方依赖）。

职责：把 `web/` 下的三个静态文件（index.html / app.js / style.css）与一个
`POST /api/chat` 接口服务出去，让浏览器能用上本地 Agent。它是与 `chat.py`
**并列的另一个入口**：两者都把 LLM、工具注册表、会话门面装成同一套
（`HarnessSession` + 会话级 `PrefixProfile` 前缀快照 + `build_turn_hooks`
收尾钩子），差别只在输入输出形态，以及下面这几处产品取舍：

- 用 `ThreadingHTTPServer` 提供并发请求能力，但**只持有一个全局 ChatSession**
  （见 `GuiRequestHandler.session`）：Web 端是单会话入口，会话记录固定
  `session_id="web"`，重启后继续写同一份文件；
- 不接 `CostTracker`：成本/用量统计在 `webapp/backend/app/service.py` 那条
  路径上（它用 `CostTrackingLLM` 包住 LLM 客户端）；
- 不接 mediator：本入口没有 mediator client，输出端不做后置处理；
- 进度事件统一丢弃（`NoopProgressSink`）：HTTP 是一次请求一次响应、没有推送
  通道，实时进度是 `webapp/` 的 WebSocket 后端负责的事。

关键不变量：**本模块只用标准库**。仓库里唯一允许引入第三方依赖（FastAPI +
Vite）的子系统是 `webapp/`，主 CLI 与 harness 都必须能在裸解释器上跑起来
（AGENTS.md 第三节），因此这里不能 import fastapi / uvicorn。同理，`web/` 的
静态资源也用 `Path.read_bytes()` 直接回写，不引模板引擎。

启动方式：`python -m web.server`（默认 127.0.0.1:8765，可用 `--host` /
`--port` 或环境变量 `GUI_HOST` / `GUI_PORT` 覆盖）。需要前后端分离的完整 GUI
（会话列表、管理后台、成本悬浮窗）走 `tools/start_gui.py`。
"""

from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from agent import AgentTraceLogger, NoopProgressSink, ToolPermissionPolicy
from agent_modes import ModeRouter, ModeRuntime
from agent_tools import ToolRegistry
from config import (
    ConfigFileNotFoundError,
    create_llm,
    credential_hint,
    load_config,
    load_env,
    missing_credentials,
    resolve_python_command,
)
from harness.conversation import ConversationLog
from harness.session import HarnessSession, TurnRequest
from memory import ConversationMemory, ImportantMemoryStore
from post_turn import update_persona_at_session_end
from prompt import (
    load_memory_consolidation_prompt,
    load_persona_update_prompt,
)
from prompt.assembler import TemplatePromptAssembler
# 三入口共用的装配构造器（与 chat.py / webapp 走同一份实现，见该模块 docstring）。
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
from time_context import attach_time_stamp


# 静态页面（index.html / app.js / style.css）所在目录：仅服务本目录下的
# 固定三个文件，不做目录遍历，避免把仓库其他位置意外暴露到 HTTP 上。
WEB_DIR = Path(__file__).resolve().parent


@dataclass(frozen=True)
class _WebModeContext:
    """单页 GUI 一个模式的会话现场（与 chat.py 的 _CliModeContext 同型）。

    每条模式线独立的 ConversationLog（session_id `web#<模式名>`）与会话记忆
    （压缩前沿不变量要求 memory 与 log 一一对应）；长期重要记忆全局共享。
    """

    runtime: ModeRuntime
    memory: ConversationMemory
    conversation_log: ConversationLog
    session: HarnessSession


class ChatSession:
    """Web 端的全局会话：装配一次资源，承载多次 turn。

    与 `chat.py` 的装配方式刻意保持一致（同一个 `HarnessSession` 门面、同一份
    `PrefixProfile` 前缀快照、同一组 `build_turn_hooks` 收尾钩子），这样两条入口
    不会各自演化出不同的循环语义。

    它**不是线程安全**的：`GuiRequestHandler.session` 是类属性，所有请求线程
    共用同一份 `ConversationMemory` / `HarnessSession` 现场。并发两个
    `POST /api/chat` 会互相踩 memory 与 runner 的「最近一次 turn」现场。
    本地单页 GUI 一次只发一条消息，这个取舍被接受；需要真正并发的多会话
    请用 `webapp/backend/app/service.py`，它按 conversation_id 隔离
    memory、会话记录与 cancel 事件。
    """

    def __init__(self, app_config: Any = None) -> None:
        """按固定顺序装配一次：配置 → LLM → 记忆/人格 → 工具 → 会话门面。

        顺序有耦合，不能随意调换：注册表构造依赖 workspace 权限段，
        `PrefixProfile` 依赖注册表已建好（它要固化全量工具 schema），
        `HarnessSession` 又同时需要前两者。

        与另外两个入口**逐块对应的那些装配**（存储路径、人格、注册表、运行配置、
        验证策略、模式运行时、收尾钩子、模式线）都走 `runtime_assembly` 的同一个
        函数（2026-11 抽出的，见该模块 docstring）；本入口的**有意差异**只有三处，
        都写在了各自的调用点上：不接 `image_view`（没有视觉客户端）、没有 mediator
        后置处理、不打印 pending 提示。

        `app_config` 由 `serve` 传入（它已经读过一次并做过凭据检查）；不传就自己读
        （保持"直接构造 ChatSession() 也能用"的旧语义）。
        """
        load_env()
        self.app_config = app_config if app_config is not None else load_config()
        # primary 驱动对话主循环；utility 只服务后台整理（摘要 / 人格 / 重要记忆）。
        self.primary_llm = create_llm(self.app_config, role="primary")
        self.utility_llm = create_llm(self.app_config, role="utility")

        # 测试模式把存储切到隔离库（含重要记忆库与备忘），见
        # runtime_assembly.resolve_engine_paths；`load_config` 的默认值是第一道。
        engine_paths = resolve_engine_paths(self.app_config)
        self.important_memory_store = ImportantMemoryStore(
            engine_paths.important_memory
        )
        self.persona_profile = build_persona_profile(self.app_config)

        # 工具使用 prompt 的运行时适配（python 命令 / shell 环境）经
        # tool_use_prompt_adapter 对所有模式统一生效（见 build_mode_runtimes）。
        python_command = resolve_python_command(self.app_config.runtime)

        # 注册表在构造时就吸收了 workspace 的读写白名单与受保护路径，
        # 之后单次 turn 不再重新读盘，因此运行中改 config.json 不会影响本次会话。
        # `vision_client` 刻意留空：**本入口不接 image_view**（它需要视觉模型
        # 客户端，内置单页 GUI 不建）。这与 webapp 入口的能力差异是有意的，不是
        # 漏传参数——以前这里少写 4 个 vision 参数，从签名上分不出两者。
        self.registry: ToolRegistry = build_registry_from_config(
            self.app_config,
            important_memory_store=self.important_memory_store,
            vision_client=None,
        )
        self.permission_policy = ToolPermissionPolicy(self.app_config.tool_policy)
        # AgentRunConfig 是「被消费的运行配置集合」：门面会把它 asdict 进 trace，
        # 所以这里逐字段从配置搬运，新增配置项必须同步补上，否则 trace 里看不到。
        self.agent_run_config = build_agent_run_config(self.app_config)
        # 验证回路默认关闭：配置关闭时得到 None，让 LoopEngine 退回 Noop
        # （行为与未接验证回路时逐字节一致）。
        verification_policy = build_verification_policy(self.app_config)
        self.trace_logger = AgentTraceLogger(
            self.app_config.logging.trace_path,
            enabled=self.app_config.logging.trace_enabled,
        )
        # 多模式（M3）：每模式一套前缀快照 + 会话现场，启动期一次建齐。
        self.mode_runtimes = build_mode_runtimes_for(
            self.app_config,
            registry=self.registry,
            persona_profile=self.persona_profile,
            python_command=python_command,
            base_agent_run_config=self.agent_run_config,
            base_permission_policy=self.permission_policy,
        )
        self.mode_router = ModeRouter(
            self.mode_runtimes, self.app_config.agent_modes.default_mode
        )
        self._mode_contexts: dict[str, _WebModeContext] = {}
        for mode_name, runtime in self.mode_runtimes.items():
            # 每条模式线独立的会话记录（web#<模式名>，文件名经净化）与记忆；
            # 重启后从各自内容恢复（restore 是整体覆盖，必须按线回灌）。
            conversation_log, mode_memory = new_mode_line(
                self.app_config,
                session_id_prefix="web",
                mode_name=mode_name,
            )
            self._mode_contexts[mode_name] = _WebModeContext(
                runtime=runtime,
                memory=mode_memory,
                conversation_log=conversation_log,
                session=HarnessSession(
                    llm_client=self.primary_llm,
                    tool_registry=self.registry,
                    prompt_assembler=TemplatePromptAssembler(),
                    permission_policy=(
                        runtime.permission_policy or self.permission_policy
                    ),
                    agent_run_config=runtime.agent_run_config,
                    trace_logger=self.trace_logger,
                    # 与 chat.py / webapp 的差异（照现状记录，未改行为）：
                    # 本入口不传 cost_tracker（进程内成本统计不在内置 GUI 的
                    # 展示面内）也不传 loop_state_store（/confirm 恢复面只在
                    # CLI 与 webapp）。要补任一项都属于新增能力，先评估再动。
                    progress_sink=NoopProgressSink(),
                    # 该入口没有 mediator client：不做输出端后置处理。
                    response_postprocessor=None,
                    hooks=build_turn_hooks_for(
                        self.app_config,
                        memory=mode_memory,
                        important_memory_store=self.important_memory_store,
                        utility_llm_client=self.utility_llm,
                        memory_consolidation_prompt=load_memory_consolidation_prompt(),
                        trace_logger=self.trace_logger,
                        progress_sink=NoopProgressSink(),
                        conversation_log=conversation_log,
                    ),
                    verification_policy=verification_policy,
                    conversation_log=conversation_log,
                    prompt_mode=runtime.definition.builder_mode,
                    mode_name=mode_name,
                    streaming_enabled=self.app_config.agent.streaming_enabled,
                ),
            )

    def shutdown_persona_update(self) -> None:
        """会话结束（服务停止）时执行一次人格更新（2026-09 从每轮收尾移来）。

        人格段已进装配静态头（工具 schema 之前），会话内严格稳定才不破坏前缀
        缓存。人格全局共享而交流记忆按线隔离，每个有交流记录的模式线各更新
        一次；由 memory.persona_update_enabled 门控（测试模式的隔离开关）。
        """
        if not self.app_config.memory.persona_update_enabled:
            return
        persona_update_prompt = load_persona_update_prompt()
        for mode_name in self.mode_router.names():
            context = self._mode_contexts[mode_name]
            if not context.memory.recent_messages:
                continue
            update_persona_at_session_end(
                memory=context.memory,
                persona_profile=self.persona_profile,
                utility_llm_client=self.utility_llm,
                persona_update_prompt=persona_update_prompt,
                trace_logger=self.trace_logger,
            )

    def modes(self) -> dict[str, Any]:
        """模式列表（GET /api/modes）：名称、工具数与当前标记。"""
        return {
            "current": self.mode_router.current_name,
            "modes": [
                {
                    "name": name,
                    "tool_count": runtime.tool_count,
                    "current": name == self.mode_router.current_name,
                }
                for name, runtime in self.mode_runtimes.items()
            ],
        }

    def chat(self, user_message: str, mode: str | None = None) -> dict[str, Any]:
        """跑一个 turn，返回给前端 JSON 用的扁平结果。

        `mode` 显式传入时先切换当前模式（未知名字返回 ok=False，不跑 turn），
        缺省用当前模式；切换与执行同请求完成，回包里的 `mode` 是实际生效值。

        异常在这里被整体兜住并转成 `{"ok": False, "error": ...}`：调用方是
        HTTP handler，让它抛出去只会得到一个断开的连接和 500 空响应体，
        浏览器端拿不到任何可读原因。
        """
        message = user_message.strip()
        if not message:
            return {"ok": False, "error": "消息不能为空。"}
        if mode is not None:
            try:
                self.mode_router.switch(str(mode).strip())
            except ValueError as exc:
                return {"ok": False, "error": str(exc)}

        context = self._mode_contexts[self.mode_router.current_name]
        runtime = context.runtime

        # 重要记忆不进测试模式 prompt（避免测试内容与真实记忆互相污染）。
        important_memory_context = (
            ""
            if self.app_config.runtime.test_mode
            else self.important_memory_store.build_prompt_context()
        )
        try:
            # 装配输入全部经 TurnRequest 显式传入：门面（HarnessSession）不读全局
            # 配置，也不 import memory / persona / prompt，所以这里必须把前缀快照、
            # 人格与记忆现场一次性交齐。
            ctx = context.session.run_turn(
                TurnRequest(
                    message=message,
                    # 模型可见的那份带当前时间戳（见 time_context.py）；message 保持原话。
                    agent_task=attach_time_stamp(message),
                    persona=runtime.persona,
                    prefix=runtime.prefix_profile,
                    system_prompt=runtime.definition.system_prompt,
                    tool_use_prompt=runtime.definition.tool_use_prompt,
                    important_memory_context=important_memory_context,
                    conversation_summary=context.memory.conversation_summary,
                    active_constraints=context.memory.active_constraints,
                    recent_messages=context.memory.recent_messages,
                    max_prompt_characters=runtime.max_prompt_characters,
                )
            )
        except Exception as exc:
            return {"ok": False, "error": str(exc)}

        # `selected_tools` 取自**当前模式的前缀快照**而非当轮选择结果：新循环语义下
        # schema 静态进前缀、不做逐轮工具选择，所以这份列表等于「该模式有哪些
        # 工具」，与模型本轮实际调用无关（真调用看 tool_calls）。
        #
        # `pending_action_id` 只在本轮因权限确认 / 步数上限挂起时非空，但本入口
        # **没有确认接口**（只有 /api/chat）：现场会由门面落盘到
        # data/pending_loop.json，需要用户到 CLI 用 /confirm 才能续跑。
        # 这里仍然把 id 回传，是为了让前端至少能提示「有东西在等确认」。
        return {
            "ok": True,
            "mode": self.mode_router.current_name,
            "final_response": ctx.final_response,
            "selected_tools": sorted(
                str(spec["name"]) for spec in runtime.prefix_profile.tool_specs
            ),
            "tool_calls": list(ctx.tool_calls),
            "stop_reason": ctx.stop_reason,
            "trace_id": ctx.trace_id,
            "pending_action_id": ctx.pending_action_id,
        }


class GuiRequestHandler(BaseHTTPRequestHandler):
    """三个 GET 静态资源 + 一个 POST 接口的极简路由。

    `session` 声明为**类属性**：`BaseHTTPRequestHandler` 由服务器为每个请求
    新建一个 handler 实例，把唯一的 ChatSession 挂在类上才能跨请求复用
    （实例属性会随请求结束丢失）。代价就是 `ChatSession` 那份非线程安全的
    现场被所有请求线程共享，见其类 docstring。

    未初始化时保持 None，由 `do_POST` 显式回 500：直接 `GuiRequestHandler()`
    起服务（不开 `serve()`）也不会在第一个请求上抛 AttributeError。
    """

    session: ChatSession | None = None

    def do_GET(self) -> None:
        """只映射三个固定路径，其余一律 404。

        刻意不做目录遍历、也不按后缀推断 MIME：本目录是源码目录，任何动态
        路径解析都可能把仓库其他文件从 HTTP 暴露出去。
        """
        path = urlparse(self.path).path
        if path == "/":
            self._serve_file(WEB_DIR / "index.html", "text/html; charset=utf-8")
            return
        if path == "/app.js":
            self._serve_file(WEB_DIR / "app.js", "text/javascript; charset=utf-8")
            return
        if path == "/style.css":
            self._serve_file(WEB_DIR / "style.css", "text/css; charset=utf-8")
            return
        if path == "/api/modes":
            if self.session is None:
                self._send_json(500, {"error": "聊天服务未初始化。"})
                return
            self._send_json(200, self.session.modes())
            return
        self._send_json(404, {"error": "not found"})

    def do_POST(self) -> None:
        """`POST /api/chat`：同步跑完一个 turn 再整体回响应（无流式/无推送）。"""
        path = urlparse(self.path).path
        if path != "/api/chat":
            self._send_json(404, {"error": "not found"})
            return

        # 请求体解析失败要区分于业务失败：前者 400（客户端格式错），
        # 后者由 ChatSession.chat 的 ok=False 决定用 500 回。
        try:
            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length) or b"{}")
        except (ValueError, json.JSONDecodeError):
            self._send_json(400, {"error": "请求体必须是 JSON。"})
            return

        if self.session is None:
            self._send_json(500, {"error": "聊天服务未初始化。"})
            return

        raw_mode = payload.get("mode")
        mode = str(raw_mode).strip() if isinstance(raw_mode, str) and raw_mode.strip() else None
        result = self.session.chat(str(payload.get("message") or ""), mode=mode)
        self._send_json(200 if result.get("ok") else 500, result)

    def _serve_file(self, path: Path, content_type: str) -> None:
        """回一个静态文件；文件缺失退化为 JSON 404（与 API 的错误格式统一）。"""
        if not path.exists():
            self._send_json(404, {"error": "not found"})
            return
        body = path.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_json(self, status: int, payload: dict[str, Any]) -> None:
        """统一的 JSON 响应出口：显式 UTF-8 + Content-Length。

        `ensure_ascii=False` 是刻意的：中文回复直接以 UTF-8 字节上网，
        前端不必再解 unicode 转义，日志里也可读。
        """
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args) -> None:
        # Keep the local GUI console quiet; important messages are logged elsewhere.
        # 覆盖标准库的 access log：本地 GUI 每刷新一次就打三行日志，会把
        # Agent 自己的 trace/进度输出冲掉；真正的观测在 trace / progress 里。
        return


def serve(host: str = "127.0.0.1", port: int = 8765) -> None:
    """构造全局会话并阻塞服务；Ctrl-C 优雅退出。

    只绑定 127.0.0.1 是安全默认值：服务本身**没有任何鉴权**，且 Agent 手握
    文件读写与命令执行工具，暴露到 0.0.0.0 等于把工具权限交给同网段所有人。

    配置/凭据缺失在这里被拦成**可读的一行提示**（退出码 1）：`ChatSession`
    里的 `load_config` 失败会抛 `ConfigFileNotFoundError`，而缺 key 时 LLM
    客户端要到第一次真实请求才报错——两种都应该在启动阶段就说清楚。
    """
    load_env()
    try:
        app_config = load_config()
    except ConfigFileNotFoundError as exc:
        print(str(exc), file=sys.stderr)
        raise SystemExit(1) from exc
    missing_keys = missing_credentials(app_config)
    if missing_keys:
        print(credential_hint(app_config, missing_keys), file=sys.stderr)
        raise SystemExit(1)
    # 复用刚读到的配置，不重复读盘（`ChatSession` 支持传入现成的 AppConfig）。
    GuiRequestHandler.session = ChatSession(app_config=app_config)
    server = ThreadingHTTPServer((host, port), GuiRequestHandler)
    print(f"GUI 服务已启动：http://{host}:{port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        # Ctrl-C 是本地 GUI 的正常退出方式，不打堆栈。
        pass
    finally:
        server.server_close()
        # 会话结束（2026-09）：人格更新从每轮收尾移到服务停止时执行一次。
        GuiRequestHandler.session.shutdown_persona_update()


if __name__ == "__main__":
    import argparse

    # 端口/地址优先取命令行，其次环境变量，最后默认值 —— 与
    # `tools/start_gui.py` 用 GUI_BACKEND_PORT 的方式区分：那边是前后端分离
    # 的 FastAPI 后端，这里是单页 GUI。
    parser = argparse.ArgumentParser(description="Run the local agent GUI.")
    parser.add_argument("--host", default=os.getenv("GUI_HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.getenv("GUI_PORT", "8765")))
    args = parser.parse_args()
    serve(host=args.host, port=args.port)
