"""三个入口共用的一段装配：配置 → 运行时对象（2026-11 抽出）。

**为什么存在**：`config.json` 到运行时对象的搬运原本在三个入口各写了一遍
（`chat.py::main`、`web/server.py::ChatSession.__init__`、
`webapp/backend/app/service.py::AgentService.__init__`），一共 12 类、约 30 个
调用点等价或近乎等价。这让"防漂移手段本身成了漂移来源"：

- `web/server.py` 的 `build_default_registry` 少了 4 个 vision 参数（该入口没有
  vision 客户端）—— **有意差异与无意遗漏长得一样**，以后新增注册表参数时漏哪
  一份都不报错，只会静默少能力；
- `build_mode_runtimes` 里那段 10 行 `tool_use_prompt_adapter` lambda 在三处逐字
  相同，改一处忘两处就会让某个入口的 prompt 前缀字节不同（前缀缓存失效 + 模型
  看到的环境事实互相矛盾）。

**本模块只放"叶子"构造器**（每个都是 `AppConfig` 的纯函数，或只依赖显式入参），
不放"整条装配流程"：三入口各自的构造顺序还有耦合（成本记账要先于客户端、注册表
要先于 `build_mode_runtimes`、管理后台覆盖必须最后应用），那部分留在各自
`__init__` 里读起来更清楚。入口差异（有没有 vision 客户端、有没有 mediator
后置处理、有没有 pending 提示回调）一律做成**显式关键字参数**，不再靠"复制一份再
删几行"表达。

**不放 `chat.py`**：`web/server.py` 受"只用标准库"约束且**不允许 import CLI
入口**（2026-11 前它还 `from chat import ...` 拿两个纯函数，那样服务端会把整个
CLI 依赖图拖进来）。**不放 `webapp/`**：`web/server.py` 不能依赖 webapp 包。

依赖方向：本模块只 import 产品层与 harness，不 import `chat` / `web` /
`webapp`，因此不会与任何入口构成循环。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from agent import ToolPermissionPolicy
from agent.verification import CommandFailureVerificationPolicy
from agent_modes import ModeRuntime, build_mode_runtimes, mode_has_local_execution_tools
from agent_tools import (
    ToolRegistry,
    build_default_registry,
    register_memory_tools,
    register_note_tools,
)
from config import AppConfig
from harness.conversation import ConversationLog
from harness.runner import AgentRunConfig
from harness.session import TurnHooks
from memory import ConversationMemory, ImportantMemoryStore, NoteStore
from persona import PersonaProfile
from post_turn import build_turn_hooks, restore_memory_from_log
from prompt import load_base_persona_prompt, load_safety_boundary_prompt
from runtime_prompt import build_runtime_tool_use_prompt


@dataclass(frozen=True)
class EnginePaths:
    """测试模式会改道的那几个存储位置（`runtime.test_mode` 的隔离开关）。"""

    important_memory: str
    notes: str


def resolve_engine_paths(app_config: AppConfig) -> EnginePaths:
    """解析存储路径，并按 `runtime.test_mode` 切隔离库（第二道隔离）。

    `load_config` 里已有第一道（默认值本身按 test_mode 分支），这里是第二道：
    即使有人在 `config.json` 里手工把路径指到正式库，测试模式仍然强制换库，
    避免自动化流程污染真实长期记忆与备忘。
    """
    test_mode = app_config.runtime.test_mode
    return EnginePaths(
        important_memory=(
            "data/test_important_memories.sqlite"
            if test_mode
            else app_config.memory.important_memory_path
        ),
        notes=("data/test_notes.sqlite" if test_mode else app_config.notes.path),
    )


def build_persona_profile(app_config: AppConfig) -> PersonaProfile:
    """建人格：基础人格 + 硬性安全边界；**测试模式清空演化人格**。

    演化人格是长期个性化状态，测试模式下必须只留基础人格，否则个性化会渗进
    回归结果（与重要记忆隔离同一套动机）。
    """
    profile = PersonaProfile(
        base_persona=load_base_persona_prompt(),
        safety_boundary=load_safety_boundary_prompt(),
    )
    if app_config.runtime.test_mode:
        profile.evolving_persona = ""
    return profile


def build_agent_run_config(app_config: AppConfig) -> AgentRunConfig:
    """把配置搬成「被消费的运行配置集合」。

    该对象会被 `asdict` 进 `trace.config`，所以**新增运行配置项必须补到这里**，
    否则 trace 里看不到真实运行参数（三处各自搬运时最容易漏的就是它）。
    """
    return AgentRunConfig(
        max_tool_steps=app_config.agent.max_tool_steps,
        max_same_tool_calls=app_config.agent.max_same_tool_calls,
        max_tool_result_chars=app_config.agent.max_tool_result_chars,
        continuation_tool_steps=app_config.agent.continuation_tool_steps,
        max_json_repair_retries=app_config.retry.max_json_repair_retries,
        max_verification_retries=app_config.verification.effective_max_retries(),
    )


def build_verification_policy(
    app_config: AppConfig,
) -> CommandFailureVerificationPolicy | None:
    """验证回路策略；**未启用时返回 None**（= LoopEngine 退回 Noop，行为不变）。"""
    if not app_config.verification.enabled:
        return None
    return CommandFailureVerificationPolicy(
        tool_names=app_config.verification.tool_names
    )


def build_registry_from_config(
    app_config: AppConfig,
    *,
    important_memory_store: ImportantMemoryStore,
    vision_client: object | None = None,
) -> ToolRegistry:
    """按配置建默认注册表，并挂上 store 类工具（备忘 / 清单 + 重要记忆）。

    三件事一次做完，顺序固定：`build_default_registry`（工作区边界、trace 路径、
    github / search / vision 配置）→ `register_note_tools` → `register_memory_tools`。
    后两者**必须在 `build_mode_runtimes` 之前**：模式前缀快照要固化工具 schema，
    而 voice 模式的 `tool_names` 引用了记忆工具，缺了会直接启动失败。

    `vision_client` 为 None 时注册表不注册 `image_view`（"看到但调用必失败"比
    看不见更糟）；此时另外三个 vision 参数一并透传也无害（只在有客户端时被用）。
    内置单页 GUI（`web/server.py`）就是**刻意**传 None 的那个入口。
    """
    registry = build_default_registry(
        workspace_root=app_config.workspace.root,
        allowed_read_roots=app_config.workspace.allowed_read_roots,
        allowed_write_roots=app_config.workspace.allowed_write_roots,
        protected_paths=app_config.workspace.protected_paths,
        protected_read_paths=app_config.workspace.protected_read_paths,
        protected_write_paths=app_config.workspace.protected_write_paths,
        trace_log_path=app_config.logging.trace_path,
        vision_client=vision_client,
        vision_max_image_bytes=app_config.vision.max_image_bytes,
        vision_allowed_formats=tuple(app_config.vision.allowed_formats),
        use_files_api=app_config.vision.use_files_api,
        github_token=app_config.github.token,
        search_config=app_config.search,
    )
    paths = resolve_engine_paths(app_config)
    register_note_tools(registry, NoteStore(paths.notes))
    register_memory_tools(registry, important_memory_store)
    return registry


def build_tool_use_prompt_adapter(
    app_config: AppConfig,
    python_command: str,
) -> Callable[[str, str], str]:
    """构造 `build_mode_runtimes` 要的运行时适配器（按模式裁剪 shell 环境声明）。

    shell 环境 / 解释器声明只对"能看到本地执行类工具"的模式有意义（voice 这类
    纯 web 模式跳过，免得建议模型使用它看不见的工具）；test_mode 提示与模式
    无关，对所有模式统一生效。default 模式（全量注册表）因此保持与从前相同的
    前缀字节。
    """
    modes = app_config.agent_modes.modes
    return lambda mode_name, text: build_runtime_tool_use_prompt(
        text,
        python_command=python_command,
        test_mode=app_config.runtime.test_mode,
        include_shell_env=mode_has_local_execution_tools(modes[mode_name].tool_names),
    )


def build_mode_runtimes_for(
    app_config: AppConfig,
    *,
    registry: ToolRegistry,
    persona_profile: PersonaProfile,
    python_command: str,
    base_agent_run_config: AgentRunConfig,
    base_permission_policy: ToolPermissionPolicy | None,
) -> dict[str, ModeRuntime]:
    """装配全部模式的入口无关产物（前缀快照 + 人格 + 循环/权限覆盖）。

    调用时机有硬约束：必须在注册表**追加完** store 类工具之后（前缀快照固化
    当时的工具 schema），之后注册表或磁盘文件的改动不再影响前缀字节。
    """
    return build_mode_runtimes(
        registry,
        persona_profile,
        app_config.agent_modes,
        base_agent_run_config=base_agent_run_config,
        base_permission_policy=base_permission_policy,
        base_max_prompt_characters=app_config.prompt.max_prompt_characters,
        tool_use_prompt_adapter=build_tool_use_prompt_adapter(
            app_config, python_command
        ),
    )


def new_mode_line(
    app_config: AppConfig,
    *,
    session_id_prefix: str,
    mode_name: str,
) -> tuple[ConversationLog, ConversationMemory]:
    """为一个模式线建会话记录 + 对应的产品记忆，并把记录层状态回灌进去。

    两者必须**成对**且**按线隔离**（每个模式一套）：`restore_memory_from_log`
    是整体覆盖语义，跨线调用会把别的模式的摘要灌进来。回灌要发生在构造
    hooks / session 之前，第一轮的 prompt 才带得上与记录层同步的摘要与最近消息。
    """
    conversation_log = ConversationLog(
        directory=app_config.logging.session_log_dir,
        session_id=f"{session_id_prefix}#{mode_name}",
    )
    memory = ConversationMemory()
    restore_memory_from_log(memory, conversation_log)
    return conversation_log, memory


def build_turn_hooks_for(
    app_config: AppConfig,
    *,
    memory: ConversationMemory,
    important_memory_store: ImportantMemoryStore,
    utility_llm_client,
    memory_consolidation_prompt: str,
    trace_logger,
    progress_sink,
    conversation_log: ConversationLog | None,
    on_pending_notice=None,
) -> TurnHooks:
    """收尾钩子（记忆保存 / 压缩 / 重要记忆候选 / 挂起提示），绑定到具体会话线。

    `on_pending_notice` 只有 CLI 传（它要就地打印"等待确认"提示）；不传时由
    `build_turn_hooks` 保持无提示行为。人格更新**不在这里**——已移到会话结束
    （`post_turn.update_persona_at_session_end`）。
    """
    return build_turn_hooks(
        memory=memory,
        important_memory_store=important_memory_store,
        utility_llm_client=utility_llm_client,
        memory_consolidation_prompt=memory_consolidation_prompt,
        trace_logger=trace_logger,
        progress_sink=progress_sink,
        memory_maintenance_enabled=app_config.memory.maintenance_enabled,
        on_pending_notice=on_pending_notice,
        conversation_log=conversation_log,
        compaction_max_tokens=app_config.agent.compaction_max_tokens,
    )
