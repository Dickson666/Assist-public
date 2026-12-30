"""配置真源：加载 `.env` / `config.json`，填充默认值，并构造 LLM 客户端。

职责：
- `load_env` 读 `.env`（只补缺失的环境变量，不覆盖已有环境变量）；
- `load_config` 把 `config.json` 摊成一组 `@dataclass` 配置对象（`AppConfig`），
  每个字段都带默认值，缺失的段/键退回默认而不是报错；
- `create_llm` 按 `role` 从配置里取 provider/model 并实例化具体 LLM 客户端；
- `expand_config_path` 统一展开配置里的路径（`~` 与 `$VAR`）。

关键设计不变量：
- **不得提交机器绝对路径**：路径字段一律支持 `~` / `$VAR` / `${VAR}`，因此
  Windows 与 macOS/Linux 共用一份 `config.json`（`AGENTS.md` 硬约束）；
- **只填默认值，不做严格类型校验**（`docs/config-reference.md` 的"当前限制"）：
  除少数枚举字段（`reasoning.*`）走 `_choice` 校验、布尔走 `coerce_config_bool`
  （**不套 `bool()`**，否则手写的 `"false"` 会被读成打开）、整数走
  `max(0, int(...))` 夹取外，其余字段按原值透传，写错了要到使用点才暴露；
- **`runtime.test_mode` 是隔离开关**：它不只是给 prompt 看的一个标记，还改变
  `memory.*` 的默认值（独立的重要记忆库、默认关闭记忆维护与人格更新），
  见 `load_config` 中 `runtime_test_mode` 的使用点；
- 受保护路径（`.env` / `config.json` 等）只是**默认值**，真正生效的守卫在
  `agent_tools` 的路径校验层，本文件只负责把它们读进来。

配置项逐条的语义、取值与建议范围见 `docs/config-reference.md`。
"""

import json
import os
import re
import shutil
import sys
from dataclasses import dataclass, field

from llm import BaseLLM, ChatGPTLLM, DeepSeekLLM, DeepSeekVisionLLM, NvidiaLLM

# 配置里的路径支持 `~` 与 `$VAR` / `${VAR}`（见 expand_config_path）：
# 这样同一份 config.json 能在 Windows 与 macOS/Linux 上直接用，不必按机器改代码。
# 两个分支的顺序不能换：`${VAR}` 必须排在 `$VAR` 前面，否则 `${HOME}` 会先被
# `$VAR` 分支匹配掉前两个字符。group(1) 对应 `${VAR}`，group(2) 对应 `$VAR`。
_ENV_VAR_PATTERN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}|\$([A-Za-z_][A-Za-z0-9_]*)")


def expand_config_path(value: str | None) -> str:
    """展开配置里的路径：`~`（用户目录）与 `$VAR` / `${VAR}`（环境变量）。

    未设置的环境变量保持原样（不静默变成空串）；空值原样返回。

    为什么"未设置的变量保持原样"而不是替换成空串：写成 `$HOME/data` 时，若把
    未设置的 `$HOME` 清空就得到 `/data` 这样的根路径——比报错危险得多（文件工具
    会把它当成合法路径）。保持原样会让它变成一个显眼的、指向工作区内的相对路径，
    在路径校验层以"越界/不存在"的形式失败。

    顺序也是刻意的：先替环境变量、再 `expanduser`，这样 `$MYHOME/...` 里的 `~`
    （由环境变量值带入）也能被展开；反过来则 `~` 展开出的路径不会再替变量。
    """
    text = str(value or "")
    if not text:
        return text
    # 替换回调同时拿到两个可选分组：命中 `${VAR}` 时用 group(1)，命中 `$VAR`
    # 时用 group(2)；两者都取不到（理论上不可达）则保持原样。
    expanded = _ENV_VAR_PATTERN.sub(
        lambda match: os.environ.get(match.group(1) or match.group(2), match.group(0)),
        text,
    )
    return os.path.expanduser(expanded)


def coerce_config_number(value: object, default, caster):
    """宽松数值转换（配置段容错）：None / 空串 / 非数字一律回落 default。

    与仓库"缺键取默认、坏值不致命"的解析风格一致；bool 会被 int() 吃成 0/1，
    属可接受的宽松行为。`caster` 传 int 或 float。
    """
    try:
        return caster(value)
    except (TypeError, ValueError):
        return default


def coerce_config_bool(value: object, default: bool) -> bool:
    """宽松布尔转换（配置段容错）：None / 无法识别一律回落 default。

    只认真正的 bool 与常见字符串写法（true/false、1/0、yes/no、on/off，大小写不敏感）。
    **刻意不套 `bool(value)`**：非空字符串恒真，会把显式写下的 "false" 读成"打开"——
    这是这类配置最典型的坑，而"关掉某个护栏"恰好是最不想被读反的方向。
    """
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        text = value.strip().lower()
        if text in {"true", "1", "yes", "on"}:
            return True
        if text in {"false", "0", "no", "off"}:
            return False
    return default


def _is_windows_store_stub(path: str) -> bool:
    """Windows 的 Microsoft Store 应用别名（python3.exe 等）不是真解释器。

    它跑起来就退出码 9009（"命令未找到"），必须识别出来换成真实解释器。

    为什么靠路径判断而不是试着运行一下：探测进程要起子进程、有超时与副作用，
    而 Store 别名的落点是固定的（`...\\WindowsApps\\python3.exe`），路径特征
    足够判定。先把 `/` 归一成 `\\` 是为了兼容用正斜杠写的路径。
    """
    return os.name == "nt" and "windowsapps" in str(path).replace("/", "\\").lower()


def _usable_python(candidate: str | None) -> str | None:
    """把一个候选（命令名或路径）解析成**本机可用**的解释器路径，否则 None。"""
    name = str(candidate or "").strip()
    if not name:
        return None
    # 命令名（`python3`）走 PATH 查找，显式路径则 `which` 返回 None、原样保留；
    # 因此这里必须再补一次 exists 判定，否则不存在的绝对路径会被误判为可用。
    path = shutil.which(name) or name
    if not os.path.exists(path):
        return None
    if _is_windows_store_stub(path):
        return None
    return os.path.abspath(path)


def resolve_python_command(config: "RuntimeConfig") -> str:
    """解析出本机可用的 Python 解释器（跨平台）。

    顺序：配置的 `runtime.python_command` → `python3` → `python` → 当前解释器
    （`sys.executable`，通常是虚拟环境里的那个）。Windows 上 `python3` 往往是
    Store 占位符、POSIX 上常常没有 `python`，直接回显配置值会让 agent 的工具
    全部失败（9009），因此这里必须做"可用性"校验。

    该结果会写进工具使用 prompt 的"运行环境"段（见根模块 `runtime_prompt.py:
    build_runtime_tool_use_prompt`），也是 `python_run` 归一化前导命令的依据。
    """
    # 逐候选探测、取第一个可用者；`sys.executable` 兜底——它由正在运行的解释器
    # 提供，必然存在，所以本函数的返回值不会是 None/空串。
    for candidate in (getattr(config, "python_command", None), "python3", "python"):
        usable = _usable_python(candidate)
        if usable:
            return usable
    return sys.executable


@dataclass
class ToolPolicyConfig:
    """工具权限策略四张名单；判定优先级见 `docs/config-reference.md`。

    优先级固定为 `auto_deny_tools > require_confirmation_tools >
    auto_allow_tools > auto_allow_permissions > 默认拒绝`：先拒绝、再确认、
    再按名放行、最后按权限级别放行。同一工具同时出现在多张名单里时，靠前的
    名单胜出（顺序在 `ToolPermissionPolicy` 中实现，本类只承载语义）。
    """

    auto_allow_permissions: list[str]
    auto_allow_tools: list[str]
    auto_deny_tools: list[str]
    require_confirmation_tools: list[str]


@dataclass
class AgentConfig:
    """单轮工具循环的预算与保护阈值。

    逐字段语义（默认值由来见 `docs/config-reference.md`）：
    - `max_tool_steps`：单轮最多几步工具循环，映射 `LoopConfig.max_steps`；
    - `max_same_tool_calls`：同工具同参数最多重复几次，映射 `RepeatGuard`；
    - `max_tool_result_chars`：单条工具观测进上下文前的字符上限（harness 统一截断）；
    - `continuation_tool_steps`：步数耗尽后经用户确认可额外继续的轮数；
    - `streaming_enabled`：LLM 流式增量事件开关（P1）。默认关闭 = 行为与从前
      逐字节一致；开启后 LoopEngine 走 `respond_streaming` 并外发 `llm_delta`
      事件（GUI 端 `assistant_delta` 的源头）。经构造参数链路注入引擎，刻意
      **不进 LoopConfig**（避免触碰 loop_config_from_dict 持久化契约）。
    """

    max_tool_steps: int
    max_same_tool_calls: int
    max_tool_result_chars: int
    continuation_tool_steps: int
    streaming_enabled: bool = False
    # 压缩触发预算（2026-10）：记录层"未被摘要替代的原文"估算 token 数达到它就该
    # 压一次（`post_turn._needs_compaction`）。0 = 用默认（256k）。与模型上下文
    # 窗口脱钩——实测 deepseek-v4-flash 上下文 1M，256k 偏保守；按需调大/调小。
    # 判定已与 `memory.maintenance_enabled` 解耦（test_mode 下也生效），否则工具
    # 往返进历史后上下文会无界增长。
    compaction_max_tokens: int = 0


@dataclass
class PromptConfig:
    """prompt 级预算（WP4.2）：映射为 PromptBudget.max_characters。"""

    # 单次请求组装出的 messages 总字符上限；裁剪只动动态 section，不碰
    # system/safety/全量 tool schema 三段静态前缀，因此不会击穿前缀缓存。
    max_prompt_characters: int = 0  # 0 = 不限制


@dataclass
class VerificationConfig:
    """工具执行后的验证回路（WP5）。"""

    enabled: bool
    # 需要参与验证的工具名白名单；未命中的工具一律视为通过。
    tool_names: list[str]
    max_retries: int

    def effective_max_retries(self) -> int:
        """未启用时额度为 0（等价于关闭），避免"配了额度却没有策略"。"""
        return max(0, self.max_retries) if self.enabled else 0


@dataclass
class SkillConfig:
    """Skill 的发现配置（`skills` 段）。

    `roots` 里的相对路径按当前工作目录解析，每个 Skill 位于 `<root>/<name>/SKILL.md`。

    【2026-09 下线】`max_selected_skills` / `disabled_skills` / `priority` 三个字段
    随技能选择机制一起删除（技能不再进 prompt，没有"选几个 / 禁用谁 / 谁优先"的
    语义）。`config.json` 里若仍留着这些键，`load_config` 会**忽略**它们——与
    `task.state_path` 等兼容字段同一处理方式，不报错也不生效。
    """

    roots: list[str]


@dataclass
class WorkspaceConfig:
    """文件工具的安全边界：工作区根、可读/可写根、受保护路径。

    三个受保护名单的分工（`docs/config-reference.md` 的 workspace 一节）：
    - `protected_paths`：**旧兼容字段**，只在没配 `protected_write_paths` 时
      作为写保护兜底（见 `load_config` 里的回退写法）；
    - `protected_read_paths`：禁止读取（默认 `.env`，避免 API key 进 prompt）；
    - `protected_write_paths`：禁止写入（默认 `.env` + `config.json`）。
    命中受保护路径时，即使该路径位于 allowed_read/write_roots 内也会被阻断。
    """

    root: str
    allowed_read_roots: list[str]
    allowed_write_roots: list[str]
    protected_paths: list[str]
    protected_read_paths: list[str]
    protected_write_paths: list[str]


@dataclass
class LoggingConfig:
    """四类落盘日志的开关与路径（trace / 完整对话 / cost / 会话记录）。

    `trace_path`、`conversation_path`、`cost_path` 是 JSONL；前三者由
    `enabled` 单独开关，关掉只是不写文件（进程内统计照旧）。
    """

    trace_enabled: bool
    trace_path: str
    conversation_enabled: bool
    conversation_path: str
    cost_enabled: bool
    cost_path: str
    progress_enabled: bool
    # 会话记录（harness.conversation）落盘目录：既是 agent 的会话内上下文来源，
    # 也是可被外部采集的对话日志。
    session_log_dir: str = "data/sessions"


@dataclass
class TaskConfig:
    """任务编排（M3 重写）配置：`/task`、`/run-file` 入口构建 TaskOrchestrator 用。"""

    state_path: str
    # 任务产物落盘目录（handoff / 产物引用）。
    artifacts_dir: str = "artifacts"
    # 宏观 Planner 计划校验失败后的修复轮上限（0 = 关闭修复轮）。
    planner_max_repair_rounds: int = 1
    # 单个任务内确定性验收不通过后的修复轮上限（透传 TaskSession；0 = 关闭）。
    max_repair_rounds: int = 2
    # 返工重派时"续跑修复 / 接力重派"的分流阈值（上下文超此字符数走接力）。
    resume_max_context_chars: int = 30000
    # 任务执行阶段命令类工具的超时秒数。链路已通：`chat.py` 的 /task 真实构造
    # 路径把它传给 `TaskOrchestrator` → `TaskSession` → `task_verify`；缺省 120.0
    # 与下游各层的默认值一致，因此不配置时行为不变。
    command_timeout_seconds: float = 120.0
    # `task` 工具的嵌套深度上限（模型可调入口的递归护栏）：1 = 主对话层可派发、
    # 任务会话（实践层）内部不可再派发；0 = 全层关闭该工具。默认 1 的前提是
    # 编排层"同一时刻只跑一次"（见 agent/task_service.py）——若调到 ≥2 让递归真可达，
    # 必须先放开那条不变量（并发/嵌套编排），否则内层编排会被 TaskBusyError 直接拒绝。
    max_depth: int = 1
    # 编排历史保留上限（多编排索引）：超过后按创建时间淘汰最旧（0 = 不限）。
    # 进度按编排分片存放，产物落在 `artifacts/<编排 id>/` 下，两者都随历史增长。
    max_orchestrations: int = 20
    # **工作区租约**：为 True 时，一次编排除了占用"进度索引"这个槽位，还会占用
    # `<workspace.root>/data/task_workspace.lock`，于是**同一个工作区**在同一时刻
    # 只允许一次编排——即使两次编排的 `state_path` 不同（账本不同、工作区相同：
    # 相对 `state_path` 按各进程 cwd 解析，或两份配置指向同一棵树）。
    # 为什么需要它：真正会被写坏的是工作区（源码树），而 `state_path` 只是账本；
    # 两次编排同时改同一批文件会让**双方的验收都失真**——别人的改动可能让本次
    # 验收侥幸通过（假绿，会被写进安全点并被 resume 复用），别人的半成品也可能让
    # 本次误判"验收条件不可满足"。默认 True；置 False 退回"只按 state_path 串行"，
    # 那时两棵树共享一个工作区是使用者的显式选择。
    workspace_lock: bool = True
    # **工作区外部改动检测**（C 类并发的反馈层）：为 True 时每个任务的执行窗口前后各取一次
    # git 快照，把窗口内出现、且不属于该任务声明产物的改动记进结果记录并告警。
    # 用途：编排与别的写者（主聊天循环 / 另一进程）同时改同一工作区时，失效是**静默**的
    # （别人的改动可能让本次验收侥幸通过 → 被写进可续跑的安全点）。本项只做**归因提示**、
    # 不阻断（git 无法说明是谁改的），非 git 工作区自动退化为不检测。
    # 默认 True；在超大仓库里嫌 git 调用有成本时可关掉。
    workspace_watch: bool = True
    # **计划编辑开关**：为 True 时，在任务被把控接受后允许模型对剩余计划进行增删改（依据任务简报生成的编辑操作），
    # 并据此继续调度。默认 False，保持与未启用时的行为一致。
    plan_editing: bool = False
    # **先调研再规划开关**（探索式编排）：为 True 时，准入拒绝但 Planner 附带
    # research_goal（"先做一轮调研就有可能让目标变得可规划"）的目标不再直接拒绝——
    # 编排器先派一个有界调研探针（verify 留空、不进计划、不落安全点），读回结论后
    # 带着结论重新规划一次；任何一步失败回落为原拒绝结果。默认 False：拒绝行为与
    # 未引入时完全一致（与 plan_editing 同口径的显式 opt-in）。
    research_then_replan: bool = False


@dataclass
class RuntimeConfig:
    """运行时模式。

    `test_mode` 是隔离开关：除标记当前处于测试（写进工具使用 prompt）外，还在
    `load_config` 里决定 `memory.*` 的默认值——重要记忆库换到独立的
    `data/test_important_memories.sqlite`，记忆维护与人格更新默认关闭，避免测试
    流程污染长期记忆、并省掉 utility LLM 的 token。入口侧另有两处配套：测试模式
    清空 `evolving_persona`、禁止 `/memory add|delete` 写入。
    """

    test_mode: bool
    python_command: str | None


@dataclass
class MemoryConfig:
    """重要记忆库路径与两个后台维护开关（默认值随 `runtime.test_mode` 变化）。"""

    important_memory_path: str
    maintenance_enabled: bool
    persona_update_enabled: bool


@dataclass
class NotesConfig:
    """备忘 / 清单工具（`note_add` / `note_list`）的独立存储配置。

    `path` 是**唯一**的存储位置（SQLite 单文件），经 `expand_config_path` 展开；
    工具 schema 不含任何路径参数，模型无法指定或探测存储位置。缺段 = 用默认
    路径；测试模式默认换到 `data/test_notes.sqlite`（与重要记忆库同一隔离策略，
    入口侧另有第二道强制切换）。
    """

    path: str = "data/notes.sqlite"


@dataclass(frozen=True)
class ModelOption:
    """一个可切换的主模型条目（GUI 模型选择器的候选项）。

    只描述"用哪家供应商的哪个模型"：`provider` 取值与顶层 `llm_provider` 相同
    （deepseek / chatgpt / nvidia，不区分大小写），`model` 直接透给对应客户端。
    入口不在这里——Visual/utility 等角色不参与切换（见 `models` 段注释）。
    """

    id: str
    provider: str
    model: str
    label: str = ""
    description: str = ""


@dataclass
class ModelsConfig:
    """GUI 可切换的主模型目录（`config.json` 的 `models` 段）。

    - `catalog` 为空 = 不提供切换能力：GUI 只展示一条**隐式条目**（由顶层
      `llm_provider` / `llm_model` 合成，id 为 `__config__`），行为与加该段之前
      完全一致（向后兼容，见 `model_switch.py::ModelSwitch`）；
    - `default` 指定目录里的默认项 id；缺省时取 catalog 第一条；目录为空时忽略；
    - 只影响 **primary 角色**（对话与工具决策）。utility / vision / mediator
      仍只读各自的配置段——后台任务刻意不随前台切换（省成本、稳行为）。
    """

    catalog: list[ModelOption] = field(default_factory=list)
    default: str | None = None


@dataclass
class MediatorConfig:
    """外层交互协调器（mediator）的开关与输入预算。

    **已废弃（2026-09）**：mediator 属早期产物，不再使用。下面三个开关在
    **配置解析层被强制置为 `False`**（见本文件 `load_config` 里的 mediator 段解析），
    因此 config.json 里写 `true` 也不生效——保留字段只为兼容旧配置文件，
    以及既有测试/调用方直接构造 `MediatorConfig` 的场景。

    字段含义（仅供阅读历史配置）：
    `enabled` 是总开关，`preprocess` / `postprocess` 分别控制输入端与输出端；
    三个都为真才会真正调用 mediator（判定见 `chat_mediator.py:mediator_preprocess_enabled`
    / `mediator_postprocess_enabled`——该模块 2026-11 起已搬到
    `旧版实现`）。未设置 provider/model 时回退到 utility 模型。
    `max_context_chars` 是**单个**上下文字段（persona、重要记忆、单条最近消息）
    的上限，不是总量，0 表示不裁剪。
    """

    enabled: bool = False
    preprocess: bool = False
    postprocess: bool = False
    provider: str | None = None
    model: str | None = None
    include_recent_messages: bool = True
    max_recent_messages: int = 6
    include_persona_context: bool = True
    include_important_memory_context: bool = True
    # 该开关把"普通 Agent 能力摘要"喂给 mediator，供其选择 execution_mode；
    # 摘要文本见 `chat_mediator.py:maybe_preprocess_message`（2026-11 起在
    # `旧版实现`）。2026-09 已清理掉其中对已下线的
    # "长任务编排器 task_orchestrator"的描述。
    include_agent_capability_summary: bool = True
    max_context_chars: int = 4000


@dataclass
class RetryConfig:
    """JSON 协议修复重试额度；当前只接入 JSON 修复，尚未接入网络超时重试。"""

    max_json_repair_retries: int


@dataclass
class ReasoningConfig:
    """推理模式与响应后处理（当前只对 DeepSeek 生效）。

    `mode` 控制 thinking 开关（`disabled` 是 Agent 默认，JSON 工具协议更稳）；
    `effort` 仅在 mode 非 disabled 且非空时随请求发送；`response_postprocess`
    决定是否额外剥掉混进 `content` 的 `<think>` 内联思考。
    """

    mode: str
    effort: str | None
    response_postprocess: str


@dataclass
class GitHubConfig:
    """`github_api` 工具的配置（2026-11）。

    token 双源：`.env` 的 `GITHUB_TOKEN` 优先，其次本段。注意 config.json
    受 git 跟踪，**token 建议放 .env**，本段仅作不便改环境变量时的兜底。
    """

    token: str = ""


@dataclass
class SearchConfig:
    """Web 搜索（`web_search`）的配置（`search` 段，2026-11-27 配置化）。

    这一段是"搜索只能用构造参数调"的配置化出口：provider 顺序、免 Key 兜底链的
    开关与组成、超时、结果缓存 TTL、按源限速间隔，全都在这里配。

    字段语义（None 与空列表**不等价**，这是本段最容易写错的地方）：

    - `providers=None` → 用 `agent_tools/web_search/routing.py::DEFAULT_KEYED_PROVIDERS`
      的内置顺序（`baidu_qianfan` → `doubao` → `tavily`）；写 `[]` 表示
      **一个带 Key 的主源都不要**（只剩免 Key 兜底链）。
      provider 名表与"国内源 / 全球源"的区域划分只有一份真源，在
      `agent_tools/web_search/routing.py` 里
      （`_KEYED_ENGINE_FACTORIES` / `_DOMESTIC_PROVIDERS`）；写错名字会在构造
      搜索链时抛 ValueError（带可选值清单）——不静默忽略，避免又出现"死键"。
    - `keyless_providers=None` → 用内置默认链（`bing` → `sogou` → `so360`）。
      **`bing_rss` 不在默认链里**：必应 RSS 的版权声明限定"个人非商业用途"，
      公开默认不该依赖它；要用的部署在本字段里显式写上 `"bing_rss"` 即可
      （见 README「第三方条款」）。
    - `keyless_enabled=False` 时整条免 Key 兜底链都不挂；此时若也没有任何带 Key
      主源可用，`web_search` 会抛一条可读错误（提示去 README 配 key）。
    - `timeout_seconds` 是模型**没有显式传** `timeout` 时的默认值（模型传了
      就按它的，仍夹在 1–30 秒）。
    - `cache_ttl_seconds` / `throttle_seconds` 对应路由层的成功结果缓存与按源
      最小请求间隔；0 表示关闭（缓存 0 秒 = 不缓存，限速 0 = 不限速）。
    """

    providers: list[str] | None = None
    keyless_enabled: bool = True
    keyless_providers: list[str] | None = None
    timeout_seconds: int = 10
    cache_ttl_seconds: float = 300.0
    throttle_seconds: float = 1.0


@dataclass
class VisionConfig:
    """视觉工具 `image_view` 的开关与限额（供应商/模型/张数/字节/格式/Files API）。"""

    enabled: bool
    provider: str
    model: str
    max_images: int
    max_image_bytes: int
    allowed_formats: list[str]
    use_files_api: bool


@dataclass
class VoiceConfig:
    """语音输入/输出集成（`voice` 段）的开关与子进程对接参数。

    集成形态（v1，CLI 入口 `/voice` 语音会话循环，见 `voice_host.py`）：
    - 语音输入：常驻子进程跑 voice-input 的 PTT 工具（`voice.bat ptt`），按行
      解析其 stdout 行协议（行前缀契约见 `voice/voice-input/INTEGRATION.md`）；
    - 语音输出：常驻子进程跑 voice-output 的 TTS CLI 交互模式
      （`interactive --play`），握手/回执/退出契约见
      `voice/voice-output/docs/host-integration.md`。
    两侧的 torch 系依赖都在 voice/ 自己的环境里，主路径只用标准库子进程对接。

    路径字段支持 `~` / `$VAR`（`expand_config_path`）；相对路径按启动目录解析。
    缺段 / `enabled=false` 时语音功能整体关闭，其余配置不受影响。
    """

    enabled: bool = False
    # ASR 一键启动器（voice.bat；相对路径解析出的目录同时作为子进程 cwd）。
    asr_launcher: str = "voice/voice-input/voice.bat"
    # 可选：ASR 直接使用的解释器（依赖并入 voice-output/.venv 的部署形态）。
    # 为空 = 走 asr_launcher（voice.bat 独立 PYTHONPATH 形态）；非空 = 用该
    # 解释器直启 ptt/kws 脚本（cwd=启动器所在目录），绕开 voice.bat——
    # 其 PYTHONPATH 会把旧 CPU torch 遮蔽进 venv 进程。
    asr_python: str = ""
    # 会话模式：ptt（按键说话）| kws（关键词唤醒）；v1 只消费 ptt。
    asr_mode: str = "ptt"
    asr_ptt_key: str = "f9"
    # TTS 常驻子进程：解释器 / 服务配置 / 握手与单次合成的超时（秒）。
    # 超时依据：host-integration.md §2 建议合成超时 >=180s（冷加载波动大）。
    tts_python: str = "voice/voice-output/.venv/Scripts/python.exe"
    tts_config: str = "voice/voice-output/config/service-kokoro.json"
    tts_startup_timeout_s: int = 180
    tts_synth_timeout_s: int = 180


@dataclass
class ModeConfig:
    """单个 agent 模式的定义（`agent_modes.modes` 的值）。

    双模式切换机制的配置面（设计见 `AGENTS.md`）。除
    `builder_mode` 外全部字段可选：**缺省 = 继承全局对应段**，因此
    `"default": {}` 这样的空定义就等价于现状行为。

    字段分组：
    - 提示词：`system_prompt_path` / `tool_use_prompt_path` 为空时回退到
      `prompt/system.prompt` / `prompt/tool_use.prompt`；相对路径按仓库根解析
      （见 `agent_modes._resolve_template_path`），`~` / `$VAR` 已在本文件展开；
    - 边界：`boundary_text` 是**追加**到人格安全边界之后的模式级硬性边界
      （经 persona 端口注入才会真正进 prompt，见计划文档 §3.1）；
    - 风格：`style_text` 是**追加**进该模式人格段正文（`full_persona`）之后的
      说话风格约定（语气 / 长度 / 称呼等个性化）。与 `boundary_text` 同走
      persona 端口注入（见 `agent_modes.ModePersona`）；它是静态内容，随该模式
      的前缀快照在会话开始时固化，改后新会话生效；
    - 工具：`tool_names` 为空 = 全量注册表；非空必须是注册表子集（子集校验在
      `agent_modes.build_mode_tool_specs`，注册表在 config.py 里不可见）；
    - 组装：`builder_mode` 是 `PromptBuildInput.mode` 的取值，合法值 `tool_call` /
      `voice`（白名单见下方 `_AGENT_MODE_BUILDER_MODES`；新段序落地时随 builder
      分支一起扩充）；
    - 循环/权限/预算覆盖：`None` = 继承全局；`tool_policy` 是**整段替换**，
      不做名单合并。
    """

    system_prompt_path: str = ""
    tool_use_prompt_path: str = ""
    persona_path: str = ""
    boundary_text: str = ""
    style_text: str = ""
    tool_names: list[str] = field(default_factory=list)
    builder_mode: str = "tool_call"
    max_tool_steps: int | None = None
    max_same_tool_calls: int | None = None
    max_tool_result_chars: int | None = None
    continuation_tool_steps: int | None = None
    tool_policy: ToolPolicyConfig | None = None
    max_prompt_characters: int | None = None


@dataclass
class AgentModesConfig:
    """模式集合（`agent_modes` 段的解析结果）。

    缺段 = 只有 `default` 一个模式、空定义（行为与引入本段之前逐字节一致）；
    `default_mode` 必须指向 `modes` 里已定义的模式，否则启动即报错。
    """

    default_mode: str = "default"
    # dict 保持插入序（CLI /mode 列表、预览工具按此序展示）。
    modes: dict[str, ModeConfig] = field(
        default_factory=lambda: {"default": ModeConfig()}
    )


# `builder_mode` 的合法取值集合：与 prompt/builder.py 里 `_build_sections` 实际
# 支持的分派键一致。`full` 只服务预览工具 / 测试，不是生产模式取值。
# `voice` 不是占位分支（2026-09 落地）：它复用 tool_call 骨架但**不注入技能段**
# （prompt/builder.py::_build_voice_sections）；进一步差异化待规格。
_AGENT_MODE_BUILDER_MODES = {"tool_call", "voice"}


def _load_models(raw: dict) -> ModelsConfig:
    """解析 `models` 段（GUI 可切换的主模型目录）。

    校验从紧：id 为空 / 重复、provider 不在已知集合、`default` 指向目录外，
    一律抛 ValueError——这些错写一个切换器就点不动，启动时暴露比运行时好。
    目录整体为空是**合法**的（不提供切换能力，GUI 只展示一条隐式条目）。
    """
    entries: list[ModelOption] = []
    seen: set[str] = set()
    raw_items = raw.get("catalog", []) or []
    if not isinstance(raw_items, list):
        raise ValueError("models.catalog 必须是数组。")
    for item in raw_items:
        if not isinstance(item, dict):
            raise ValueError("models.catalog 的每个条目必须是对象。")
        entry_id = str(item.get("id") or "").strip()
        if not entry_id:
            raise ValueError("models.catalog 条目缺少 id。")
        if entry_id in seen:
            raise ValueError(f"models.catalog 的 id 重复：{entry_id}")
        seen.add(entry_id)
        provider = str(item.get("provider") or "").strip().lower()
        if provider not in _KNOWN_LLM_PROVIDERS:
            allowed = ", ".join(sorted(_KNOWN_LLM_PROVIDERS))
            raise ValueError(
                f"models.catalog 条目 {entry_id} 的 provider 必须是：{allowed}"
            )
        entries.append(
            ModelOption(
                id=entry_id,
                provider=provider,
                model=str(item.get("model") or "").strip(),
                label=str(item.get("label") or "").strip() or entry_id,
                description=str(item.get("description") or "").strip(),
            )
        )
    default = raw.get("default")
    if default is not None:
        default = str(default).strip()
        if default not in seen:
            raise ValueError(f"models.default 指向目录中不存在的条目：{default}")
    return ModelsConfig(catalog=entries, default=default)


def _load_tool_policy(raw: dict) -> ToolPolicyConfig:
    """解析一张工具权限名单（全局 `tool_policy` 段与模式覆盖共用同一套取法）。"""
    return ToolPolicyConfig(
        # 只读默认放行是"能跑又不危险"的最小起点；其余三类默认空名单。
        auto_allow_permissions=raw.get("auto_allow_permissions", ["read_only"]),
        auto_allow_tools=raw.get("auto_allow_tools", []),
        auto_deny_tools=raw.get("auto_deny_tools", []),
        require_confirmation_tools=raw.get("require_confirmation_tools", []),
    )


def _optional_name_list(value: object, field_name: str) -> list[str] | None:
    """解析搜索 provider 名单：**缺省保留 None**，空数组保持空（两者语义不同）。

    - 键缺失 / JSON `null` → `None` = "用内置默认顺序"（默认 provider 表在
      `agent_tools/web_search/routing.py`，这里刻意不复刻一份，避免两处漂移）；
    - 写了 `[]` → 空列表 = "一个都不要"（例如只用免 Key 链）。
    """
    if value is None:
        return None
    if not isinstance(value, (list, tuple)):
        raise ValueError(
            f"{field_name} 必须是数组（写 null 或不写 = 用内置默认顺序），"
            f"收到：{type(value).__name__}"
        )
    return [str(item).strip().lower() for item in value if str(item).strip()]


def _load_search(raw: dict) -> SearchConfig:
    """解析 `search` 段；缺段等价于全默认（内置 provider 顺序 + 免 Key 兜底链开）。

    数值字段夹到非负（0 = 关闭缓存 / 不限速），超时夹在 1–30 秒（工具侧另有同
    口径的上限，两处都是"不设上限会让一次慢响应拖住整个循环"）。
    """
    if not isinstance(raw, dict):
        raise ValueError(f"search 段必须是对象，收到：{type(raw).__name__}")
    return SearchConfig(
        providers=_optional_name_list(raw.get("providers"), "search.providers"),
        keyless_enabled=coerce_config_bool(raw.get("keyless_enabled"), True),
        keyless_providers=_optional_name_list(
            raw.get("keyless_providers"), "search.keyless_providers"
        ),
        timeout_seconds=min(30, max(1, int(raw.get("timeout_seconds", 10) or 10))),
        cache_ttl_seconds=max(0.0, float(raw.get("cache_ttl_seconds", 300.0) or 0)),
        throttle_seconds=max(0.0, float(raw.get("throttle_seconds", 1.0) or 0)),
    )


def _optional_int_override(raw: dict, key: str) -> int | None:
    """解析模式级整数覆盖项：键缺失 / JSON null = 继承（None），否则夹到非负。"""
    if key not in raw or raw[key] is None:
        return None
    return max(0, int(raw[key] or 0))


def _load_agent_modes(raw: dict) -> AgentModesConfig:
    """解析 `agent_modes` 段（缺失或空段 = 只有 default 一个空定义模式）。"""
    modes_raw = raw.get("modes", {})
    modes: dict[str, ModeConfig] = {}
    for name, mode_raw in modes_raw.items():
        mode_name = str(name)
        mode_raw = mode_raw if isinstance(mode_raw, dict) else {}
        modes[mode_name] = ModeConfig(
            system_prompt_path=expand_config_path(mode_raw.get("system_prompt_path", "")),
            tool_use_prompt_path=expand_config_path(
                mode_raw.get("tool_use_prompt_path", "")
            ),
            persona_path=expand_config_path(mode_raw.get("persona_path", "")),
            boundary_text=str(mode_raw.get("boundary_text", "") or ""),
            style_text=str(mode_raw.get("style_text", "") or ""),
            tool_names=[
                str(tool_name) for tool_name in mode_raw.get("tool_names", [])
            ],
            builder_mode=_choice(
                mode_raw.get("builder_mode", "tool_call"),
                _AGENT_MODE_BUILDER_MODES,
                f"agent_modes.modes.{mode_name}.builder_mode",
            ),
            max_tool_steps=_optional_int_override(mode_raw, "max_tool_steps"),
            max_same_tool_calls=_optional_int_override(mode_raw, "max_same_tool_calls"),
            max_tool_result_chars=_optional_int_override(mode_raw, "max_tool_result_chars"),
            continuation_tool_steps=_optional_int_override(
                mode_raw, "continuation_tool_steps"
            ),
            tool_policy=(
                _load_tool_policy(mode_raw["tool_policy"])
                if isinstance(mode_raw.get("tool_policy"), dict)
                else None
            ),
            max_prompt_characters=_optional_int_override(
                mode_raw, "max_prompt_characters"
            ),
        )
    if not modes:
        modes = {"default": ModeConfig()}
    default_mode = str(raw.get("default_mode", "default")).strip()
    if default_mode not in modes:
        known = ", ".join(sorted(modes))
        raise ValueError(
            f"agent_modes.default_mode 必须是 modes 里已定义的模式之一：{known}"
        )
    return AgentModesConfig(default_mode=default_mode, modes=modes)


@dataclass
class AppConfig:
    """全量配置的聚合根；每个子段对应 `config.json` 里的一个顶层键。"""

    llm_provider: str
    llm_model: str
    utility_llm_provider: str
    utility_llm_model: str
    tool_policy: ToolPolicyConfig
    agent: AgentConfig
    prompt: PromptConfig
    verification: VerificationConfig
    skills: SkillConfig
    workspace: WorkspaceConfig
    logging: LoggingConfig
    task: TaskConfig
    runtime: RuntimeConfig
    memory: MemoryConfig
    mediator: MediatorConfig
    retry: RetryConfig
    reasoning: ReasoningConfig
    vision: VisionConfig
    # 有默认值：直接构造 AppConfig 的调用方（旧测试等）不写该字段也不破坏。
    agent_modes: AgentModesConfig = field(default_factory=AgentModesConfig)
    voice: VoiceConfig = field(default_factory=VoiceConfig)
    notes: NotesConfig = field(default_factory=NotesConfig)
    models: ModelsConfig = field(default_factory=ModelsConfig)
    github: GitHubConfig = field(default_factory=GitHubConfig)
    # `search` 段：Web 搜索的 provider 顺序 / 免 Key 链 / 缓存 / 限速。
    # 全字段有默认值 ⇒ 缺段等价于"内置默认链"（`bing_rss` 不在其中）。
    search: SearchConfig = field(default_factory=SearchConfig)
    # 本次实际读到的配置文件路径（`load_config` 填，见 `resolve_config_path`）。
    # 缺省空串：直接构造 AppConfig 的调用方不写它也不破坏；入口只拿它做提示文案。
    config_path: str = ""


def load_env(path: str = ".env") -> None:
    """把 `.env` 里的键值灌进 `os.environ`（缺失才补，已存在的不覆盖）。

    规则（刻意保持极简，不引第三方 dotenv 库）：
    - 跳过空行与 `#` 开头的注释行、不含 `=` 的行；
    - 以**第一个** `=` 切分，因此值里可以有 `=`；
    - 值两端去空白，并去掉两端的引号字符（`strip("'\"")`，不校验是否成对）；
    - `key not in os.environ` 的判定意味着**真实环境变量优先于 `.env`**，
      便于临时用 shell 变量覆盖配置而不改文件。

    `.env` 同时是受保护路径（`workspace.protected_*`）：本函数只读它，Agent 的
    文件工具不允许改写它。
    """
    if not os.path.exists(path):
        return

    with open(path, "r", encoding="utf-8") as env_file:
        for line in env_file:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue

            key, value = line.split("=", 1)
            key = key.strip()
            value = value.strip().strip("'\"")
            if key and key not in os.environ:
                os.environ[key] = value


# 默认配置文件与公开模板的文件名：`config.json` 是本机工作配置（已 gitignore，
# 不进库），`config.example.json` 是受跟踪的公开默认模板（见 `resolve_config_path`）。
DEFAULT_CONFIG_FILENAME = "config.json"
EXAMPLE_CONFIG_FILENAME = "config.example.json"


class ConfigFileNotFoundError(FileNotFoundError):
    """`config.json` 与 `config.example.json` 都不存在（带可读的行动指引）。"""


def resolve_config_path(path: str = DEFAULT_CONFIG_FILENAME) -> str:
    """返回**实际要读**的配置文件路径：`path` 缺失时回退到同目录的公开模板。

    规则（新克隆的仓库只有 `config.example.json`，没有 `config.json`）：
    - `path` 存在 → 用它（本机改了配置就用本机的，模板不参与）；
    - 否则同目录的 `config.example.json` 存在 → 用它（陌生人 `git clone` 后
      不必先复制文件就能跑起来）；
    - 两者都不存在 → 抛 `ConfigFileNotFoundError`，文案直接写"复制模板"这一步，
      而不是让调用方看到一条裸的 `FileNotFoundError: config.json`。

    显式传入的路径同样适用这条回退链（测试里指向临时目录、目录里不放模板时，
    仍然按原语义得到"文件不存在"的错误）。
    """
    if os.path.isfile(path):
        return path
    parent = os.path.dirname(path) or "."
    example = os.path.join(parent, EXAMPLE_CONFIG_FILENAME)
    if os.path.isfile(example):
        return example
    raise ConfigFileNotFoundError(
        f"找不到配置文件：{path}（也没有模板 {example}）。"
        f"请把仓库里的 {EXAMPLE_CONFIG_FILENAME} 复制为 {DEFAULT_CONFIG_FILENAME} "
        f"后再按本机情况修改；"
        "运行 `python tools/preflight.py` 可以检查配置与凭据是否就绪。"
    )


def load_config(path: str = DEFAULT_CONFIG_FILENAME) -> AppConfig:
    """读取 `config.json` 并构造 `AppConfig`（缺失段/键一律退回默认值）。

    路径回退见 `resolve_config_path`：`config.json` 缺失时读同目录的
    `config.example.json`；两个都缺则抛 `ConfigFileNotFoundError`。

    结构约定：
    - `llm_provider` / `llm_model` 是**必填**，用 `data[...]` 直接取，缺失即
      KeyError 快速失败——其余字段都有默认值，唯独这两个没有合理的兜底；
    - 其余段先 `data.get("<段>", {})` 取成 dict，再用 `段.get("<键>", 默认)`
      逐字段填默认，因此空的 `config.json` 段与不写该段等价；
    - 路径类字段统一过 `expand_config_path`（`~` / `$VAR`），名单类字段逐项展开；
    - 数值字段用 `max(0, int(...))` / `max(1, int(...))` 夹取，布尔统一走
      `coerce_config_bool`（识别 true/false、1/0、yes/no、on/off，写错的回落默认，
      **刻意不用 `bool()`**——见该函数 docstring），这是本文件唯一的"校验"，
      非法值不会报错而是被夹到边界；
    - 枚举字段（`reasoning.mode` / `.effort` / `.response_postprocess`）交给
      `_choice` / `_optional_choice` 严格校验并抛 ValueError：写错推理模式会让
      请求静默变形，宁可启动即失败。

    `runtime_test_mode` 是测试模式的隔离点，见 `RuntimeConfig` 的 docstring。
    """
    resolved_path = resolve_config_path(path)
    with open(resolved_path, "r", encoding="utf-8") as config_file:
        data = json.load(config_file)
    # 逐段取 dict；不存在的段等价于空 dict（全用默认值）。
    tool_policy = data.get("tool_policy", {})
    agent = data.get("agent", {})
    # 验证回路嵌在 agent 段内（`agent.verification`），故从 agent 里再取一层。
    agent_verification = agent.get("verification", {})
    prompt = data.get("prompt", {})
    skills = data.get("skills", {})
    workspace = data.get("workspace", {})
    logging = data.get("logging", {})
    task = data.get("task", {})
    runtime = data.get("runtime", {})
    # 先取出来，因为 memory 段的默认值要用它做分支。
    # 用 coerce_config_bool 而不是 bool()：非空字符串恒真，配置里手写成
    # `"test_mode": "false"` 会被读成 True，整条隔离语义（记忆库 / 会话 id `-test`
    # / 后台维护）反向生效——详见 coerce_config_bool 的 docstring。
    runtime_test_mode = coerce_config_bool(runtime.get("test_mode"), False)
    memory = data.get("memory", {})
    mediator = data.get("mediator", {})
    retry = data.get("retry", {})
    reasoning = data.get("reasoning", {})
    vision = data.get("vision", {})
    github = data.get("github", {})
    search = data.get("search", {})
    agent_modes = data.get("agent_modes", {})
    voice = data.get("voice", {})
    notes = data.get("notes", {})
    models = data.get("models", {})

    return AppConfig(
        # 必填两项：缺失直接 KeyError（见 docstring）。
        llm_provider=data["llm_provider"],
        llm_model=data["llm_model"],
        # 后台（utility）模型默认回退到主模型，保证不配也能跑。
        utility_llm_provider=data.get("utility_llm_provider", data["llm_provider"]),
        utility_llm_model=data.get("utility_llm_model", data["llm_model"]),
        tool_policy=_load_tool_policy(tool_policy),
        agent=AgentConfig(
            max_tool_steps=agent.get("max_tool_steps", 10),
            max_same_tool_calls=agent.get("max_same_tool_calls", 1),
            max_tool_result_chars=agent.get("max_tool_result_chars", 4000),
            continuation_tool_steps=agent.get("continuation_tool_steps", 2),
            # 夹取到非负：0 = 关闭 tail 压缩，负数没有意义，会被策略层当异常值。
            # 流式增量开关（P1）：默认关闭 = 行为与从前完全一致。
            streaming_enabled=coerce_config_bool(
                agent.get("streaming_enabled"), False
            ),
            # 压缩触发预算：0 = 用翻译层默认（256k），见 AgentConfig 字段注释。
            compaction_max_tokens=max(
                0,
                int(agent.get("compaction_max_tokens", 0) or 0),
            ),
        ),
        prompt=PromptConfig(
            max_prompt_characters=max(
                0,
                int(prompt.get("max_prompt_characters", 0) or 0),
            ),
        ),
        verification=VerificationConfig(
            enabled=coerce_config_bool(agent_verification.get("enabled"), False),
            # 逐项 str()：配置里写数字也不会让比较失效。
            tool_names=[
                str(name)
                for name in agent_verification.get("tool_names", ["python_run"])
            ],
            max_retries=max(
                0,
                int(agent_verification.get("max_retries", 1) or 0),
            ),
        ),
        skills=SkillConfig(
            # roots 是路径，逐项展开 `~` / `$VAR`（其余名单是名字，不展开）。
            # max_selected_skills / disabled_skills / priority 已随技能选择下线，
            # 这里刻意不再读取：config.json 里残留的旧键被忽略。
            roots=[expand_config_path(root) for root in skills.get("roots", ["skills"])],
        ),
        workspace=WorkspaceConfig(
            root=expand_config_path(workspace.get("root", ".")),
            allowed_read_roots=[
                expand_config_path(root)
                for root in workspace.get("allowed_read_roots", ["."])
            ],
            allowed_write_roots=[
                expand_config_path(root)
                for root in workspace.get("allowed_write_roots", ["."])
            ],
            # 旧兼容字段：仅在没有 protected_write_paths 时被用作写保护。
            protected_paths=[
                expand_config_path(path)
                for path in workspace.get("protected_paths", [".env", "config.json"])
            ],
            # 读保护默认只挡 `.env`：config.json 需要能被 Agent 读到才好排查配置。
            protected_read_paths=[
                expand_config_path(path)
                for path in workspace.get("protected_read_paths", [".env"])
            ],
            # 回退链：protected_write_paths → protected_paths → 默认 [.env, config.json]。
            # 内层 get 的默认值刻意写成 protected_paths 的结果，使旧配置继续生效。
            protected_write_paths=[
                expand_config_path(path)
                for path in workspace.get(
                    "protected_write_paths",
                    workspace.get("protected_paths", [".env", "config.json"]),
                )
            ],
        ),
        logging=LoggingConfig(
            trace_enabled=logging.get("trace_enabled", True),
            # 四个路径都过 expand_config_path：跨平台共用配置的关键。
            trace_path=expand_config_path(
                logging.get("trace_path", "logs/agent_traces.jsonl")
            ),
            conversation_enabled=logging.get("conversation_enabled", True),
            conversation_path=expand_config_path(
                logging.get("conversation_path", "logs/llm_conversations.jsonl")
            ),
            cost_enabled=logging.get("cost_enabled", True),
            cost_path=expand_config_path(logging.get("cost_path", "logs/costs.jsonl")),
            progress_enabled=logging.get("progress_enabled", True),
            session_log_dir=expand_config_path(
                logging.get("session_log_dir", "data/sessions")
            ),
        ),
        task=TaskConfig(
            state_path=expand_config_path(task.get("state_path", "data/task_state.json")),
            artifacts_dir=expand_config_path(task.get("artifacts_dir", "artifacts")),
            # 数值字段宽松转换：缺键取默认，非法值回落默认并忽略。
            planner_max_repair_rounds=coerce_config_number(
                task.get("planner_max_repair_rounds"), 1, int
            ),
            max_repair_rounds=coerce_config_number(task.get("max_repair_rounds"), 2, int),
            resume_max_context_chars=coerce_config_number(
                task.get("resume_max_context_chars"), 30000, int
            ),
            command_timeout_seconds=coerce_config_number(
                task.get("command_timeout_seconds"), 120.0, float
            ),
            max_depth=coerce_config_number(task.get("max_depth"), 1, int),
            max_orchestrations=coerce_config_number(
                task.get("max_orchestrations"), 20, int
            ),
            workspace_lock=coerce_config_bool(task.get("workspace_lock"), True),
            workspace_watch=coerce_config_bool(task.get("workspace_watch"), True),
            plan_editing=coerce_config_bool(task.get("plan_editing"), False),
            research_then_replan=coerce_config_bool(
                task.get("research_then_replan"), False
            ),
        ),
        runtime=RuntimeConfig(
            test_mode=runtime_test_mode,
            # 刻意不做 expand：它是命令名或解释器路径，展开交给 resolve_python_command
            # 的可用性探测（那里才需要 `~` 展开与 PATH 查找）。
            python_command=runtime.get("python_command"),
        ),
        memory=MemoryConfig(
            # 测试模式默认换库：避免回归测试往长期重要记忆里写脏数据。
            important_memory_path=expand_config_path(
                memory.get(
                    "important_memory_path",
                    "data/test_important_memories.sqlite"
                    if runtime_test_mode
                    else "data/important_memories.sqlite",
                )
            ),
            # 测试模式默认关掉两个后台整理：省 token，也避免人格/记忆被测试污染。
            maintenance_enabled=memory.get(
                "maintenance_enabled",
                not runtime_test_mode,
            ),
            persona_update_enabled=memory.get(
                "persona_update_enabled",
                not runtime_test_mode,
            ),
        ),
        notes=NotesConfig(
            # 测试模式默认换库（第一道隔离）：避免回归测试往真实备忘里写脏数据；
            # 入口侧还有第二道强制切换（与重要记忆库同策略）。
            path=expand_config_path(
                notes.get(
                    "path",
                    "data/test_notes.sqlite"
                    if runtime_test_mode
                    else "data/notes.sqlite",
                )
            ),
        ),
        mediator=MediatorConfig(
            # mediator 已废弃（2026-09）：三个开关**硬编码 False**，不读配置，
            # 因此 config.json 里写 true 也不生效（只留下面的输入预算字段供阅读
            # 历史配置）。想重新启用请先评估并显式改回这里，而不是改配置文件。
            enabled=False,
            preprocess=False,
            postprocess=False,
            provider=mediator.get("provider"),
            model=mediator.get("model"),
            include_recent_messages=mediator.get("include_recent_messages", True),
            # 夹取到非负：0 表示不给最近对话（与 include_recent_messages=false 的区别
            # 是后者直接短路、连切片都不做）。
            max_recent_messages=max(
                0,
                int(mediator.get("max_recent_messages", 6)),
            ),
            include_persona_context=mediator.get("include_persona_context", True),
            include_important_memory_context=mediator.get(
                "include_important_memory_context",
                True,
            ),
            include_agent_capability_summary=mediator.get(
                "include_agent_capability_summary",
                True,
            ),
            max_context_chars=max(
                0,
                int(mediator.get("max_context_chars", 4000)),
            ),
        ),
        retry=RetryConfig(
            max_json_repair_retries=max(
                0,
                int(retry.get("max_json_repair_retries", 1)),
            ),
        ),
        reasoning=ReasoningConfig(
            # 三个枚举字段是本文件里唯一做严格校验的地方：写错会让请求静默变形
            # （例如 thinking 开关失效、内联思考进 JSON 解析），宁可启动即报错。
            mode=_choice(
                reasoning.get("mode", "disabled"),
                {"provider_default", "enabled", "disabled"},
                "reasoning.mode",
            ),
            effort=_optional_choice(
                reasoning.get("effort"),
                {"low", "high", "max"},
                "reasoning.effort",
            ),
            response_postprocess=_choice(
                reasoning.get("response_postprocess", "strip_inline_thinking"),
                {"content_only", "strip_inline_thinking"},
                "reasoning.response_postprocess",
            ),
        ),
        vision=VisionConfig(
            enabled=coerce_config_bool(vision.get("enabled"), True),
            provider=str(vision.get("provider", "deepseek")),
            model=str(
                vision.get(
                    "model",
                    "deepseek-v4-flash-vision-exp",
                )
            ),
            # 至少 1 张（0 张等于关闭功能，应改 enabled）；字节上限夹到非负。
            max_images=max(1, int(vision.get("max_images", 1))),
            max_image_bytes=max(
                0,
                int(vision.get("max_image_bytes", 32 * 1024 * 1024)),
            ),
            # 格式统一小写，避免配置写 "PNG" 时匹配不上白名单。
            allowed_formats=[
                str(item).lower()
                for item in vision.get(
                    "allowed_formats",
                    ["jpg", "jpeg", "png", "gif", "webp"],
                )
            ],
            use_files_api=coerce_config_bool(vision.get("use_files_api"), False),
        ),
        agent_modes=_load_agent_modes(agent_modes),
        models=_load_models(models),
        github=GitHubConfig(token=str(github.get("token", ""))),
        search=_load_search(search),
        # 实际读到的文件（可能是回退到的模板）：入口用它给出可读提示，
        # 例如「用的是 config.example.json，建议复制为 config.json」。
        config_path=resolved_path,
        voice=VoiceConfig(
            enabled=coerce_config_bool(voice.get("enabled"), False),
            asr_launcher=expand_config_path(
                voice.get("asr_launcher", "voice/voice-input/voice.bat")
            ),
            asr_python=expand_config_path(voice.get("asr_python", "")),
            # 枚举校验：写错模式在启动时报错，而不是到 /voice 才发现。
            asr_mode=_choice(
                voice.get("asr_mode", "ptt"),
                {"ptt", "kws"},
                "voice.asr_mode",
            ),
            asr_ptt_key=str(voice.get("asr_ptt_key", "f9")),
            tts_python=expand_config_path(
                voice.get(
                    "tts_python",
                    "voice/voice-output/.venv/Scripts/python.exe",
                )
            ),
            tts_config=expand_config_path(
                voice.get(
                    "tts_config",
                    "voice/voice-output/config/service-kokoro.json",
                )
            ),
            # 两个超时至少 1s：0/负数没有意义（握手/合成都需要真实等待）。
            tts_startup_timeout_s=max(
                1, int(voice.get("tts_startup_timeout_s", 180) or 0)
            ),
            tts_synth_timeout_s=max(
                1, int(voice.get("tts_synth_timeout_s", 180) or 0)
            ),
        ),
    )


# 已知 LLM 供应商（小写）：`models` 段校验与 create_llm 分发共用同一份真源，
# 新增供应商时只改这一处 + create_llm 的分发分支。
_KNOWN_LLM_PROVIDERS = {"deepseek", "chatgpt", "nvidia"}

# provider → 该 provider 需要的 API key 环境变量名。名字必须与 `llm/*.py` 里
# `os.getenv(...)` 读的完全一致（新增 provider 时两处一起改）。
_PROVIDER_API_KEY_ENVS = {
    "deepseek": "DEEPSEEK_API_KEY",
    "chatgpt": "OPENAI_API_KEY",
    "nvidia": "NVIDIA_API_KEY",
}


def provider_api_key_env(provider: str) -> str | None:
    """provider 需要的 API key 环境变量名；未知 provider 返回 None。

    未知 provider 刻意不抛错：那是 `create_llm` 的职责（它的报错更准确）。
    """
    return _PROVIDER_API_KEY_ENVS.get(str(provider or "").strip().lower())


def missing_credentials(config: AppConfig) -> list[str]:
    """列出当前环境里**缺失**的 API key 环境变量名（去重、按出现顺序）。

    判定范围是入口真正会用到的两个角色：`primary` 与 `utility`。空字符串与
    纯空白算缺失（`.env` 里写了 `DEEPSEEK_API_KEY=` 也算没配）。

    为什么要它：客户端把 key 为空当作"到请求时才报错"（`llm/deepseek.py`），
    于是陌生人不配 key 启动 `chat.py` 会先跑起来、在第一次真实请求时才炸出
    堆栈。入口在起步时查一次，就能给出"缺哪个环境变量、怎么补"的可读提示。
    """
    missing: list[str] = []
    for provider in (config.llm_provider, config.utility_llm_provider):
        env_name = provider_api_key_env(provider)
        if env_name is None or env_name in missing:
            continue
        if not str(os.environ.get(env_name, "")).strip():
            missing.append(env_name)
    return missing


def credential_hint(config: AppConfig, missing: list[str]) -> str:
    """把 `missing_credentials` 的结果写成给陌生人看的行动指引（多行文本）。"""
    providers = sorted(
        {
            str(provider).lower()
            for provider in (config.llm_provider, config.utility_llm_provider)
        }
    )
    lines = [
        "启动中止：缺少模型 API key。",
        f"  当前配置（{config.config_path or DEFAULT_CONFIG_FILENAME}）用的是 "
        f"provider={config.llm_provider} / model={config.llm_model}，",
        f"  它需要环境变量：{'、'.join(missing)}。",
        "",
        "怎么补：在仓库根目录的 `.env` 里写一行（该文件已在 .gitignore 中）",
        f"    {missing[0]}=<你的 key>",
        "  或者临时用 shell 环境变量覆盖（真实环境变量优先于 .env）。",
        "",
        "也可以换一个你有 key 的 provider：",
        "  deepseek → DEEPSEEK_API_KEY、nvidia → NVIDIA_API_KEY、"
        "chatgpt → OPENAI_API_KEY；",
        f"  把它们写进 config.json 的 llm_provider / llm_model"
        f"（以及 utility_llm_provider / utility_llm_model）即可。",
        "完整自检：python tools/preflight.py",
    ]
    if config.config_path.endswith(EXAMPLE_CONFIG_FILENAME):
        lines += [
            "",
            f"提示：当前读的是公开模板 {EXAMPLE_CONFIG_FILENAME}（没有 config.json）。"
            f"建议复制一份：cp {EXAMPLE_CONFIG_FILENAME} {DEFAULT_CONFIG_FILENAME}",
            f"（当前 provider 候选：{'、'.join(providers)}）",
        ]
    return "\n".join(lines)


def create_llm(
    config: AppConfig,
    *,
    role: str = "primary",
    provider: str | None = None,
    model: str | None = None,
) -> BaseLLM:
    """按角色实例化 LLM 客户端（provider 名不区分大小写）。

    四个角色与取参来源：
    - `primary`：`llm_provider` / `llm_model`，前台的对话与工具决策模型；
    - `utility`：`utility_llm_provider` / `utility_llm_model`，记忆整理、人格更新、
      Skill 规划等后台任务；
    - `mediator`：`mediator.provider` / `mediator.model`，未配置时回退到 utility；
    - `vision`：`vision.provider` / `vision.model`，目前只支持 deepseek 的视觉模型。

    `provider` / `model` 显式传入时**覆盖配置取值**——只有 `role="primary"` 接受
    覆盖（GUI 模型切换，见 `model_switch.py` 与 `config.json` 的 `models` 段）；
    其它角色传覆盖会抛 ValueError：后台模型刻意不随前台切换，静默忽略是陷阱。

    未知角色与未知 provider 一律抛 ValueError（快速失败，而不是静默换默认模型）。
    DeepSeek 额外透传 reasoning 三件套；ChatGPT 与 NVIDIA 走 OpenAI 兼容实现，
    不读 `reasoning` 段（`docs/config-reference.md` 的 reasoning 一节）。
    """
    if role != "primary" and (provider is not None or model is not None):
        raise ValueError(
            f"只有 primary 角色支持 provider/model 覆盖（收到 role={role}）。"
        )
    if role == "primary":
        provider = provider or config.llm_provider
        model = model or config.llm_model
    elif role == "utility":
        provider = config.utility_llm_provider
        model = config.utility_llm_model
    elif role == "mediator":
        # 回退到 utility：mediator 与后台任务同属"辅助模型"，共用一个默认。
        provider = config.mediator.provider or config.utility_llm_provider
        model = config.mediator.model or config.utility_llm_model
    elif role == "vision":
        provider = config.vision.provider
        model = config.vision.model
    else:
        raise ValueError(f"不支持的 LLM 角色：{role}")

    # 配置里可能写成 "DeepSeek"，统一小写后再比较。
    provider = provider.lower()

    if provider == "deepseek":
        # 视觉角色要用多模态实现（消息里带图片），不走 reasoning 参数。
        if role == "vision":
            return DeepSeekVisionLLM(model=model)
        return DeepSeekLLM(
            model=model,
            reasoning_mode=config.reasoning.mode,
            reasoning_effort=config.reasoning.effort,
            response_postprocess=config.reasoning.response_postprocess,
        )

    if provider == "chatgpt":
        return ChatGPTLLM(model=model)

    if provider == "nvidia":
        return NvidiaLLM(model=model)

    raise ValueError(f"不支持的 LLM 供应商：{provider}")


def _choice(value: object, allowed: set[str], field_name: str) -> str:
    """枚举字段校验：不在允许集合内就抛 ValueError（带字段名与可选值）。"""
    normalized = str(value or "").strip()
    if normalized in allowed:
        return normalized
    allowed_values = ", ".join(sorted(allowed))
    raise ValueError(f"{field_name} 必须是以下值之一：{allowed_values}")


def _optional_choice(value: object, allowed: set[str], field_name: str) -> str | None:
    """可空枚举字段校验：None 与 `""` / `"null"` / `"none"` 都视为"不设置"。

    字符串形式的空值要一并接受，因为配置是从 JSON 读来的，用户常把"不设置"
    写成 `"null"` 而不是 JSON 的 `null`。
    """
    if value is None:
        return None
    normalized = str(value).strip()
    if normalized in {"", "null", "none"}:
        return None
    if normalized in allowed:
        return normalized
    allowed_values = ", ".join(sorted(allowed))
    raise ValueError(f"{field_name} 必须为空或以下值之一：{allowed_values}")
