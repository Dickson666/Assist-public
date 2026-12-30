"""agent 模式（双模式切换）的定义、装配产物与切换路由。

职责（对应 AGENTS.md 的 M1 / M2 里程碑）：
- `ModeDefinition`：一个模式的不可变定义（模板文本已在构建时读定）；
- `load_mode_definitions()`：把 `config.json` 的 `agent_modes` 段解析成定义表，
  模板路径在此读盘——缺文件按 loader 契约大声失败（部署错误不兜底）；
- `ModePersona`：模式级 PersonaProvider 包装。**模式边界 / 风格约定必须经
  persona 端口注入**才会真正进 prompt：tool_call 段序里 safety 段内容取自
  `PromptBuildInput.persona_profile.safety_boundary`（prompt/builder.py），人格
  段取自 `full_persona`（模式风格约定追加于此），而
  `PrefixProfile.safety_boundary` 只参与诊断字节——这是本模块最重要的一个坑；
- `build_mode_tool_specs()` / `build_mode_prefix_profile()`：按模式取工具 schema
  子集并固化成该模式的会话级前缀快照。子集校验在这里做启动期 fail fast
  （模式引用了注册表里不存在的工具属于部署错误）；
- `ModeRuntime` / `build_mode_runtimes()`：入口无关的运行时产物（含已应用覆盖的
  `AgentRunConfig` 与模式级权限策略）；
- `ModeRouter`：模式注册表 + 当前模式指针（切换 = 改指针）。

边界：会话级对象（ConversationLog / HarnessSession / 收尾钩子 / 会话记忆）由各
入口用 `ModeRuntime` 自行绑定——它们的绑定面因入口而异（CLI 一模式一套；webapp
按 conversation_id 建），不进本模块。

相关文档：AGENTS.md（设计与不变量）、docs/config-reference.md
（agent_modes 段）。
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Mapping, Protocol

from agent.permissions import ToolPermissionPolicy
from config import AgentModesConfig, ToolPolicyConfig
from harness.runner import AgentRunConfig
from prompt.loader import (
    SYSTEM_PROMPT_PATH,
    TOOL_USE_PROMPT_PATH,
    load_prompt_template,
)
from prompt.profile import PrefixProfile

if TYPE_CHECKING:  # 仅为类型标注；运行时不引入 harness。
    from harness.session import PersonaProvider


# 仓库根：相对模板路径的解析锚点。锚定模块位置而不是进程 cwd，与
# prompt/loader.py 把 PROMPT_DIR 锚定到自身目录是同一取向。
REPO_ROOT = Path(__file__).resolve().parent


class _ToolRegistryView(Protocol):
    """本模块对 ToolRegistry 的最小视图（结构化即可，不要求确切类型）。"""

    def list(self) -> list[Any]: ...

    def specs_for_names(self, names: list[str]) -> list[dict]: ...


def _resolve_template_path(raw: str) -> Path:
    """配置里的模板路径 → 实际文件路径；相对路径按仓库根解析。

    `~` / `$VAR` 的展开已在 `config.load_config` 完成（与 workspace/logging 等
    路径同一处约定），这里只负责"相对 → 仓库根绝对"，保证从任何工作目录启动
    都能读到同一份模板。
    """
    path = Path(str(raw or ""))
    if not path.is_absolute():
        path = REPO_ROOT / path
    return path


@dataclass(frozen=True)
class ModeDefinition:
    """一个 agent 模式的不可变定义；模板文本在构建时读定，之后不再碰磁盘。

    `tool_names` 为空 = 全量注册表（default 模式语义）；`*_override` 系列字段
    为 None = 继承全局配置（覆盖映射到 LoopConfig / 权限策略属于入口接线阶段）。
    `boundary_text` / `style_text` 都经 persona 端口注入：前者追加进安全边界、
    后者追加进人格段正文（见 `ModePersona`），builder 段序不感知模式。
    """

    name: str
    system_prompt: str
    tool_use_prompt: str
    persona_path: str | None = None
    boundary_text: str = ""
    style_text: str = ""
    tool_names: tuple[str, ...] = ()
    builder_mode: str = "tool_call"
    max_tool_steps: int | None = None
    max_same_tool_calls: int | None = None
    max_tool_result_chars: int | None = None
    continuation_tool_steps: int | None = None
    tool_policy: ToolPolicyConfig | None = None
    max_prompt_characters: int | None = None


# shell 环境声明（agent_tools.command_tools.describe_shell_environment）提及的
# 本地执行类工具前缀：模式名单里一个都看不到时，追加这段声明只会建议模型使用
# 它看不见的工具（schema 与门禁都不会放行）。
_LOCAL_EXECUTION_TOOL_PREFIXES = ("command_", "file_", "git_")


def mode_has_local_execution_tools(tool_names) -> bool:
    """模式是否能看到本地执行类工具（入口据此决定是否追加 shell 环境声明）。

    `tool_names` 为空 = 全量注册表（default 模式语义），视为有。判断用前缀
    而不是硬编码清单：registry 新增 command_* / file_* / git_* 工具时自动跟随，
    无需同步本处。
    """
    if not tool_names:
        return True
    return any(
        str(name).startswith(_LOCAL_EXECUTION_TOOL_PREFIXES)
        or str(name) == "python_run"
        for name in tool_names
    )


def load_mode_definitions(
    modes_config: AgentModesConfig,
    *,
    tool_use_prompt_adapter: Callable[[str, str], str] | None = None,
) -> dict[str, ModeDefinition]:
    """把 `AgentModesConfig` 解析成 `{模式名: ModeDefinition}`（保持配置里的顺序）。

    模板路径缺省回退到 `prompt/system.prompt` / `prompt/tool_use.prompt`，因此
    `"default": {}` 的空定义读到的就是现状模板——"现状 = 默认模式"由此成立。

    `tool_use_prompt_adapter(mode_name, base_prompt)`：入口注入的运行时适配
    （CLI 把本机 shell 环境 / python 解释器 / test_mode 提示并进工具协议文本，见
    根模块 `runtime_prompt.py::build_runtime_tool_use_prompt`）。首参是模式名，适配器可据此按模式
    裁剪——如模式看不到任何本地执行类工具时跳过 shell 环境声明（判定见
    `mode_has_local_execution_tools`）；test_mode 提示这类与模式无关的机器
    事实仍应统一追加。不传则原样使用模板文本（预览工具/测试的用法）。
    """
    definitions: dict[str, ModeDefinition] = {}
    for name, mode_config in modes_config.modes.items():
        system_path = (
            _resolve_template_path(mode_config.system_prompt_path)
            if mode_config.system_prompt_path
            else SYSTEM_PROMPT_PATH
        )
        tool_use_path = (
            _resolve_template_path(mode_config.tool_use_prompt_path)
            if mode_config.tool_use_prompt_path
            else TOOL_USE_PROMPT_PATH
        )
        tool_use_prompt = load_prompt_template(tool_use_path)
        if tool_use_prompt_adapter is not None:
            tool_use_prompt = tool_use_prompt_adapter(str(name), tool_use_prompt)
        definitions[str(name)] = ModeDefinition(
            name=str(name),
            system_prompt=load_prompt_template(system_path),
            tool_use_prompt=tool_use_prompt,
            persona_path=mode_config.persona_path,
            boundary_text=mode_config.boundary_text,
            style_text=mode_config.style_text,
            tool_names=tuple(mode_config.tool_names),
            builder_mode=mode_config.builder_mode,
            max_tool_steps=mode_config.max_tool_steps,
            max_same_tool_calls=mode_config.max_same_tool_calls,
            max_tool_result_chars=mode_config.max_tool_result_chars,
            continuation_tool_steps=mode_config.continuation_tool_steps,
            tool_policy=mode_config.tool_policy,
            max_prompt_characters=mode_config.max_prompt_characters,
        )
    return definitions


class ModePersona:
    """模式级 PersonaProvider 包装：人格正文追加模式风格，安全边界追加模式边界。

    合成规则（刻意显式分段）：模式级内容以带标题的追加段形式跟在对应人格段之后，
    而不是无标记混排——两段来源不同（人格 vs 模式配置），将来排查"这句约束是
    哪来的"要靠这段标题。追加走向（§6"不做模式级人格"指人格正文本体不按模式
    分叉，风格约定只走追加段，不改人格基础文本）：
    - `style_text` → `full_persona`：称呼 / 语气 / 长度这类"说话方式"个性化；
    - `boundary_text` → `safety_boundary`：模式级硬性边界。
    任一为空时对应属性逐字节透传人格原值（default 模式与"未配置的模式"都不能
    因本包装而改变现有字节）。
    """

    def __init__(
        self,
        base: "PersonaProvider",
        boundary_text: str = "",
        style_text: str = "",
    ) -> None:
        self._base = base
        self._boundary_text = str(boundary_text or "")
        self._style_text = str(style_text or "")

    @property
    def full_persona(self) -> str:
        if not self._style_text:
            return self._base.full_persona
        return "\n".join(
            [
                self._base.full_persona,
                "",
                "以下是本模式的说话风格约定：",
                self._style_text,
            ]
        )

    @property
    def safety_boundary(self) -> str:
        if not self._boundary_text:
            return self._base.safety_boundary
        return "\n".join(
            [
                self._base.safety_boundary,
                "",
                "以下是本模式追加的硬性边界：",
                self._boundary_text,
            ]
        )


def build_mode_persona(base: "PersonaProvider", definition: ModeDefinition) -> ModePersona:
    """按模式定义包装人格（TurnRequest.persona 在入口接线阶段传这个返回值）。

    风格约定与模式边界都经 persona 端口注入（分别进 `full_persona` /
    `safety_boundary`），builder 段序不感知模式差异。
    """
    # 可插拔人格：若配置了 persona_path，则以文件内容作为该模式的人格前置段
    if definition.persona_path:
        try:
            persona_text = load_prompt_template(_resolve_template_path(definition.persona_path))
        except Exception:
            persona_text = ""
        if persona_text:
            # 简单包装：先放模式人格，再放底座人格
            class _PersonaWithExtra:
                def __init__(self, base):
                    self._base = base
                    self._extra = persona_text
                @property
                def full_persona(self) -> str:
                    return "\n".join([self._extra, "", self._base.full_persona]).strip()
                @property
                def safety_boundary(self) -> str:
                    # 人格文件不影响安全边界，只影响人格正文
                    return self._base.safety_boundary
            base = _PersonaWithExtra(base)
    return ModePersona(base, definition.boundary_text, definition.style_text)


def build_mode_tool_specs(
    registry: _ToolRegistryView,
    definition: ModeDefinition,
) -> list[dict]:
    """按模式定义取工具 schema 子集；`tool_names` 为空 = 全量注册表。

    名单校验是启动期职责：引用了注册表里不存在的工具名直接抛 ValueError
    （宁可启动失败，也不能让"模型看得见 schema 却没有执行器"或相反的错位
    静默上线）。schema 字节顺序无关紧要——`PrefixProfile.freeze_tool_specs`
    会按 name 排序冻结。
    """
    all_names = [str(tool.name) for tool in registry.list()]
    if not definition.tool_names:
        return registry.specs_for_names(all_names)
    unknown = [name for name in definition.tool_names if name not in all_names]
    if unknown:
        raise ValueError(
            f"模式 {definition.name!r} 的 tool_names 引用了注册表里不存在的工具："
            f"{', '.join(unknown)}"
        )
    return registry.specs_for_names(list(definition.tool_names))


def build_mode_prefix_profile(
    registry: _ToolRegistryView,
    definition: ModeDefinition,
    *,
    base_persona: "PersonaProvider",
) -> tuple[PrefixProfile, ModePersona]:
    """构建一个模式的前缀快照与模式级人格，二者总是成对产出。

    返回 `(PrefixProfile, ModePersona)`：
    - PrefixProfile 在会话开始时固化该模式的 system / tool_use / 工具子集 schema
      （"会话级"指将来入口接线后每次切换进该模式时拍一次，见计划文档 §3.2）；
    - ModePersona 供 `TurnRequest.persona` 使用——**它才是模式边界与风格约定
      真正进 prompt 的通路**；风格约定追加在 `full_persona` 上、不占快照字段：
      builder 每轮从 TurnRequest.persona 读人格段，而 persona 本身是启动期按
      config 建好的会话级对象，静态性由此保证。PrefixProfile.safety_boundary
      同样填合成后的边界（风格不进 safety 段），仅用于诊断字节与真实 prompt
      保持一致。
    """
    persona = build_mode_persona(base_persona, definition)
    prefix_profile = PrefixProfile(
        system_prompt=definition.system_prompt,
        safety_boundary=persona.safety_boundary,
        tool_use_prompt=definition.tool_use_prompt,
        tool_specs=build_mode_tool_specs(registry, definition),
    )
    return prefix_profile, persona


# ---------- M2：运行时产物与切换路由 ----------


@dataclass(frozen=True)
class ModeRuntime:
    """一个模式的**入口无关**装配产物。

    字段语义：
    - `prefix_profile` / `persona`：进 TurnRequest 的前缀快照与模式人格
      （persona 才是模式边界进 prompt 的通路，见 `ModePersona` 说明）；
    - `tool_count`：该模式可见工具数（构建时固化，供 /mode 列表展示，免得每次
      深拷贝 `prefix_profile.tool_specs` 只为数个数）；
    - `permission_policy`：模式覆盖 `tool_policy` 时是新构建的策略实例；
      **None = 未覆盖，调用方回退到入口共享策略**；
    - `agent_run_config`：已应用模式级循环覆盖的配置（未覆盖字段继承全局基准）；
    - `max_prompt_characters`：继承解析后的最终值（None = 不限制）。
    """

    name: str
    definition: ModeDefinition
    prefix_profile: PrefixProfile
    persona: ModePersona
    tool_count: int
    permission_policy: ToolPermissionPolicy | None
    agent_run_config: AgentRunConfig
    max_prompt_characters: int | None


def build_mode_runtimes(
    registry: _ToolRegistryView,
    base_persona: "PersonaProvider",
    modes_config: AgentModesConfig,
    *,
    base_agent_run_config: AgentRunConfig,
    base_permission_policy: ToolPermissionPolicy | None = None,
    base_max_prompt_characters: int = 0,
    tool_use_prompt_adapter: Callable[[str, str], str] | None = None,
) -> dict[str, ModeRuntime]:
    """解析全部模式并装配入口无关产物（模式数量有限，入口在启动期一次建齐）。

    `tool_use_prompt_adapter` 透传给 `load_mode_definitions`（入口的运行时
    适配，见其说明）。

    覆盖应用规则：
    - 循环参数：只覆盖显式给出的字段（None = 继承 `base_agent_run_config`），
      用 `dataclasses.replace` 生成冻结副本——base 本身不被改动；
    - 权限策略：模式给了 `tool_policy` 才新建 `ToolPermissionPolicy`，否则 None
      （调用方回退 `base_permission_policy`——它是全局策略，本函数不复制）；
    - 字符预算：`base_max_prompt_characters` 沿用 config 的"0 = 不限制"约定，
      解析成 None。
    """
    runtimes: dict[str, ModeRuntime] = {}
    for name, definition in load_mode_definitions(
        modes_config,
        tool_use_prompt_adapter=tool_use_prompt_adapter,
    ).items():
        prefix_profile, persona = build_mode_prefix_profile(
            registry, definition, base_persona=base_persona
        )
        loop_overrides = {
            field: value
            for field, value in {
                "max_tool_steps": definition.max_tool_steps,
                "max_same_tool_calls": definition.max_same_tool_calls,
                "max_tool_result_chars": definition.max_tool_result_chars,
                "continuation_tool_steps": definition.continuation_tool_steps,
            }.items()
            if value is not None
        }
        agent_run_config = (
            replace(base_agent_run_config, **loop_overrides)
            if loop_overrides
            else base_agent_run_config
        )
        runtimes[str(name)] = ModeRuntime(
            name=str(name),
            definition=definition,
            prefix_profile=prefix_profile,
            persona=persona,
            tool_count=len(prefix_profile.tool_specs),
            permission_policy=(
                ToolPermissionPolicy(definition.tool_policy)
                if definition.tool_policy is not None
                else None
            ),
            agent_run_config=agent_run_config,
            max_prompt_characters=(
                definition.max_prompt_characters
                if definition.max_prompt_characters is not None
                else (base_max_prompt_characters or None)
            ),
        )
    return runtimes


class ModeRouter:
    """模式注册表 + 当前模式指针；**切换 = 改指针**。

    设计要点（见计划文档 §1）：模式是会话级属性，一个模式绑定一套会话现场，
    不存在"单会话内逐轮换模式"。CLI REPL 是单线程的，本类不做加锁——M3 的
    并发入口（webapp 按 conversation_id 路由）需要自己的并发策略，不直接复用。
    """

    def __init__(
        self,
        runtimes: Mapping[str, ModeRuntime],
        default_mode: str,
    ) -> None:
        if not runtimes:
            raise ValueError("至少需要一个模式运行时。")
        if default_mode not in runtimes:
            raise ValueError(
                f"默认模式 {default_mode!r} 不在模式注册表里：{', '.join(runtimes)}"
            )
        # 拷贝一份：调用方后续改动自己的 dict 不影响路由。
        self._runtimes: dict[str, ModeRuntime] = dict(runtimes)
        self._current = str(default_mode)

    @property
    def current(self) -> ModeRuntime:
        return self._runtimes[self._current]

    @property
    def current_name(self) -> str:
        return self._current

    def names(self) -> list[str]:
        """全部模式名（保持构建序，供列表展示）。"""
        return list(self._runtimes)

    def runtime(self, name: str) -> ModeRuntime:
        """按名取运行时；未知名字抛 KeyError（调用方先用 names() 校验）。"""
        return self._runtimes[name]

    def switch(self, name: str) -> ModeRuntime:
        """切换当前模式并返回新模式运行时；未知名字抛 ValueError。"""
        if name not in self._runtimes:
            raise ValueError(
                f"未知模式：{name}。可用：{', '.join(self._runtimes)}"
            )
        self._current = str(name)
        return self.current
