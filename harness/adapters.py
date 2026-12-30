"""harness 真实接缝适配（M1）：把既有 llm / 工具注册表 / 权限策略接到 LoopEngine。

每个适配只做一个职责转换，不包含业务判断：
- LLMChatBackend：BaseLLM（chat_with_tools / chat_with_metadata）→ ChatBackend；
- specs_to_native_tools：注册表 spec → OpenAI 风格 native tools（深拷贝，
  不再注入旧循环依赖的 next_step 字段）；
- RegistryToolExecutor：ToolRegistry.invoke → ToolOutcome（异常兜底）；
- RegistrySpecProvider：按名字给 LoopEngine 提供本轮工具 schema；
- PolicyPermissionGate：ToolPermissionPolicy.allow → PermissionDecision。

共同约束：适配器只做**单向转换**，既不做业务判断，也不回写产品侧状态。因此
LoopEngine 只认识 harness 自己的端口（ChatBackend / ToolExecutor / PermissionGate /
tool_specs），既能在测试里用替身驱动，也不会把产品层的注册表、权限语义渗进循环。
"""

from __future__ import annotations

import copy
from typing import TYPE_CHECKING, Any, Callable, Sequence

from harness.broker import ToolOutcome
from harness.policies import PermissionDecision, PermissionGate
from harness.protocol import ToolCall
from llm import BaseLLM, LLMResponse

if TYPE_CHECKING:  # 仅用于类型标注：避免 agent.permissions / agent_tools 与 harness 的导入环。
    # `ToolRegistry` 在本模块只出现在类型标注（构造参数）里，运行期走鸭子类型
    # （registry.invoke / specs_for_names）。因此它必须在 TYPE_CHECKING 下导入：
    # 运行期 import 会让 `import harness` 经由 `agent_tools/__init__` facade 拉起
    # 全部具体工具（builtin → command/file/git/web/… → memory → prompt/persona），
    # 这就是 harness 包级耦合的入口。harness 内核零需求具体工具，见
    # tests/test_harness_loop.py::ImportHygieneTest 的包级守卫。
    from agent.permissions import ToolPermissionPolicy
    from agent_tools.registry import ToolRegistry


def specs_to_native_tools(
    specs: Sequence[dict[str, Any]] | None,
) -> list[dict[str, Any]]:
    """把注册表 spec 包装为 OpenAI 兼容的 tools 参数（不修改原 spec）。

    - 深拷贝：spec 会被上层缓存/复用（会话级前缀快照），就地改动会污染已固化的
      会话前缀；
    - 空 name 的 spec 直接跳过（无名的 function 会被服务端拒绝）；
    - `parameters` 缺失时补空对象 schema（合法的“无参函数”），避免服务端校验失败；
    - 不注入任何额外字段：旧循环曾强制塞 next_step，该嵌入式决策已随方向修正废弃。
    """
    tools: list[dict[str, Any]] = []
    for spec in specs or []:
        name = str(spec.get("name") or "").strip()
        if not name:
            continue
        copied = copy.deepcopy(dict(spec))
        tools.append(
            {
                "type": "function",
                "function": {
                    "name": copied.get("name"),
                    "description": str(copied.get("description") or "").strip(),
                    "parameters": copied.get("parameters")
                    or {"type": "object", "properties": {}},
                },
            }
        )
    return tools


class LLMChatBackend:
    """把既有 BaseLLM 客户端适配成 ChatBackend.respond。

    LoopEngine 只依赖 `respond(messages, tool_specs)` 这一个方法（可选流式变体
    `respond_streaming`）：provider 差异、元数据（reasoning_content）、重试等能力
    全部留在这层之下，循环状态机不感知。
    """

    def __init__(self, llm: BaseLLM) -> None:
        self.llm = llm

    def respond(
        self,
        messages: list[dict[str, Any]],
        tool_specs: Sequence[dict[str, Any]] | None = None,
    ) -> LLMResponse:
        """有 schema 走 native tool calling，否则退化为普通对话。

        空 schema 表示本轮没有可调用的工具（例如纯聊天模式）：此时仍要走
        `chat_with_metadata` 才能拿到 reasoning_content 等元数据；模型若在文本里
        输出工具协议，由 DecisionAdapter 的文本路径兜底解析。
        """
        native_tools = specs_to_native_tools(tool_specs)
        if native_tools:
            return self.llm.chat_with_tools(messages, native_tools)
        return self.llm.chat_with_metadata(messages)

    def respond_streaming(
        self,
        messages: list[dict[str, Any]],
        tool_specs: Sequence[dict[str, Any]] | None = None,
        *,
        on_delta: Callable[[Any], None] | None = None,
    ) -> LLMResponse:
        """`respond` 的流式变体（P1）：分派逻辑与 respond 一致，只换流式入口。

        有 schema 走 native tool calling 的流式路径，空 schema 走纯文本流式
        （`BaseLLM.chat_streaming` 的默认回退语义与 respond 的双轨分派同构）。
        on_delta（收到 llm.streaming.LLMStreamDelta）原样透传给 llm 客户端；
        llm 客户端形状异常、没有 chat_streaming 入口时退回整包 respond——
        适配层永远给出可用结果，能力探测由本方法与 LoopEngine 两道防线共担。
        """
        native_tools = specs_to_native_tools(tool_specs)
        chat_streaming = getattr(self.llm, "chat_streaming", None)
        if chat_streaming is None:
            return self.respond(messages, tool_specs)
        return chat_streaming(
            messages,
            tools=native_tools or None,
            on_delta=on_delta,
        )


class RegistryToolExecutor:
    """把真实 ToolRegistry 适配成 ToolExecutor；异常统一转失败观测。"""

    def __init__(self, registry: ToolRegistry) -> None:
        self.registry = registry

    def invoke(
        self,
        tool_name: str,
        arguments: dict[str, Any],
    ) -> ToolOutcome:
        """调用注册表并归一化结果；注册表抛出的一切异常转失败观测。

        与 `ToolBroker.execute` 的兜底不重复：这里兜的是注册表/工具实现自身抛出的
        异常（保留异常类型名便于定位），broker 那层兜的是执行器实现的意外崩溃。
        """
        try:
            result = self.registry.invoke(tool_name, arguments)
        except Exception as exc:  # noqa: BLE001 - 兜底为失败观测
            return ToolOutcome(
                success=False,
                error=f"{type(exc).__name__}: {exc}",
            )
        return ToolOutcome(
            success=bool(result.success),
            content=str(result.content or ""),
            error=str(result.error or ""),
            data=result.data,
        )


class RegistrySpecProvider:
    """按工具名给 LoopEngine 提供 native tool schema。

    “名字为空”的语义是**本轮不提供任何 schema**（`tool_specs()` 返回空表 → 后端
    退化为纯文本对话），而不是“不限制”。当前语义下允许名单就是全部注册工具
    （全量 schema 静态进前缀、不做逐轮工具选择），因此正常路径只会构造一次，
    仅重启恢复时由 `set_tool_names` 按快照校准。
    """

    def __init__(
        self,
        registry: ToolRegistry,
        tool_names: Sequence[str] | None = None,
    ) -> None:
        self.registry = registry
        self._names = list(tool_names or [])

    def set_tool_names(self, tool_names: Sequence[str]) -> None:
        """替换工具名集合（重启恢复时用 LoopState.allowed_tool_names 校准）。"""
        self._names = list(tool_names)

    def tool_specs(self) -> list[dict[str, Any]]:
        if not self._names:
            return []
        return self.registry.specs_for_names(list(self._names))


class PolicyPermissionGate:
    """把配置驱动的 ToolPermissionPolicy 适配成 PermissionGate。

    policy 只作为不透明对象持有并调用其 ``allow``，因此本模块不 import
    ``agent.permissions`` 的具体类，避免 ``agent.tool_call`` → ``harness.protocol``
    与 ``harness.adapters`` → ``agent.permissions`` 构成导入环。
    """

    def __init__(
        self,
        policy: "ToolPermissionPolicy",
        registry: ToolRegistry,
        *,
        user_message: str = "",
    ) -> None:
        self._policy = policy
        self._registry = registry
        self._user_message = user_message

    def decide(self, request: ToolCall) -> PermissionDecision:
        """调策略的 allow 并把三态（放行 / 拒绝 / 需确认）原样搬运。

        `user_message` 在构造时固定并透传给策略：策略用它判断“用户是否已在本轮
        明确要求过这件事”（例如用户直接点名要删的文件），因此同一 runner 内它
        不随步骤变化。
        """
        decision = self._policy.allow(
            request,
            registry=self._registry,
            user_message=self._user_message,
        )
        return PermissionDecision(
            allowed=decision.allowed,
            requires_confirmation=decision.requires_confirmation,
            reason=decision.reason,
        )
