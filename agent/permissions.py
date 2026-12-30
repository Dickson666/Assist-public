"""工具自动执行授权策略（配置驱动，不做任何 IO）。

职责：给定一个 ToolCall，回答"现在能不能不问用户就执行它"。被
`harness/adapters.py::PolicyPermissionGate` 包装成 LoopEngine 的 PermissionGate，
也可被旧调用方直接使用。

判定优先级固定（docs/config-reference.md `tool_policy` 节）：
    auto_deny_tools > 运行时 auto_allow > require_confirmation_tools
    > auto_allow_tools > auto_allow_permissions（按权限级别）> 默认拒绝

动态风险分级（路线 A，2026-11）：自带 `permission_for(arguments)` 的工具（当前
只有合并后的 `command`）在"运行时 auto_allow"之后、名单判定之前，先按**调用
参数**计算本次的风险档——DESTRUCTIVE 一律需要用户确认（`auto_allow_tools`
显式点名视为用户信任整档），其余档按 `auto_allow_permissions` 判定。

关键设计不变量：
- **默认拒绝**：名单与权限级别都没命中时返回 `allowed=False`（且
  `requires_confirmation=False`，即"直接拒绝"而非"待确认"）。放行的遗漏是安全
  问题，拒绝的遗漏只是不便，所以宁可拒绝。
- `requires_confirmation=True` 只在命中 `require_confirmation_tools` 时出现，它是
  三态里的中间态：LoopEngine 据此暂停并落 pending，等 `/confirm` 再执行。
- `set_auto_allow` 的运行时名单是**进程内**的"本次会话记住放行"，优先级高于
  配置里的确认名单（用户已确认过的工具不必重复确认），但不高于 auto_deny。
- 本模块不认识路径/工作区，越权检查由工具自身（如 WorkspacePathGuard）负责。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from agent.tool_call import ToolCall
from agent_tools.base import ToolPermission
from config import ToolPolicyConfig

if TYPE_CHECKING:
    # 仅类型标注需要：registry 会 import agent_tools 各工具，运行时 import 会
    # 把"权限策略"拖进工具装配链，故用 TYPE_CHECKING 隔离。
    from agent_tools.registry import ToolRegistry


@dataclass(frozen=True)
class ToolPermissionDecision:
    """一次授权判定的结果（三态：允许 / 需确认 / 拒绝）。"""

    allowed: bool
    reason: str = ""
    # requires_confirmation=True 时 allowed 必为 False：语义是"暂不执行，等用户
    # 确认"，与"直接拒绝"共用 allowed=False，靠本字段区分。
    requires_confirmation: bool = False


class ToolPermissionPolicy:
    """Configuration-driven automatic execution policy for tool calls."""

    def __init__(self, config: ToolPolicyConfig | None = None) -> None:
        # 未提供配置时的兜底：只自动放行 read_only。这是"忘了配置也不会把
        # destructive 工具放开"的安全默认值，与 docs/config-reference.md 的默认
        # 模板一致。
        self.config = config or ToolPolicyConfig(
            auto_allow_permissions=["read_only"],
            auto_allow_tools=[],
            auto_deny_tools=[],
            require_confirmation_tools=[],
        )
        # 运行时放行名单（如用户在 CLI 里选"本次会话都允许"），不落盘。
        self._runtime_auto_allow: set[str] = set()

    def set_auto_allow(self, tool_name: str, allowed: bool) -> None:
        """增删运行时放行名单；`allowed=False` 只撤销运行时放行，不动配置。"""
        if allowed:
            self._runtime_auto_allow.add(tool_name)
        else:
            self._runtime_auto_allow.discard(tool_name)

    def allow(
        self,
        tool_call: ToolCall,
        *,
        registry: ToolRegistry,
        user_message: str,
    ) -> ToolPermissionDecision:
        """判定该工具调用能否自动执行（判定顺序见模块 docstring）。

        `user_message` 目前**不被使用**，保留在签名里是历史兼容：旧实现曾按用户
        原话做语义放行，现已收敛为纯配置判定。未注册的工具名不算异常，转成
        拒绝决定返回给上层（让模型看到"工具不存在"比让循环崩掉更有用）。
        """
        # 未知工具按拒绝处理；异常转成决策，避免授权阶段把异常抛进循环。
        try:
            tool = registry.get(tool_call.tool_name)
        except KeyError as exc:
            return ToolPermissionDecision(False, str(exc))

        # 1) 禁止名单优先级最高：即使同时出现在 auto_allow_tools 里也必须拒绝。
        if tool.name in self.config.auto_deny_tools:
            return ToolPermissionDecision(
                False,
                f"工具 {tool.name} 已被配置为禁止自动执行。",
            )

        # 2) 运行时放行：用户已经确认过的工具，跳过确认名单直接放行。
        if tool.name in self._runtime_auto_allow:
            return ToolPermissionDecision(True)

        # 2.5) 动态风险分级（路线 A）：风险档属于命令内容，不属于工具名。
        # 模型不再通过"选哪档工具"申报风险；分级器看不清时保守判 DESTRUCTIVE。
        permission_resolver = getattr(tool, "permission_for", None)
        if permission_resolver is not None:
            if tool.name in self.config.auto_allow_tools:
                # 显式点名信任整档：用户配置层面的主动选择，予以放行。
                return ToolPermissionDecision(True)
            try:
                level = permission_resolver(tool_call.arguments or {})
            except Exception as exc:
                # 分级失败按"需确认"保守处理，绝不放行。
                return ToolPermissionDecision(
                    False,
                    f"命令风险分级失败（{exc}），请确认后执行。",
                    requires_confirmation=True,
                )
            if level is ToolPermission.DESTRUCTIVE:
                return ToolPermissionDecision(
                    False,
                    "命令被判定为破坏性（destructive），需要用户确认后执行。",
                    requires_confirmation=True,
                )
            if level.value in self.config.auto_allow_permissions:
                return ToolPermissionDecision(True)
            return ToolPermissionDecision(
                False,
                f"命令风险级别 {level.value} 未被允许自动执行。",
            )

        # 3) 确认名单：返回"需确认"而不是拒绝，由上层暂停并接受 /confirm。
        if tool.name in self.config.require_confirmation_tools:
            return ToolPermissionDecision(
                False,
                f"工具 {tool.name} 需要用户确认后执行。",
                requires_confirmation=True,
            )

        # 4) 工具名白名单；5) 权限级别白名单。
        if tool.name in self.config.auto_allow_tools:
            return ToolPermissionDecision(True)

        if tool.permission.value in self.config.auto_allow_permissions:
            return ToolPermissionDecision(True)

        # 6) 默认拒绝：构造默认兜底配置时只放开 read_only，destructive 等
        # 未列出的级别在此被挡下。
        return ToolPermissionDecision(
            False,
            f"工具 {tool.name} 权限为 {tool.permission.value}，当前不允许自动执行。",
        )
