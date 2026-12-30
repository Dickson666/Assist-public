"""harness：独立的工具调用循环运行时层。

背景与推进路线见 内部重构记录 与 内部复盘记录。
当前进度：阶段 1-3（统一消息与决策协议、受控消息序列 HarnessContext、
LoopEngine + 策略/门禁 + ToolBroker）与 M1/M2（真实接缝、HarnessRunner
切换单轮/对话路径）、阶段 5（重启级 pending 持久化）、阶段 7（前缀工程）
均已落地；M4 起旧 AgentRunner / ToolPlanner / PendingActionStore 已删除，
AgentRunConfig / AgentRunResult 随 harness.runner 维护。
"""

# facade 契约：把各子模块的公开端口聚合成单一 import 面（`from harness import
# HarnessContext`）。这里**刻意不导出**任何 `agent.*` 类型，因此 `harness.runner` /
# `harness.session` / `harness.pending` 不在本文件出现：它们要么依赖旧 agent 兼容
# 类型，要么只给入口层使用（见 roadmap M2 / M4 落地记录）。
from harness.adapters import (
    LLMChatBackend,
    PolicyPermissionGate,
    RegistrySpecProvider,
    RegistryToolExecutor,
    specs_to_native_tools,
)
from harness.broker import ToolBroker, ToolExecutor, ToolOutcome
from harness.context import (
    HarnessContext,
    HarnessContextSnapshot,
    assistant_message,
    canonical_message,
    final_assistant_text,
    insert_history_before_current_turn,
    system_message,
    tool_observation_message,
    user_message,
)
from harness.conversation import ConversationLog, MessageRecord, TurnRecord
from harness.decision import DecisionAdapter
from harness.loop import (
    ChatBackend,
    LoopConfig,
    LoopEngine,
    LoopRun,
    STOP_MAX_SAME_TOOL_CALLS,
    STOP_PERMISSION_DENIED,
    STOP_TOOL_FAILED_FAST,
    STOP_UNSELECTED_TOOL,
)
from harness.policies import (
    AllowAllPermissionGate,
    AllowedToolGate,
    ConfirmAllPermissionGate,
    ContinueSignal,
    DefaultContinueSignal,
    DenyAllPermissionGate,
    FailurePolicy,
    NoopVerificationPolicy,
    PermissionDecision,
    PermissionGate,
    RepeatGuard,
    RepeatVerdict,
    StepPolicy,
    VerificationPolicy,
    VerificationVerdict,
)
from harness.protocol import (
    DECISION_FINAL_RESPONSE,
    DECISION_INVALID,
    DECISION_KINDS,
    DECISION_MIXED,
    DECISION_TOOL_REQUESTS,
    DecisionSet,
    LoopEvent,
    LoopResult,
    ToolCall,
    ToolDecision,
    ToolObservation,
    stable_request_id,
    tool_call_signature,
)

# 与上面的导入一一对应（它就是 `from harness import *` 的边界）：新增导出时两处
# 必须同步，否则通配导入会漏符号、而普通导入却能用，表现为“换个写法就报错”。
__all__ = [
    "AllowAllPermissionGate",
    "AllowedToolGate",
    "ChatBackend",
    "ConfirmAllPermissionGate",
    "ContinueSignal",
    "ConversationLog",
    "DECISION_FINAL_RESPONSE",
    "DECISION_INVALID",
    "DECISION_KINDS",
    "DECISION_MIXED",
    "DECISION_TOOL_REQUESTS",
    "DecisionAdapter",
    "DecisionSet",
    "DefaultContinueSignal",
    "DenyAllPermissionGate",
    "FailurePolicy",
    "HarnessContext",
    "HarnessContextSnapshot",
    "LLMChatBackend",
    "LoopConfig",
    "LoopEngine",
    "LoopEvent",
    "LoopResult",
    "LoopRun",
    "MessageRecord",
    "NoopVerificationPolicy",
    "PermissionDecision",
    "PermissionGate",
    "PolicyPermissionGate",
    "RegistrySpecProvider",
    "RegistryToolExecutor",
    "RepeatGuard",
    "RepeatVerdict",
    "STOP_MAX_SAME_TOOL_CALLS",
    "STOP_PERMISSION_DENIED",
    "STOP_TOOL_FAILED_FAST",
    "STOP_UNSELECTED_TOOL",
    "StepPolicy",
    "ToolBroker",
    "ToolCall",
    "ToolDecision",
    "ToolExecutor",
    "ToolObservation",
    "ToolOutcome",
    "TurnRecord",
    "VerificationPolicy",
    "VerificationVerdict",
    "assistant_message",
    "canonical_message",
    "final_assistant_text",
    "insert_history_before_current_turn",
    "specs_to_native_tools",
    "stable_request_id",
    "system_message",
    "tool_call_signature",
    "tool_observation_message",
    "user_message",
]
