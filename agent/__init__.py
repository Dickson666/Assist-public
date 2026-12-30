"""agent 包的公开导出面（协议适配 · 权限 · trace · 错误 · 进度）。

职责：把 agent 层的基础能力聚合成一个 import 面，让上层写
`from agent import ToolPermissionPolicy` 而不必记住子模块路径。

关键设计不变量（**改动本文件前必读**）：
- 本 `__init__` 是**惰性求值**的（PEP 562 `__getattr__`）：每个公开名映射到
  一个叶子子模块，首次被访问时才 import 那个模块（导入结果写回 globals()
  缓存）。因此：
  ① `import agent.<子模块>`（如 `agent.tool_call`）**只执行该子模块自身**，
  不再连带执行整个包——`agent.tool_call` 保持"只依赖 llm.json_repair"的叶子
  地位，这是 harness 包级解耦的前提（harness/decision.py 经它拿到解析函数）；
  ② `from agent import X` 也只拉 `_LAZY_EXPORTS[X]` 指定的那一个子模块。
  切换前是急性求值，曾真实造成循环导入（见下）；切换后该形态的循环
  （包根 → 一堆子模块 → 回到半初始化的调用方）不可能再出现。
- 历史问题（保留备查，勿按旧结构"修"）：急性求值时的链条是
  `agent_tools.registry → agent.tool_plan → agent/__init__ → agent.tool_call
  （M4 兼容 shim）→ harness`，回到半初始化的 `agent_tools.registry` 直接
  ImportError。（2026-11 现状：`agent.tool_plan` 已搬 `旧版实现`，
  `agent_tools.registry` 也不再 import 它，这条链如今不成立——但"重依赖必须惰性"
  这条规矩仍要守。）回归用例见 `tests/test_tool_schema.py::ImportOrderTest`
  （单独导入 agent_tools 必须成功）。**重依赖（尤其是 harness.*）在本包内仍
  必须惰性导入**，参考 `agent/tool_call.py` 的 `__getattr__` 再导出写法；
  不要为了图方便在子模块顶层 import harness。
- 已下线子系统（TaskPlanner / TaskOrchestrator / evidence）的类型不再从这里导出。
  2026-11 起 `ToolPlan`（旧规划数据类）与路径归一化（`PathNormalizationResult` /
  `normalize_paths_in_text`）也已从本导出面移除——它们随后搬进 `旧版实现`
  （`旧版实现`、`旧版实现`），无生产调用方，
  需要时从那条路径导入，不要在这里加回来。
- 本文件的 `__all__` 与 `_LAZY_EXPORTS` 的键集合必须同步：缺一进 `__all__`
  会让 `from agent import *` 拿不到名字；多一个不在 `__all__` 的键则会
  成为隐式 API。新增导出的做法：两边各加一行，不要改回顶层 import。
"""

from typing import Any

# 公开名 → (子模块, 属性名)。顺序即原急性求值时的 import 顺序，无语义。
_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "AgentErrorEvent": ("agent.errors", "AgentErrorEvent"),
    "AgentErrorType": ("agent.errors", "AgentErrorType"),
    "format_user_error": ("agent.error_format", "format_user_error"),
    "ToolPermissionDecision": ("agent.permissions", "ToolPermissionDecision"),
    "ToolPermissionPolicy": ("agent.permissions", "ToolPermissionPolicy"),
    "CliProgressSink": ("agent.progress", "CliProgressSink"),
    "CompositeProgressSink": ("agent.progress", "CompositeProgressSink"),
    "NoopProgressSink": ("agent.progress", "NoopProgressSink"),
    "ProgressEvent": ("agent.progress", "ProgressEvent"),
    "ProgressSink": ("agent.progress", "ProgressSink"),
    "emit_progress": ("agent.progress", "emit_progress"),
    "ToolCall": ("agent.tool_call", "ToolCall"),
    "ToolDecision": ("agent.tool_call", "ToolDecision"),
    "parse_tool_decision": ("agent.tool_call", "parse_tool_decision"),
    "AgentTrace": ("agent.trace", "AgentTrace"),
    "AgentTraceLogger": ("agent.trace", "AgentTraceLogger"),
    "AgentTraceStore": ("agent.trace", "AgentTraceStore"),
}


def __getattr__(name: str) -> Any:
    """按需 import 公开名所在的叶子子模块（与 agent.tool_call 同一手法）。

    导入结果写回 globals()：同一个名字最多触发一次真实模块导入，之后就是
    普通属性访问。未知名走 AttributeError，标准 dir()/getattr 行为不变。
    """
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    import importlib

    module = importlib.import_module(target[0])
    value = getattr(module, target[1])
    globals()[name] = value  # 缓存，后续访问不再走 __getattr__
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_LAZY_EXPORTS))


__all__ = [
    "AgentErrorEvent",
    "AgentErrorType",
    "AgentTrace",
    "AgentTraceLogger",
    "AgentTraceStore",
    "CliProgressSink",
    "CompositeProgressSink",
    "NoopProgressSink",
    "ProgressEvent",
    "ProgressSink",
    "ToolCall",
    "ToolDecision",
    "ToolPermissionDecision",
    "ToolPermissionPolicy",
    "emit_progress",
    "format_user_error",
    "parse_tool_decision",
]
