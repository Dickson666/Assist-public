"""harness 工具执行后端：ToolBroker（重构阶段 3 最小实现）。

职责边界（内部重构记录）：
- 只负责“执行工具并返回标准 ToolObservation”，不判断工具是否满足证据、
  不直接操作 trace / cost（事件由 LoopEngine 统一发出）；
- 工具注册表 / PermissionGate 的正式接入在阶段 6 完成，本阶段以最小
  ToolExecutor 协议注入，保证 LoopEngine 可独立编译和测试。

不变量：`execute` 永远返回一条观测（成功或失败），不向外抛异常。调用方
（LoopEngine）据此假定“有请求必有观测”，从而保证一个 tool_call 恰好对应一条
role=tool 消息；异常若逃逸，助手消息里的 tool_call 就缺响应，DeepSeek / OpenAI
兼容服务端直接 400。门禁（允许名单 / 权限 / 去重）不在本层——本层只执行已经被
LoopEngine 放行的请求。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

from harness.protocol import ToolCall, ToolObservation, stable_request_id


@dataclass(frozen=True)
class ToolOutcome:
    """工具执行结果（broker 内部/测试使用的轻量载体）。

    字段语义：`success=False` 时 `error` 是给模型看的失败原因；`data` 是**结构化**
    结果（如 `{"exit_code": 1}`），只供验证策略等下游判定使用，不进 prompt——进
    上下文的只有 `content`（见 LoopEngine._run_tool 的截断与回灌）。
    """

    success: bool
    # content：面向模型的文本观测；error：失败原因（回灌时充当观测文本）；
    # data：结构化结果（如 exit_code），只给验证策略等下游看，不进 prompt。
    content: str = ""
    error: str = ""
    data: dict[str, Any] | None = None


class ToolExecutor(Protocol):
    """可注入的工具执行入口。

    实现可以抛异常（broker 会兜底），但“工具执行失败”应优先返回
    `success=False` 并带上 error/data：抛异常只保留异常类型名，结构化数据会丢，
    验证策略就再也看不到 exit_code 之类的判据。
    """

    def invoke(
        self,
        tool_name: str,
        arguments: dict[str, Any],
    ) -> ToolOutcome:
        ...


class ToolBroker:
    """执行 ToolCall 并生成绑定 tool_call_id 的 ToolObservation。

    绑定规则：优先用模型下发的 `request_id`（native tool calling 路径），缺失时经
    `stable_request_id` 从“工具名 + 排序归一化参数”派生确定性 id。于是两条解析
    路径对同一逻辑调用得到同一个 id，观测回灌与 RepeatGuard 去重都能跨路径对齐。
    """

    def __init__(self, executor: ToolExecutor) -> None:
        self._executor = executor

    def execute(self, request: ToolCall) -> ToolObservation:
        tool_call_id = request.request_id or stable_request_id(request)
        # 兜底：工具/执行器的任何异常都降级为失败观测（见模块 docstring 的
        # “有请求必有观测”不变量），失败原因带异常类型名便于定位。
        try:
            outcome = self._executor.invoke(request.tool_name, request.arguments)
        except Exception as exc:  # noqa: BLE001 - 工具异常统一转为失败观测
            outcome = ToolOutcome(
                success=False,
                error=f"{type(exc).__name__}: {exc}",
            )
        return ToolObservation(
            tool_call_id=tool_call_id,
            tool_name=request.tool_name,
            status="success" if outcome.success else "error",
            content=outcome.content,
            error=outcome.error,
            data=outcome.data,
        )
