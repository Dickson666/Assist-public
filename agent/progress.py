"""进度上报：把"正在做什么"从核心逻辑里解耦出去（可选、可丢弃、不阻塞）。

职责：定义一条中性的进度事件（`ProgressEvent`）、一个最小协议（`ProgressSink`）与
三种实现（丢弃 / 打印到 stderr / 组合），以及容忍 sink 缺省的便捷函数
`emit_progress`。

关键设计不变量：
- **进度是可观测性，不是控制流**：sink 缺失（None）必须是合法的空操作，
  核心逻辑不得因为"没人接收进度"而改变行为或抛错。
- **CLI sink 只写 stderr**：stdout 是结果通道（GUI / 管道消费），进度写 stdout
  会污染输出。配置开关见 docs/config-reference.md `logging.progress_enabled`。
- `ProgressEvent` 是 frozen dataclass 且 `detail` 用 `default_factory`：
  事件一经发出不可被下游改写，同时避免可变默认值在实例间共享。
- sink 的实现约定是"快速返回、不做 IO 阻塞"（`CompositeProgressSink` 顺序调用，
  任一个慢会拖慢整条链），重活应在实现里自行异步化。
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from typing import Any, Protocol


@dataclass(frozen=True)
class ProgressEvent:
    """一条进度事件：粗粒度阶段名 + 人类可读消息 + 结构化细节。"""

    # 阶段名（如 "agent" / "llm"），供前端分组；消息面向用户直接展示。
    stage: str
    message: str
    detail: dict[str, Any] = field(default_factory=dict)


class ProgressSink(Protocol):
    """进度接收端协议。

    用 Protocol 而非基类：调用方（chat.py / GUI 后端）只需实现 `emit`，
    不必 import 本模块的基类，也不受继承关系约束。
    """

    def emit(self, event: ProgressEvent) -> None:
        ...


class NoopProgressSink:
    """丢弃全部进度（默认实现，用于"未配置进度输出"的场景）。"""

    def emit(self, event: ProgressEvent) -> None:
        return


class CliProgressSink:
    """把进度打到 stderr 的 CLI 实现（stdout 留给结果，见模块 docstring）。"""

    def emit(self, event: ProgressEvent) -> None:
        # 没有 message 就没有可打印的进度行：逐 token 的流式增量
        # （stage="assistant_delta"）刻意不带 message——它是数据不是进度行（见
        # harness/events.py 的 ProgressBackfill），照打会把 stderr 刷成一片空行。
        # CLI 侧不消费增量（打字机按设计不做，理由见
        # chat.py 里 streaming_enabled 那一处的注释），
        # 因此这里直接跳过；标准进度行（llm / tool / skill 等）照旧。
        if not event.message:
            return
        print(f"[{event.stage}] {event.message}", file=sys.stderr)


class CompositeProgressSink:
    """把一条事件广播给多个 sink（如同时打 CLI 与推给 GUI 事件总线）。"""

    def __init__(self, sinks: list[ProgressSink]) -> None:
        self.sinks = sinks

    def emit(self, event: ProgressEvent) -> None:
        # 顺序调用、不做异常隔离：任一 sink 抛错按调用方语义向上传播，
        # 避免把"进度通道坏了"悄悄掩盖成正常运行。
        for sink in self.sinks:
            sink.emit(event)


def emit_progress(
    sink: ProgressSink | None,
    stage: str,
    message: str,
    detail: dict[str, Any] | None = None,
) -> None:
    """向可选 sink 发一条进度（sink 为 None 时什么都不做）。

    核心逻辑统一走这个函数而不是自己判空，sink 缺省行为只有这一处定义。
    """
    if sink is None:
        return
    sink.emit(ProgressEvent(stage=stage, message=message, detail=detail or {}))
