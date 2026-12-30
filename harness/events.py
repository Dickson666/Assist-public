"""harness 事件 → trace / progress 精细回填（M4）。

LoopEngine 在运行中经 event_sink 发出 LoopEvent（llm_start / llm_end /
decision / permission_request / tool_start / tool_end / verification，编码见
harness.protocol；另有一个 sink-only 的 llm_delta 流式增量事件，P1 起由
ProgressBackfill 转成 assistant_delta 阶段，见下）。
（`context_compacted` 曾在此清单里，但其已于 2026-10 下线——protocol 已无该常量、
本模块也不再 import，轮内不再有压缩点，压缩只在记录层。）
本模块把这些纯循环观测路由到上层：

- TraceBackfill：按事件累积 LLM 决策明细与工具执行明细（带 step / ts /
  成功状态），run 结束后合并进 AgentTrace 再落盘——替代此前只在 run 结束
  后粗粒度回填 final_response / stop_reason / tool_calls 的做法；
- ProgressBackfill：把 llm / tool / permission 事件转成 ProgressEvent，
  让 CLI / GUI 在循环进行中就能看到实时进度；工具起止另发 **message 为空的
  结构化事件**（stage=`tool_call_start` / `tool_call_end`），携带模型下发的
  真实参数与工具的完整结果 / 失败原因 / 退出码——CLI 按行打印的 sink 会
  跳过空 message 事件（行为不变），GUI 的 ws 层把它们升格为专用事件；
- HarnessEventRouter：组合两者，作为单个 event_sink 注入 HarnessRunner。

边界：本模块只做观测路由，不修改 LoopEngine 语义；不 import chat /
agent.runner；事件源（LoopEngine）在 loop.py，事件编码在 protocol.py。
"""

from __future__ import annotations

from typing import Any

from agent.progress import ProgressEvent, ProgressSink
from agent.trace import AgentTrace
from harness.protocol import (
    EVENT_DECISION,
    EVENT_LLM_DELTA,
    EVENT_LLM_END,
    EVENT_LLM_START,
    EVENT_PERMISSION_REQUEST,
    EVENT_TOOL_END,
    EVENT_TOOL_START,
    EVENT_VERIFICATION,
    LoopEvent,
)


def _as_int(value: Any) -> int | None:
    """把事件负载里的退出码归一成 int（取不到 / 非数字 / bool 一律 None）。

    bool 是 int 的子类，`exit_code: true` 必须不当成 1；字符串 "0" 之类的
    宽松转换只为容忍旧记录，真实发射方（loop.py `_exit_code_of`）已保证是 int。
    """
    if value is None or isinstance(value, bool):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


class TraceBackfill:
    """把 LoopEvent 流累积成 AgentTrace 的精细回填数据（EventSink 兼容）。

    用法：作为 event_sink 传给 LoopEngine / HarnessRunner，run 结束后调用
    apply_to_trace(trace) 把事件明细合并进 AgentTrace。
    """

    def __init__(self) -> None:
        # llm_decisions 同时收 llm_end 与 decision 两类事件（一次决策两行），
        # 便于事后还原“问了几次模型、每次产出什么”。
        self.llm_decisions: list[dict[str, Any]] = []
        self.tool_calls: list[dict[str, Any]] = []
        self.permission_requests: list[dict[str, Any]] = []
        # tool_start 先暂存，等对应的 tool_end 到了再合成一条带起止时间的记录；
        # key 用 tool_call_id，因此同一步内的多个工具调用不会互相覆盖。
        self._tool_start: dict[str, dict[str, Any]] = {}

    def __call__(self, event: LoopEvent) -> None:
        """逐事件累积（与 LoopEngine._emit 的 event_sink 签名一致）。

        只收“能构成 trace 明细”的事件：llm_start / verification 不进 trace
        （它们只对实时进度有意义，llm_end 与 decision 已经把决策记全了）；
        llm_delta（P1 流式增量）同样不进 trace——trace 记决策不记 token。
        未知 kind 一律静默忽略，这样以后新增事件不会破坏本层。
        """
        if event.kind == EVENT_LLM_END:
            self.llm_decisions.append(
                {
                    "step": event.step,
                    "repair_attempt": int(event.payload.get("repair_attempt") or 0),
                    "content_length": int(event.payload.get("content_length") or 0),
                    "ts": event.ts,
                }
            )
        elif event.kind == EVENT_DECISION:
            self.llm_decisions.append(
                {
                    "step": event.step,
                    "repair_attempt": int(event.payload.get("repair_attempt") or 0),
                    "kind": str(event.payload.get("kind") or ""),
                    "request_count": int(event.payload.get("request_count") or 0),
                    "ts": event.ts,
                }
            )
        elif event.kind == EVENT_TOOL_START:
            tool_call_id = str(event.payload.get("tool_call_id") or "")
            self._tool_start[tool_call_id] = {
                "tool_name": str(event.payload.get("tool_name") or ""),
                "step": event.step,
                "ts": event.ts,
            }
        elif event.kind == EVENT_TOOL_END:
            tool_call_id = str(event.payload.get("tool_call_id") or "")
            start = self._tool_start.pop(tool_call_id, {})
            self.tool_calls.append(
                {
                    "tool_name": str(event.payload.get("tool_name") or ""),
                    "tool_call_id": tool_call_id,
                    "step": event.step,
                    "success": bool(event.payload.get("success")),
                    "start_ts": start.get("ts"),
                    "end_ts": event.ts,
                }
            )
        elif event.kind == EVENT_PERMISSION_REQUEST:
            self.permission_requests.append(
                {
                    "step": event.step,
                    "tool_name": str(event.payload.get("tool_name") or ""),
                    "reason": str(event.payload.get("reason") or ""),
                    "ts": event.ts,
                }
            )

    def apply_to_trace(self, trace: AgentTrace) -> None:
        """把累积的事件明细合并进 AgentTrace（不覆盖已有粗粒度字段）。

        llm_decisions 直接追加；tool_calls 按 request_id 把事件级
        step / ts / success 补充进已有条目（旧壳条目没有 request_id 时按
        tool_call_id 匹配），未匹配的事件条目追加在末尾。
        """
        trace.llm_decisions.extend(self.llm_decisions)
        by_id: dict[str, dict[str, Any]] = {}
        for item in trace.tool_calls:
            key = str(item.get("request_id") or item.get("tool_call_id") or "")
            if key:
                by_id[key] = item
        for entry in self.tool_calls:
            key = entry.get("tool_call_id") or ""
            existing = by_id.get(key)
            if existing is not None:
                existing["step"] = entry.get("step")
                existing["success"] = entry.get("success")
                existing["start_ts"] = entry.get("start_ts")
                existing["ts"] = entry.get("end_ts")
            else:
                trace.tool_calls.append(dict(entry))


class ProgressBackfill:
    """把 LoopEvent 转成 ProgressEvent 实时进度（EventSink 兼容）。"""

    def __init__(self, sink: ProgressSink | None = None) -> None:
        self.sink = sink

    def __call__(self, event: LoopEvent) -> None:
        """把事件转成人类可读进度；未注入 sink 时整体空转。"""
        if self.sink is None:
            return
        if event.kind == EVENT_LLM_START:
            self.sink.emit(
                ProgressEvent(
                    stage="llm",
                    message=f"正在调用模型（第 {event.step} 步）",
                    detail={"step": event.step},
                )
            )
        elif event.kind == EVENT_DECISION:
            self.sink.emit(
                ProgressEvent(
                    stage="llm",
                    message=f"模型决策：{event.payload.get('kind') or ''}",
                    detail={
                        "step": event.step,
                        "request_count": event.payload.get("request_count"),
                    },
                )
            )
        elif event.kind == EVENT_LLM_DELTA:
            # 流式增量（P1）：原样携带给打字机类消费者，不做人类可读转写。
            # message 刻意留空——逐 token 文本不是"进度行"，进 message 会被
            # CliProgressSink 这类按行打印的 sink 刷屏；文本一律走 detail.text。
            self.sink.emit(
                ProgressEvent(
                    stage="assistant_delta",
                    message="",
                    detail={
                        "kind": str(event.payload.get("kind") or ""),
                        "text": str(event.payload.get("text") or ""),
                        "reset": bool(event.payload.get("reset")),
                        "repair_attempt": int(
                            event.payload.get("repair_attempt") or 0
                        ),
                    },
                )
            )
        elif event.kind == EVENT_TOOL_START:
            self.sink.emit(
                ProgressEvent(
                    stage="tool",
                    message=f"执行工具 {event.payload.get('tool_name') or ''}",
                    detail={
                        "step": event.step,
                        "tool_call_id": event.payload.get("tool_call_id"),
                    },
                )
            )
            # 结构化事件（message 刻意留空，CliProgressSink 按“没有 message 就
            # 不打印”跳过它）：真实参数只走这一条。stage 用专用名而不是继续
            # 塞进 `tool`，是为了让消费方能按事件类型而不是按字段猜用途——
            # webapp 的 ws.py 早就有把这两个 stage 升格为 tool_call_start /
            # tool_call_end 事件的分支（2026-10 前不可达，因为没有任何发送方），
            # 前端 useChat.ts / ToolCallCard.tsx 也一直在等这两个事件。
            self.sink.emit(
                ProgressEvent(
                    stage="tool_call_start",
                    message="",
                    detail={
                        "step": event.step,
                        "tool_name": str(event.payload.get("tool_name") or ""),
                        "tool_call_id": event.payload.get("tool_call_id"),
                        "arguments": event.payload.get("arguments") or {},
                    },
                )
            )
        elif event.kind == EVENT_TOOL_END:
            tool_name = str(event.payload.get("tool_name") or "")
            success = bool(event.payload.get("success"))
            exit_code = _as_int(event.payload.get("exit_code"))
            # 成败以 exit_code 为准（有退出码时）：命令类工具非零退出也报
            # success=True（失败信息在 exit_code/stderr 里），只看 success 会把
            # 跑挂的命令显示成“完成”。没有退出码的工具退回 success 语义。
            ok = (
                success and exit_code in (None, 0)
                if exit_code is not None
                else success
            )
            tail = f"（exit {exit_code}）" if exit_code is not None else ""
            self.sink.emit(
                ProgressEvent(
                    stage="tool",
                    message=f"工具 {tool_name} {'完成' if ok else '失败'}{tail}",
                    detail={
                        "step": event.step,
                        "success": success,
                        "exit_code": exit_code,
                    },
                )
            )
            # 结构化事件（同为 message 空载）：真实结果 / 失败原因 / 退出码走
            # 这条，GUI 工具卡片据此渲染“输入 → 输出 + 成败效果”。content 是
            # 未经上下文预算截断的原文（截断只作用于回灌模型的那份）。
            self.sink.emit(
                ProgressEvent(
                    stage="tool_call_end",
                    message="",
                    detail={
                        "step": event.step,
                        "tool_name": tool_name,
                        "tool_call_id": event.payload.get("tool_call_id"),
                        "success": success,
                        "content": str(event.payload.get("content") or ""),
                        "error": str(event.payload.get("error") or ""),
                        "exit_code": exit_code,
                        "content_chars": int(event.payload.get("content_chars") or 0),
                        "truncated": bool(event.payload.get("truncated")),
                    },
                )
            )
        elif event.kind == EVENT_PERMISSION_REQUEST:
            self.sink.emit(
                ProgressEvent(
                    stage="permission",
                    message=(
                        f"工具 {event.payload.get('tool_name') or ''} 需要确认："
                        f"{event.payload.get('reason') or ''}"
                    ),
                    detail={"step": event.step},
                )
            )
        elif event.kind == EVENT_VERIFICATION:
            self.sink.emit(
                ProgressEvent(
                    stage="verification",
                    message=(
                        f"工具 {event.payload.get('tool_name') or ''} 未通过验证："
                        f"{event.payload.get('reason') or ''}"
                    ),
                    detail={
                        "step": event.step,
                        "attempt": event.payload.get("attempt"),
                    },
                )
            )


class HarnessEventRouter:
    """组合观测器：一个 event_sink 同时喂 TraceBackfill 与 ProgressBackfill。

    LoopEngine 只接受**单个** event_sink，所以组合只能发生在这里；`apply_to_trace`
    转发给 trace 侧，进度侧不需要收尾动作。注入本对象后，循环内部完全不需要知道
    trace / progress 的存在。
    """

    def __init__(self, *, progress_sink: ProgressSink | None = None) -> None:
        self.trace_backfill = TraceBackfill()
        self.progress_backfill = ProgressBackfill(progress_sink)

    def __call__(self, event: LoopEvent) -> None:
        self.trace_backfill(event)
        self.progress_backfill(event)

    def apply_to_trace(self, trace: AgentTrace) -> None:
        self.trace_backfill.apply_to_trace(trace)
