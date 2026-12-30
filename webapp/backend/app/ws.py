"""WebSocket 路由 `/ws/chat/{conversation_id}`：把同步的一轮 Agent 跑成事件流。

为什么要这一层：`AgentService.chat()` 是**同步阻塞**的（LoopEngine 里全是
同步 LLM / 工具调用），而 WebSocket 是异步的。桥接方式是固定的三段式：

1. `asyncio.to_thread(run_chat)` 把整轮丢到工作线程；
2. 线程里的 `QueueProgressSink` 把进度事件推进一个**线程安全的
   `queue.Queue`**（`asyncio.Queue` 不能跨线程 put）；
3. 事件循环用 `run_in_executor(..., events.get, True, 0.2)` 以 0.2 秒超时轮询
   该队列，拿到就 `send_json`，超时就回头检查任务是否已结束或用户是否按了停止。

轮询超时是刻意的：需要它同时感知「任务已结束但队列空」（`task.done()`）与
「用户点了停止」（`stop_requested`）两种终止条件，纯阻塞 `get()` 会卡死。

客户端事件形态为 `{"type": ..., "payload": {...}}`，类型有
`session_ready` / `progress` / `assistant_delta`（P2 流式增量，
`agent.streaming_enabled` 开启时才有）/ `tool_call_start` / `tool_call_end`
（工具卡片：真实参数 / 完整结果 / 失败原因 / 退出码，见 QueueProgressSink）/
`done` / `error` / `stopped`。
"""

from __future__ import annotations

import asyncio
import queue
import threading

from agent.progress import ProgressEvent
from fastapi import APIRouter, WebSocket, WebSocketDisconnect


class QueueProgressSink:
    """ProgressSink 实现：把 Agent 侧进度搬到跨线程队列（不直接碰 WebSocket）。

    之所以不在这里直接发送，是因为 emit 发生在**工作线程**里，而发送必须在
    事件循环里做；中间隔一个 `queue.Queue` 是两个线程唯一安全的交接方式。
    """

    def __init__(self, events: queue.Queue) -> None:
        self.events = events

    def emit(self, event: ProgressEvent) -> None:
        """按 stage 分派：流式增量与工具起止升格为独立事件类型，其余走 progress。

        `tool_call_start` / `tool_call_end`（2026-10 接线）：由
        `harness/events.py` 的 ProgressBackfill 在每条 tool_start / tool_end
        事件时**额外**发送（message 留空，所以 CLI 的按行 sink 看不到它们），
        detail 里带模型下发的真实参数 / 工具的完整结果 / 失败原因 / 退出码。
        本分支把整个 detail 摊平成 payload（`tool_name` 冗余一份到顶层），
        前端据此渲染工具卡片——此前这条分支没有任何发送方，工具卡片的参数与
        输出因此恒为空。注意 exit_code 才是命令类工具的成败判据：工具自身
        没抛异常时 `success` 仍为 true。

        `assistant_delta`（P2）：harness 流式增量（`agent.streaming_enabled`
        开启时由 ProgressBackfill 转来）。reasoning / finished 等增量也原样
        透传，前端只消费 content 与 reset、其余忽略——协议前向兼容，为 P3 的
        思考流展示留位。这里保持"一条增量一个事件"，合流节流由下方发送循环的
        排水合并负责（P3）：实测真实网络节奏下队列不积压、合并是空操作，
        它只在供应方成批交付时削峰。
        """
        if event.stage == "assistant_delta":
            self.events.put(
                {
                    "type": "assistant_delta",
                    "payload": {
                        "text": str(event.detail.get("text") or ""),
                        "kind": str(event.detail.get("kind") or ""),
                        "reset": bool(event.detail.get("reset")),
                        "repair_attempt": int(
                            event.detail.get("repair_attempt") or 0
                        ),
                    },
                }
            )
            return

        if event.stage in {"tool_call_start", "tool_call_end"}:
            self.events.put(
                {
                    "type": event.stage,
                    "payload": {
                        # 冗余一份 tool_name 到顶层：前端按事件类型分派时不必
                        # 再下钻 detail，两种取法都能拿到同一个值。
                        "tool_name": event.detail.get("tool_name", ""),
                        **event.detail,
                    },
                }
            )
            return

        self.events.put(
            {
                "type": "progress",
                "payload": {
                    "stage": event.stage,
                    "message": event.message,
                    "detail": event.detail,
                },
            }
        )


# 一次排水最多取走多少条事件：只是兜底，防止极端情况下排水循环一直有新事件
# 可取而饿死发送循环。正常速率下取到的条数远小于它。
MAX_DRAIN_EVENTS = 64


def coalesce_pending_events(pending: list[dict]) -> list[dict]:
    """把一次排水取到的事件按序整理，相邻同类增量合并成一帧（P3 合流节流）。

    原则是**只并相邻、绝不跨界**：reset 必须排在被作废文本之后、终止事件必须
    最后送达，所以遇到 reset、非 `assistant_delta` 事件或终止事件就切断合并段，
    顺序原样保持。payload 形状不变（仍是 text/kind/reset/repair_attempt），
    前端零改动。

    实测（400 个增量一轮）：真实网络节奏下每批只取到 1 条，本函数是空操作
    （帧数不变、首帧延迟不变）；供应方成批交付时 401 帧 → 8 帧。
    """
    merged: list[dict] = []
    for event in pending:
        previous = merged[-1] if merged else None
        if previous is not None and previous.get("type") == "assistant_delta" and (
            event.get("type") == "assistant_delta"
        ):
            prev_payload = previous.get("payload") or {}
            payload = event.get("payload") or {}
            if (
                not prev_payload.get("reset")
                and not payload.get("reset")
                and prev_payload.get("kind") == payload.get("kind")
                and prev_payload.get("repair_attempt")
                == payload.get("repair_attempt")
            ):
                # 不改原 dict：队列里的事件可能还被别处持有引用。
                merged[-1] = {
                    "type": "assistant_delta",
                    "payload": {
                        **prev_payload,
                        "text": f"{prev_payload.get('text') or ''}"
                        f"{payload.get('text') or ''}",
                    },
                }
                continue
        merged.append(event)
    return merged


router = APIRouter()


@router.websocket("/ws/chat/{conversation_id}")
async def chat_websocket(websocket: WebSocket, conversation_id: str) -> None:
    """一条连接 = 一个会话；连接内可连续发多轮 `user_message`。

    收与发分成两条独立通路：`receive_messages()` 作为后台任务专管收（它必须在
    发送阻塞时也能读到 `stop`），主循环专管发。这样「用户在生成过程中按停止」
    才有机会被处理——否则主循环一直卡在等事件上，永远看不到停止指令。
    """
    await websocket.accept()
    service = websocket.app.state.agent_service
    # 先回一句 session_ready，让前端确定连接真的建立了（而不是只有 TCP 握手）。
    await websocket.send_json(
        {
            "type": "session_ready",
            "payload": {"conversation_id": conversation_id},
        }
    )

    incoming: asyncio.Queue = asyncio.Queue()
    # 停止标志独立于队列：停止是「控制信号」，不该和用户消息抢同一条队列的顺序。
    stop_requested = asyncio.Event()

    async def receive_messages() -> None:
        """收循环：`stop` 就地处理，其余消息转投 `incoming`。

        断连时投一个 None 作为哨兵，让主循环自然退出，而不是靠取消去打断它。
        """
        try:
            while True:
                data = await websocket.receive_json()
                if data.get("type") == "stop":
                    # 置位 service 侧的 cancel_event，并置位本连接的标志让发送循环
                    # 立刻收尾。cancel_event 会经 run_turn 注入 harness 循环，在
                    # 「步与步之间」生效：命中后不再发起新的 LLM / 工具调用；
                    # 已经发出的那一次调用仍会跑完（工具执行中途无法安全打断），
                    # 被取消的轮按 status=aborted 落盘（见 docs/development-progress.md）。
                    service.request_stop(conversation_id)
                    stop_requested.set()
                    continue
                await incoming.put(data)
        except WebSocketDisconnect:
            await incoming.put(None)

    receiver_task = asyncio.create_task(receive_messages())

    try:
        while True:
            data = await incoming.get()
            if data is None:
                break
            # 只认 user_message，未知类型静默忽略：协议向前兼容，前端多发
            # 一种控制帧不应该让连接断开。
            if data.get("type") != "user_message":
                continue

            message = str(data.get("content") or "").strip()
            if not message:
                # 空消息不进 Agent（会白烧一次 LLM 调用），就地回错误继续等下一条。
                await websocket.send_json(
                    {"type": "error", "payload": {"message": "消息不能为空。"}}
                )
                continue

            stop_requested.clear()
            events: queue.Queue = queue.Queue()
            progress_sink = QueueProgressSink(events)
            # begin_run 与 end_run 必须成对：cancel_event 按 conversation_id 登记，
            # 是 request_stop 唯一能找到工作线程的抓手。
            cancel_event: threading.Event = service.begin_run(conversation_id)
            loop = asyncio.get_running_loop()
            regenerate = bool(data.get("regenerate"))
            # 多模式（M3）：控制帧可带 "mode" 指定本轮模式（缺省沿用该会话上次选择）；
            # 未知模式名由 service.chat 回 ok=False，走下面的 error 事件分支。
            raw_mode = data.get("mode")
            mode = (
                raw_mode.strip()
                if isinstance(raw_mode, str) and raw_mode.strip()
                else None
            )

            def run_chat() -> None:
                """工作线程体：跑完（或失败）后往队列里投**终止事件**。

                终止事件（done / error / stopped）是发送循环的退出条件之一，
                因此三条路径都必须保证恰好投一个：漏投会让发送循环只能靠
                0.2 秒轮询 + `task.done()` 兜底，看起来像卡住。
                """
                try:
                    result = service.chat(
                        conversation_id,
                        message,
                        progress_sink=progress_sink,
                        cancel_event=cancel_event,
                        regenerate=regenerate,
                        mode=mode,
                    )
                    if result.get("cancelled"):
                        events.put(
                            {
                                "type": "stopped",
                                "payload": {"message": "已停止生成。"},
                            }
                        )
                    else:
                        events.put({"type": "done", "payload": result})
                except Exception as exc:
                    # 线程里的异常无法回传事件循环，只能降级成一条 error 事件；
                    # 不在这里兜住就会静默丢掉（线程异常不会中断 asyncio）。
                    events.put(
                        {"type": "error", "payload": {"message": str(exc)}}
                    )
                finally:
                    # 无论成败都要注销 cancel 事件，否则字典会随会话数无限增长。
                    service.end_run(conversation_id)

            task = asyncio.create_task(asyncio.to_thread(run_chat))

            while True:
                if stop_requested.is_set():
                    # 用户已按停止：立刻回 stopped 并退出等待。工作线程不会被
                    # 强行中断——cancel 在「步与步之间」生效：已发出的那一次
                    # 调用会跑完，随后本轮提前收尾（STOP_CANCELLED，轮落盘为
                    # aborted）；这里只是不再把这一轮的后续事件转发给前端。
                    await websocket.send_json(
                        {
                            "type": "stopped",
                            "payload": {"message": "已停止生成。"},
                        }
                    )
                    break
                try:
                    # run_in_executor + 0.2s 超时 = 非阻塞地读线程安全队列；
                    # 不能用 asyncio.Queue，因为生产者在别的线程里。
                    event = await loop.run_in_executor(
                        None,
                        events.get,
                        True,
                        0.2,
                    )
                except queue.Empty:
                    if task.done():
                        break
                    continue

                # 排水合并（P3）：拿到一条后顺手把队列里**已经到达**的事件一起取走，
                # 由 coalesce_pending_events 合并成尽量少的帧再发。刻意不引入定时器
                # 或字符阈值——无间隔的阻塞 get 在有数据时立即返回，首帧延迟不受影响；
                # 实测真实网络节奏下每批只取到 1 条（等于没合并），只有成批交付时才削峰。
                pending = [event]
                while len(pending) < MAX_DRAIN_EVENTS:
                    try:
                        pending.append(events.get_nowait())
                    except queue.Empty:
                        break

                terminated = False
                for outgoing in coalesce_pending_events(pending):
                    await websocket.send_json(outgoing)
                    # 终止事件即本轮结束；连接保持打开，等下一条 user_message。
                    if outgoing["type"] in {"done", "error", "stopped"}:
                        terminated = True
                        break
                if terminated:
                    break

            # 线程已经投完终止事件，这里只做汇合，避免线程泄漏到下一轮。
            await task
    except WebSocketDisconnect:
        # 断连也要通知停止：否则工作线程会继续烧 token 直到自然结束。
        service.request_stop(conversation_id)
    finally:
        receiver_task.cancel()
