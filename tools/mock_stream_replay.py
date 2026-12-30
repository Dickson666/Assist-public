"""回放式假流式 WS 服务：零成本、不依赖模型的 GUI 流式冒烟工具。

为什么需要它：前端打字机 / 思考块这类渲染改动**没有自动化测试基建**（仓库没有
vitest / jsdom，也没有无头浏览器），而直接用真实模型冒烟又有两道门槛——要花 API
费用，且思考流只在模型真的下发 `reasoning_content` 时才出现（`config.json` 未显式
开启 reasoning，不保证下发，表现会像"功能没生效"）。本工具在 8877 端口同时提供
最小 REST 面与 `/ws/chat/{conversation_id}`，按脚本回放 `assistant_delta` / `done`
帧序列，于是"思考块出没出、reset 有没有撤泡、done 有没有原地替换、停止有没有留痕"
都能肉眼验证。

用法（两个终端）：
    python tools/mock_stream_replay.py                  # 默认 reasoning 场景
    python tools/mock_stream_replay.py --scenario tool  # reasoning→废文本→reset→真终答
    python tools/mock_stream_replay.py --delay 0.3      # 放慢，便于看打字机节奏
    cd webapp/frontend && npm run dev                   # 浏览器打开 127.0.0.1:5173

验证"停止"时请用默认 `--delay`（0.05）或更大：实测 `--delay 0.01` 时整轮回放会在
stop 帧被处理之前就发完，看起来像"停止不生效"，那是工具的回放节奏问题而非前端行为。

帧形状与 `webapp/backend/app/ws.py` 的输出保持一致。只用于前端冒烟，不参与任何
产品路径；用到 fastapi/uvicorn 属于仓库既有的 webapp 依赖例外区。
"""

from __future__ import annotations

import argparse
import asyncio
from typing import Any

import uvicorn
from fastapi import FastAPI, WebSocket
from fastapi.middleware.cors import CORSMiddleware

REASONING_TEXT = (
    "用户想知道刚才那个改动有没有回归。先确认改动落在哪个函数里，"
    "再看现有测试覆盖了哪些分支，最后决定是补用例还是只跑全量套件。"
)
CONTENT_TEXT = "改动没有引入回归，全量套件 615 项全绿。"
# 刻意与流出的正文不同：用来一眼看出 done 是否用后处理后的权威值做了原地替换。
FINAL_TEXT = "改动没有引入回归：全量 unittest 615 项通过（0 failures / 0 errors）。"


def delta(text: str, *, kind: str = "content", reset: bool = False) -> dict[str, Any]:
    return {
        "type": "assistant_delta",
        "payload": {
            "text": text,
            "kind": kind,
            "reset": reset,
            "repair_attempt": 0,
        },
    }


def chunks(text: str, size: int = 3) -> list[str]:
    return [text[i : i + size] for i in range(0, len(text), size)]


def build_frames(scenario: str) -> list[dict[str, Any]]:
    """按场景拼帧序列；形状与 QueueProgressSink 的输出一致。"""
    reasoning = [delta(chunk, kind="reasoning") for chunk in chunks(REASONING_TEXT)]
    content = [delta(chunk) for chunk in chunks(CONTENT_TEXT)]
    finished = delta("", kind="finished")
    done = {
        "type": "done",
        "payload": {
            "ok": True,
            "final_response": FINAL_TEXT,
            "selected_tools": ["file_read"],
            "tool_calls": [],
            "stop_reason": "final_response",
        },
    }

    if scenario == "tool":
        # 工具轮：先流出一段文本，决策却是调工具 → 后端会补 reset 回撤，
        # 前端应把半截气泡（含思考块）整块撤掉，再重新起泡。
        return (
            reasoning
            + [delta("我打算先读文件看看。")]
            + [delta("", reset=True), delta("", kind="finished")]
            + content
            + [finished, done]
        )
    return reasoning + content + [finished, done]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="回放式假流式 WS 服务（前端冒烟用）")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8877)
    parser.add_argument(
        "--scenario",
        default="reasoning",
        choices=["reasoning", "tool"],
        help="reasoning：思考流 + 正文 + done；tool：含 reset 回撤的工具轮",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=0.05,
        help="每帧间隔秒数（调大便于观察打字机节奏）",
    )
    return parser.parse_args()


args = parse_args()
app = FastAPI(title="mock stream replay")
# 前端 dev server 跑在 5173、这里在 8877，属于跨源请求，必须放行。
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health")
async def health() -> dict[str, Any]:
    return {"ok": True}


@app.get("/api/conversations")
async def list_conversations() -> dict[str, Any]:
    return {"conversations": []}


@app.get("/api/conversations/{conversation_id}")
async def get_conversation(conversation_id: str) -> dict[str, Any]:
    # 历史恒为空：思考流本就不持久化，冒烟时不必伪造历史。
    return {"messages": []}


@app.get("/api/pending")
async def list_pending() -> dict[str, Any]:
    return {"pending": []}


@app.get("/api/modes")
async def list_modes() -> dict[str, Any]:
    return {"default": "", "modes": []}


@app.get("/api/cost/summary")
async def cost_summary() -> dict[str, Any]:
    return {
        "requests": 0,
        "input_tokens": 0,
        "output_tokens": 0,
        "total_tokens": 0,
        "total_cost": "0",
    }


@app.get("/api/traces")
async def list_traces() -> dict[str, Any]:
    return {"traces": []}


@app.websocket("/ws/chat/{conversation_id}")
async def chat_websocket(websocket: WebSocket, conversation_id: str) -> None:
    await websocket.accept()
    await websocket.send_json(
        {"type": "session_ready", "payload": {"conversation_id": conversation_id}}
    )
    frames = build_frames(args.scenario)
    # 收/发分离（与真后端同构）：单条 WebSocket 只能有一个接收者，所以收循环
    # 独占 receive_json，把用户消息转投队列；主循环专管回放。这样"生成中点停止"
    # 才有机会被处理——stop 只置标志，主循环在帧与帧之间（asyncio.sleep 让步点）看到它。
    incoming: asyncio.Queue = asyncio.Queue()
    stop = asyncio.Event()

    async def receive_messages() -> None:
        try:
            while True:
                data = await websocket.receive_json()
                if data.get("type") == "stop":
                    stop.set()
                    continue
                await incoming.put(data)
        except Exception:
            await incoming.put(None)  # 断连哨兵，让主循环自然退出

    receiver = asyncio.create_task(receive_messages())
    try:
        while True:
            message = await incoming.get()
            if message is None:
                break
            if message.get("type") != "user_message":
                continue
            stop.clear()
            interrupted = False
            for frame in frames:
                if stop.is_set():
                    interrupted = True
                    break
                await asyncio.sleep(args.delay)
                await websocket.send_json(frame)
            if interrupted:
                await websocket.send_json(
                    {"type": "stopped", "payload": {"message": "已停止生成。"}}
                )
    finally:
        receiver.cancel()


if __name__ == "__main__":
    print(
        f"mock 流式回放已启动：ws://{args.host}:{args.port}/ws/chat/<id>"
        f"（场景 {args.scenario}，每帧 {args.delay}s）"
    )
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")
