"""FastAPI 应用入口：lifespan 装配 `AgentService`，其余全是薄路由。

职责与边界：
- **唯一的进程级单例**是 `app.state.agent_service`（在 lifespan 里构造一次）：
  它持有 LLM 客户端、ToolRegistry、CostTracker、会话 store 与暂停现场注册表。
  路由一律 `app.state.agent_service` 取用，不自己做缓存；
- 本模块只暴露同步的 HTTP 面（会话 CRUD、pending 确认、trace/cost、上传），
  实时对话走 `ws.py` 的 WebSocket，管理后台路由在 `admin.py`；
- 依赖第三方是**这个子系统**的特权（FastAPI / pydantic / uvicorn）。主 CLI
  与 harness 只用标准库，因此本文件永远不能被 `chat.py` 或 `web/server.py`
  反向 import（见 AGENTS.md 第三节）。

lifespan 放在 `yield` 之前构造服务是有意的：把「加载配置 + 建 LLM 客户端 +
装载注册表」的失败暴露在启动阶段（进程起不来），而不是等到第一个用户请求
才 500——那时代码已经深陷请求栈，错误信息很难读。
"""

from __future__ import annotations

from contextlib import asynccontextmanager
import uuid
import tempfile
import threading
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel

from config import load_config
from voice_host import TtsProcess, VoiceHostError

from .admin import router as admin_router
from .models import router as models_router
from .service import AgentService
from .ws import router as ws_router

# 常驻 TTS 进程（voice 模式下复用，避免每次冷加载）
_tts_process: TtsProcess | None = None
_tts_lock = threading.Lock()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """启动时装配 `AgentService` 并挂到 `app.state`；这里没有需要释放的资源。"""
    app.state.agent_service = AgentService()
    yield


app = FastAPI(title="My Assist Agent GUI", lifespan=lifespan)
# CORS 全开放：Vite dev server 与后端分属 5173 / 8877 两个端口，属跨源。
# 这是本地开发配置，服务本身也不做鉴权（默认只绑 127.0.0.1），
# 若要把后端暴露到局域网，这两件事必须一起收紧。
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)
app.include_router(ws_router)
app.include_router(admin_router)
app.include_router(models_router)


def _new_conversation_id() -> str:
    """新会话 id：32 位 hex。

    用随机 id 而不是自增序号，是因为会话记录文件（`ConversationLog`）与
    LoopState 都按 id 命名/索引，随机 id 不会因重启而撞车。
    """
    return uuid.uuid4().hex


class RenameConversationRequest(BaseModel):
    """重命名请求体。"""

    title: str


class CostBudgetRequest(BaseModel):
    """成本预算请求体；`None` 表示清除预算（回到「只看花费不限额」）。"""

    budget: float | None = None


class ImageUploadRequest(BaseModel):
    """图片上传请求体：文件名 + base64 内容（不走 multipart，前端已持有 FileReader）。"""

    filename: str
    data_base64: str

class TtsSpeakRequest(BaseModel):
    text: str


@app.get("/api/health")
async def health() -> dict:
    """探活：前端启动时用它判断后端是否就绪。"""
    return {"ok": True, "service": "agent-gui"}


@app.get("/api/modes")
async def modes() -> dict:
    """agent 模式清单（名称 + 工具数 + 默认模式）。

    模式是**每会话**的设置项：对话时经 WebSocket 控制帧的 `mode` 字段切换
    （见 `ws.py`），这里只提供清单供前端渲染选择器。
    """
    service = app.state.agent_service
    return service.list_modes()


@app.get("/api/conversations")
async def conversations() -> dict:
    """会话列表（按最近活跃倒序），只回元数据、不带消息体。"""
    service = app.state.agent_service
    items = []
    for conversation in service.conversations.list():
        items.append(
            {
                "id": conversation.id,
                "title": conversation.title,
                "created_at": conversation.created_at,
                "updated_at": conversation.updated_at,
                "message_count": conversation.message_count,
            }
        )
    return {"conversations": items}


@app.post("/api/conversations")
async def create_conversation() -> dict:
    """建一个空会话并回它的元数据。

    刻意**不**在这里调 `get_or_create` 之外的逻辑：会话记录文件与 memory 都
    是首次发消息时才惰性建立的（见 `AgentService._get_memory`），
    因此「建了但没聊」不会留下空文件。
    """
    service = app.state.agent_service
    conversation = service.conversations.get_or_create(_new_conversation_id())
    return {
        "id": conversation.id,
        "title": conversation.title,
        "created_at": conversation.created_at,
        "updated_at": conversation.updated_at,
        "message_count": conversation.message_count,
    }


@app.get("/api/conversations/{conversation_id}")
async def conversation_messages(conversation_id: str) -> dict:
    """回某会话的展示消息流（未知 id 会被 store 建成空会话，故不会 404）。"""
    service = app.state.agent_service
    return {
        "conversation_id": conversation_id,
        "messages": service.conversation_messages(conversation_id),
    }


@app.patch("/api/conversations/{conversation_id}")
async def rename_conversation(
    conversation_id: str,
    request: RenameConversationRequest,
) -> dict:
    """重命名；空标题是客户端输入问题，回 400。"""
    service = app.state.agent_service
    try:
        return service.rename_conversation(conversation_id, request.title)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.delete("/api/conversations/{conversation_id}")
async def delete_conversation(conversation_id: str) -> dict:
    """删会话；store 返回 False（本就不存在）时回 404。

    注意这里只删 GUI 的会话元数据与消息回显，**不会**删 `ConversationLog`
    落盘的 jsonl，也不会清理 LoopState——那两处要保留给 trace/恢复使用。
    """
    service = app.state.agent_service
    if not service.delete_conversation(conversation_id):
        raise HTTPException(status_code=404, detail="会话不存在。")
    return {"ok": True}


@app.get("/api/pending")
async def pending_actions() -> dict:
    """待确认项（工具需确认的 approval 与步数上限的 continuation 两类）。"""
    service = app.state.agent_service
    return {"pending": service.list_pending()}


@app.post("/api/pending/{action_id}/confirm")
async def confirm_pending(action_id: str) -> dict:
    """确认并续跑：进程内恢复或按 LoopState 快照重建（不重问模型）。"""
    service = app.state.agent_service
    try:
        return service.confirm_pending(action_id)
    except (KeyError, ValueError) as exc:
        # KeyError = 找不到/已过期；ValueError = 状态不是 pending。对客户端
        # 都是「这个 id 现在不能确认」，统一 404。
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/api/pending/{action_id}/reject")
async def reject_pending(action_id: str) -> dict:
    """拒绝并丢弃现场（状态改 rejected，不执行任何工具）。"""
    service = app.state.agent_service
    try:
        return service.reject_pending(action_id)
    except (KeyError, ValueError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/api/traces")
async def traces(limit: int = 20) -> dict:
    """最近若干条 trace；limit 在这里夹到 1..100（与 admin 导出的 1..1000 不同）。"""
    service = app.state.agent_service
    return {"traces": service.recent_traces(limit=min(max(limit, 1), 100))}


@app.get("/api/cost/summary")
async def cost_summary() -> dict:
    """进程内 CostTracker 的累计统计（与 `/api/admin/usage` 的落盘聚合口径不同）。"""
    service = app.state.agent_service
    return service.cost_summary()


@app.get("/api/cost/balance")
async def cost_balance() -> dict:
    """成本悬浮窗数据：花费、预算、余额 + 按模型 / 类型明细与趋势。"""
    service = app.state.agent_service
    return service.cost_balance()


@app.patch("/api/cost/balance")
async def set_cost_budget(request: CostBudgetRequest) -> dict:
    """设置预算（回写 AdminStore），返回更新后的余额视图。

    RPC 风格：改了预算就把整份余额视图回给前端，省掉一次往返。
    """
    service = app.state.agent_service
    try:
        return service.set_cost_budget(request.budget)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/cost/deepseek_balance")
async def deepseek_balance() -> dict:
    """查询 DeepSeek 账户真实余额（外部 HTTP，失败以 available=false 表达）。"""
    service = app.state.agent_service
    return service.deepseek_balance()


@app.post("/api/uploads")
async def upload_image(request: ImageUploadRequest) -> dict:
    """上传图片（base64）供 `image_view` 工具使用；格式/大小校验失败回 400。"""
    service = app.state.agent_service
    try:
        return service.upload_image(request.filename, request.data_base64)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/uploads/{name}")
async def uploaded_file(name: str) -> FileResponse:
    """按文件名回图片字节（`image_view` 拿到的相对路径即指向这里）。

    路径拼接与越界判定在 `AgentService.uploaded_image_path`，本层只把
    「不存在/越界」的 KeyError 翻成 404。
    """
    service = app.state.agent_service
    try:
        path = service.uploaded_image_path(name)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return FileResponse(path)


@app.post("/api/tts/start")
async def tts_start() -> dict:
    """启动常驻 TTS 进程，voice 模式切换时后台预热。"""
    global _tts_process
    with _tts_lock:
        if _tts_process is not None and _tts_process.is_running:
            return {"ok": True, "started": False, "message": "已在运行"}
        cfg = load_config()
        tts_python = getattr(cfg.voice, "tts_python", "")
        tts_config = getattr(cfg.voice, "tts_config", "")
        if not tts_python or not tts_config:
            raise HTTPException(status_code=503, detail="voice TTS 未配置")
        try:
            _tts_process = TtsProcess(
                python=str(tts_python),
                config_path=str(tts_config),
                startup_timeout_s=getattr(cfg.voice, "tts_startup_timeout_s", 180.0),
                synth_timeout_s=getattr(cfg.voice, "tts_synth_timeout_s", 180.0),
            )
            _tts_process.start()
            ready = _tts_process.wait_ready(timeout=180)
            if not ready:
                raise VoiceHostError("TTS 启动超时")
            # 关闭自动播放，避免与前端二次播放冲突；我们只做合成落盘，前端播放
            try:
                # 发送 :play off 命令到交互进程
                proc = _tts_process._proc
                if proc and proc.stdin:
                    proc.stdin.write(":play off\n")
                    proc.stdin.flush()
            except Exception:
                pass
            return {"ok": True, "started": True}
        except Exception as exc:
            _tts_process = None
            raise HTTPException(status_code=500, detail=f"TTS 启动失败: {exc}")


@app.post("/api/tts/stop")
async def tts_stop() -> dict:
    """停止常驻 TTS 进程。"""
    global _tts_process
    with _tts_lock:
        if _tts_process is None:
            return {"ok": True, "stopped": False}
        try:
            _tts_process.close()
        finally:
            _tts_process = None
    return {"ok": True, "stopped": True}


@app.post("/api/tts/speak")
async def tts_speak(request: TtsSpeakRequest) -> dict:
    """使用常驻 TTS 进程合成文本为 wav 并返回可播放 URL。"""
    text = (request.text or "").strip()
    if not text:
        raise HTTPException(status_code=400, detail="text 不能为空")
    global _tts_process
    with _tts_lock:
        if _tts_process is None or not _tts_process.is_running:
            raise HTTPException(status_code=503, detail="TTS 未启动，请先调用 /api/tts/start")
        try:
            # TtsProcess.speak 需要工作目录已在构造时推导，这里直接调用
            wav_path = _tts_process.speak(text)
            # 复制到临时目录以便统一通过 /api/tts/file 提供
            tmp_dir = Path(tempfile.gettempdir()) / "assist_tts"
            tmp_dir.mkdir(parents=True, exist_ok=True)
            dest = tmp_dir / f"{uuid.uuid4().hex}.wav"
            # 拷贝文件
            import shutil
            shutil.copy2(wav_path, dest)
            return {"ok": True, "audio_url": f"/api/tts/file/{dest.name}", "path": str(dest)}
        except VoiceHostError as exc:
            raise HTTPException(status_code=500, detail=f"TTS 合成失败: {exc}")
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc))


@app.get("/api/tts/file/{filename}")
async def tts_file(filename: str) -> FileResponse:
    tmp_dir = Path(tempfile.gettempdir()) / "assist_tts"
    path = tmp_dir / filename
    if not path.is_file() or not path.resolve().is_relative_to(tmp_dir.resolve()):
        raise HTTPException(status_code=404, detail="音频文件不存在")
    return FileResponse(path, media_type="audio/wav")
