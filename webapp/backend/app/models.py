"""模型切换路由（GUI 供应商 / 模型选择器）：前缀 `/api/models`。

三个端点：
- `GET /api/models`：当前选择 + 目录（GUI 顶栏渲染选择器，每会话无关的全局设置）；
- `POST /api/models/select`：切主模型（primary 角色）。校验 + 持久化 + 热替换
  `AgentService.primary_llm` 都在服务层完成；本文件只做 HTTP 映射（未知 id → 400，
  消息里带可选 id，前端可直接展示）；
- `POST /api/models/refresh`：按供应商查询可用模型（OpenAI 兼容 `/models`）并
  合并进下拉列表——供应商的模型集会变，写死在 config 里的目录会过期。返回
  `{snapshot, refresh}`，refresh 是逐供应商报告；某个供应商失败只让那一路
  失败，不影响别的，也不擦掉上次的发现。

为什么切换是**全局**而不是按会话：模型是服务级资源（`_build_session` 每轮读
`self.primary_llm`），按会话切换要把选择塞进会话存储并处理"同一会话两轮用不同
模型"的历史一致性；当前需求（顶栏换模型）用全局 + 持久化最直接。模式
（`/api/modes`）相反，它是按会话的——那改变的是前缀快照与工具集，本来就挂在
会话上。
"""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel


router = APIRouter(prefix="/api/models")


class ModelSelect(BaseModel):
    """切换请求体；空串 / 缺字段都会走到服务层的未知 id 分支（400）。"""

    model_id: str


class ModelRefresh(BaseModel):
    """刷新请求体；`providers` 为空 = 查询目录里出现过的供应商。"""

    providers: list[str] | None = None


@router.get("")
async def list_models(request: Request) -> dict:
    """当前模型 + 可选目录（`{current, default, options, discovered_count}`）。"""
    service = request.app.state.agent_service
    return service.models_snapshot()


@router.post("/select")
async def select_model(payload: ModelSelect, request: Request) -> dict:
    """切换主模型；成功返回新的快照（前端据此更新选择器）。"""
    service = request.app.state.agent_service
    try:
        return service.select_model(payload.model_id.strip())
    except KeyError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/refresh")
async def refresh_models(payload: ModelRefresh, request: Request) -> dict:
    """刷新模型目录：按供应商查 `GET /models`，合并进下拉列表。

    返回 `{snapshot, refresh}`：refresh 是逐供应商报告
    （`{ok, count, added, removed}` / `{ok: False, error, kept}`）——某个供应商
    缺 Key 或网络挂掉只让那一路失败，不影响别的，也不擦掉上次的发现。
    """
    service = request.app.state.agent_service
    return service.refresh_models(payload.providers)
