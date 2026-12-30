"""管理后台路由（阶段 5）：Tool / Skill / 用户 / 用量 / 导出，前缀 `/api/admin`。

本模块只做三件事：把请求体解析成 pydantic 模型、取 `app.state.agent_service`、
把业务异常翻成 HTTP 状态码。所有状态都在 `AgentService` + `AdminStore` 里，
路由层刻意不持有任何状态（因此它可以在多 worker 下随便复制）。

两个约定：
- 写接口一律 `payload.model_dump(exclude_unset=True)`：只有客户端**真正传过**
  的字段才进 updates，于是「没传」= 保持不变、「传 null」= 清除该覆盖项
  （None 语义见 `AdminStore.set_tool_override`）。没有这一层，任何一次 PATCH
  都会把没提到的字段一并写成 null。
- `/api/admin` **没有任何鉴权**。它默认只由 `tools/start_gui.py` 绑在
  127.0.0.1，安全模型与 `web/server.py` 相同：服务本身不设防，靠不对外暴露。
"""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Query, Request
from pydantic import BaseModel


router = APIRouter(prefix="/api/admin")


class ToolUpdate(BaseModel):
    """工具局部更新体；字段全可选，None 表示「清除该覆盖项」。"""

    enabled: bool | None = None
    auto_allow: bool | None = None
    timeout: int | None = None
    output_truncation: int | None = None


class SkillUpdate(BaseModel):
    """Skill 局部更新体（启用状态与选择优先级）。"""

    enabled: bool | None = None
    priority: int | None = None


class UserUpdate(BaseModel):
    """用户新增/更新体；本地无登录体系，这些字段只是台账。"""

    name: str | None = None
    role: str | None = None
    token_quota: int | None = None
    enabled: bool | None = None


@router.get("/tools")
async def list_tools(request: Request) -> dict:
    """全部注册工具及其当前生效状态与覆盖项。"""
    service = request.app.state.agent_service
    return {"tools": service.admin_tools()}


@router.patch("/tools/{name}")
async def update_tool(name: str, payload: ToolUpdate, request: Request) -> dict:
    """改一个工具的启用/自动放行/超时/输出截断；未知工具名回 404。"""
    service = request.app.state.agent_service
    updates = payload.model_dump(exclude_unset=True)
    try:
        return {"tool": service.admin_set_tool(name, **updates)}
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/skills")
async def list_skills(request: Request) -> dict:
    """全部 Skill 及其生效的启用状态与优先级。"""
    service = request.app.state.agent_service
    return {"skills": service.admin_skills()}


@router.patch("/skills/{name}")
async def update_skill(name: str, payload: SkillUpdate, request: Request) -> dict:
    """改一个 Skill 的启用/优先级；找不到 Skill 统一回 404。

    这里捕的是 `Exception` 而不是具体的 KeyError：`admin_set_skill` 会经
    `MultiRootSkillProvider.load_skill` 触达文件系统，抛出的类型不止一种，
    而对客户端来说「这个名字的 Skill 用不了」就是同一个 404。
    """
    service = request.app.state.agent_service
    updates = payload.model_dump(exclude_unset=True)
    try:
        return {"skill": service.admin_set_skill(name, **updates)}
    except Exception as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/users")
async def list_users(request: Request) -> dict:
    """本地用户列表（无鉴权，仅台账用途）。"""
    service = request.app.state.agent_service
    return {"users": service.admin_users()}


@router.post("/users")
async def create_user(payload: UserUpdate, request: Request) -> dict:
    """按显示名派生 id 建用户；同名会命中原用户，退化成更新。"""
    service = request.app.state.agent_service
    name = (payload.name or "").strip()
    if not name:
        raise HTTPException(status_code=400, detail="用户名不能为空。")
    # id 由名字派生（小写、空格转连字符）：本地无登录体系，id 只需要可读且稳定。
    # 副作用是「张三」与「张三 」会落到同一 id，所以先 strip 再派生。
    user_id = name.lower().replace(" ", "-")
    # name 已经单独传参，从 updates 里排除，避免 upsert_user 里被重复赋值。
    updates = payload.model_dump(exclude_unset=True, exclude={"name"})
    return {"user": service.admin_upsert_user(user_id, name=name, **updates)}


@router.patch("/users/{user_id}")
async def update_user(
    user_id: str,
    payload: UserUpdate,
    request: Request,
) -> dict:
    """按 id 局部更新用户；不存在的 id 会被新建（upsert 语义）。"""
    service = request.app.state.agent_service
    updates = payload.model_dump(exclude_unset=True)
    return {"user": service.admin_upsert_user(user_id, **updates)}


@router.get("/usage")
async def usage(request: Request) -> dict:
    """用量统计：总览 + 按模型 / 按调用类型 / 按天聚合。"""
    service = request.app.state.agent_service
    return service.admin_usage()


@router.get("/export/conversations/{conversation_id}")
async def export_conversation(conversation_id: str, request: Request) -> dict:
    """导出单个会话的全部消息；会话不存在回 404。"""
    service = request.app.state.agent_service
    try:
        return service.admin_export_conversation(conversation_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/export/traces")
async def export_traces(
    request: Request,
    limit: int = Query(default=100, ge=1, le=1000),
) -> dict:
    """导出最近的 trace 原始记录（末尾 limit 条，上限 1000 由 Query 约束）。"""
    service = request.app.state.agent_service
    return {"traces": service.admin_export_traces(limit)}


@router.get("/export/costs")
async def export_costs(
    request: Request,
    limit: int = Query(default=100, ge=1, le=1000),
) -> dict:
    """导出最近的 cost 原始记录（末尾 limit 条，上限 1000 由 Query 约束）。"""
    service = request.app.state.agent_service
    return {"costs": service.admin_export_costs(limit)}
