"""管理后台的本地状态存储（阶段 5）：Tool / Skill 覆盖项、用户、成本预算。

存在理由：管理后台要能改「工具是否启用、是否自动放行、Skill 优先级、用户
token 配额、成本预算」，但 `config.json` 与 `.env` 属受保护路径
（`workspace.protected_write_paths`，见 AGENTS.md 第三节），后台**不得**去改它们。
于是配置的写入落在这里的独立 JSON，由 `AgentService._apply_admin_overrides()`
在启动时读出并作用到运行时对象（`ToolRegistry` / `ToolPermissionPolicy`）上。

由此形成一条明确的两层语义，读代码时不要混淆：
- `config.json`（只读）= 出厂默认；本文件（可写）= **运行时覆盖**；
- 因此这里只存「跟默认不一样的项」，删除覆盖项的方式是把值设为 None
  （见 `set_tool_override` / `set_skill_override` 里 `updates` 的 None 语义）。

现状（本模块不修）：`token_quota` 只在用户列表里
展示，没有任何调用点拿它去限制用量；Tool 的 `timeout` / `output_truncation`
同样只落盘与回显，运行时不消费。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


# 首次运行（或 users 段被清空）时兜底的单用户：本地 GUI 没有登录体系，
# 一切都算这一个 admin，避免前端管理页拿到空列表无法渲染。
DEFAULT_USERS: list[dict[str, Any]] = [
    {
        "id": "local",
        "name": "本地用户",
        "role": "admin",
        "token_quota": None,
        "enabled": True,
    }
]


class AdminStore:
    """Persists admin UI settings without touching the protected config.json.

    读写模型与 `ConversationStore` 一致：构造即载盘、读走内存、写做全量重写。
    与它不同的是这里的**写几乎都紧跟一次 save**（后台操作是人手点击的低频动作，
    不做批量优化），失败也没有回滚——本地单用户场景下不值得引入事务。
    """

    def __init__(self, path: str | Path = "data/admin_state.json") -> None:
        self.path = Path(path)
        # 先铺默认骨架再 _load：这样 _load 只需覆盖认识的键，缺键/坏文件都天然
        # 落回默认值，不需要在每个读取点再兜一次 None。
        self.data: dict[str, Any] = {
            "version": 1,
            "tools": {},
            "skills": {},
            "users": [dict(user) for user in DEFAULT_USERS],
            "budget": None,
        }
        self._load()

    def tool_overrides(self, name: str) -> dict[str, Any]:
        """某工具的覆盖项（无则空 dict）；返回拷贝，调用方改它不会写回。"""
        return dict(self.data.get("tools", {}).get(name) or {})

    def set_tool_override(self, name: str, **updates: Any) -> None:
        """合并式更新工具覆盖项；值为 None 表示**删除**该覆盖项。

        None 即删除是与 `AgentService.admin_set_tool` 的约定：路由层用
        `model_dump(exclude_unset=True)` 只透传用户真正改过的字段，于是
        「没传」= 不改、「传了 null」= 恢复默认。整条记录被删空后仍保留一个
        空 dict（而不是删 key），代价是一次无用写入，好处是语义简单。
        """
        tools = self.data.setdefault("tools", {})
        overrides = dict(tools.setdefault(name, {}))
        for key, value in updates.items():
            if value is None:
                overrides.pop(key, None)
            else:
                overrides[key] = value
        tools[name] = overrides
        self.save()

    def skill_overrides(self, name: str) -> dict[str, Any]:
        """某 Skill 的覆盖项（无则空 dict）。"""
        return dict(self.data.get("skills", {}).get(name) or {})

    def set_skill_override(self, name: str, **updates: Any) -> None:
        """合并式更新 Skill 覆盖项；None 即删除（语义同 `set_tool_override`）。"""
        skills = self.data.setdefault("skills", {})
        overrides = dict(skills.setdefault(name, {}))
        for key, value in updates.items():
            if value is None:
                overrides.pop(key, None)
            else:
                overrides[key] = value
        skills[name] = overrides
        self.save()

    def users(self) -> list[dict[str, Any]]:
        """用户列表拷贝；逐个 dict(user) 是为了不让调用方改到内存里的原对象。"""
        return [dict(user) for user in self.data.get("users", [])]

    def get_budget(self) -> Any:
        """成本预算（字符串化的十进制数或 None）；类型转换交给调用方。"""
        return self.data.get("budget")

    def set_budget(self, budget: Any) -> None:
        """写入预算；归一化（Decimal 校验、转字符串）由 `AgentService` 负责。"""
        self.data["budget"] = budget
        self.save()

    def upsert_user(
        self,
        user_id: str,
        **updates: Any,
    ) -> dict[str, Any]:
        """按 id 新增或局部更新用户；返回更新后的拷贝。

        与工具/Skill 覆盖不同，这里的 None 是**合法值**（`token_quota=None`
        表示不限额），所以不做 None 即删除的处理，直接赋值。
        """
        users = self.data.setdefault("users", [])
        user = next(
            (item for item in users if item.get("id") == user_id),
            None,
        )
        if user is None:
            # 新用户默认 viewer + 不限额 + 启用：最小权限起步，需要提权得显式传 role。
            user = {
                "id": user_id,
                "name": updates.get("name") or user_id,
                "role": "viewer",
                "token_quota": None,
                "enabled": True,
            }
            users.append(user)
        for key, value in updates.items():
            user[key] = value
        self.save()
        return dict(user)

    def _load(self) -> None:
        """读盘并覆盖默认骨架；任何异常都退回默认值。

        容错是刻意的：这个文件是后台点出来的运行期产物，损坏时让整个后端起不来
        远比丢一次后台设置严重（旧文件仍在磁盘上，可人工修复）。
        """
        if not self.path.exists():
            return
        try:
            payload = json.loads(self.path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return
        if isinstance(payload, dict):
            # 逐键取，且用 `or 默认值` 兜住 null：文件里被写成 null 的键
            # （例如 tools: null）不应让后续的 setdefault 拿到 None 再炸。
            self.data["version"] = payload.get("version", 1)
            self.data["tools"] = payload.get("tools") or {}
            self.data["skills"] = payload.get("skills") or {}
            self.data["users"] = payload.get("users") or [
                dict(user) for user in DEFAULT_USERS
            ]
            self.data["budget"] = payload.get("budget")

    def save(self) -> None:
        """全量写回（目录不存在时先建）。"""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(
            json.dumps(self.data, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
