"""persona（人格）包的公开出口。

目前只有 `PersonaProfile` 一个成员：基础人格 + 硬性安全边界 + 会话内演化出的补充人格。
`persona/profile.py` 不依赖 memory / mediator，入口在**会话结束**时通过
`post_turn.update_persona_at_session_end()` 驱动它更新（2026-09 起由每轮收尾
移来；CLI 在退出路径、内置 Web 在服务停止时调用，webapp 待会话结束判定）。

相关文档：README.md（人格一节）。
"""

from persona.profile import PersonaProfile


__all__ = [
    "PersonaProfile",
]
