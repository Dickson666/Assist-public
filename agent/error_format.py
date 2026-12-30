"""把结构化错误渲染成**给用户看**的中文说明。

职责：只有一处入口 `format_user_error`——输入 `AgentErrorEvent`，输出面向终端用户
的几行文本（"出了什么问题 + 我做了什么降级 + 你可以怎么办"）。

设计约束：
- 这是**用户可见文案**，不是日志格式；内部堆栈、异常类型名、文件路径都不该出现在
  这里（那些信息在 trace 里，见 agent/trace.py）。
- 文案必须始终给出下一步动作，所以 `_suggest_action` 有兜底分支，绝不返回空串——
  只报错不给建议会让用户卡住。
- 未知 `error_type` / 未知 `fallback` 都要优雅降级（原样显示而不是 KeyError）。
- 与 docs/development-progress.md"错误处理与可观测性"一节对应；错误分类定义见 agent/errors.py。
"""

from __future__ import annotations

from agent.errors import AgentErrorEvent


def format_user_error(error: AgentErrorEvent) -> str:
    """渲染一条用户可见错误说明。

    结构固定为三行（后两行按需出现）：问题 → 降级处理（可选）→ 可采取的动作。
    """
    lines = [f"执行时遇到问题：{error.message}"]

    # 只有确实做了降级才提示降级：degraded=True 而无 fallback 时是"未知降级方式"，
    # 也要说出来，不能沉默（沉默会让用户以为结果是完整可信的）。
    if error.degraded:
        if error.fallback:
            lines.append(f"已采取降级处理：{_format_fallback(error.fallback)}。")
        else:
            lines.append("已采取降级处理。")

    # _suggest_action 有兜底分支，因此 action 理论上非空；仍保留判空是为了将来
    # 允许"某些错误不需要建议"时不会残留空行。
    action = _suggest_action(error)
    if action:
        lines.append(f"你可以：{action}")

    return "\n".join(lines)


def _format_fallback(fallback: str) -> str:
    """把降级策略的标识符翻成中文短语；未登记的标识符退化为空格分隔的可读形式。

    用查表而不是直接展示标识符，是为了让用户看懂"保留原交流偏好"这类结果；
    `replace("_", " ")` 是未知标识符的兜底，保证不会展示成下划线变量名。
    """
    labels = {
        "agent_response": "保留内层 Agent 原始回复",
        "keep_existing_persona": "保留原交流偏好",
        "keep_recent_messages": "保留原始最近对话",
        "raw_user_message": "使用原始用户输入继续",
    }
    return labels.get(fallback, fallback.replace("_", " "))


def _suggest_action(error: AgentErrorEvent) -> str:
    """按错误分类给出可操作建议；分类是在 `AgentErrorType` 上按阶段划分的。"""
    # 网络/模型调用失败：重试成本低，先建议重试，其次排查配置。
    if error.error_type in {"llm_call", "network"}:
        return "稍后重试，或检查模型服务/API Key/网络配置。"

    # 协议解析失败：重试往往就能过（模型采样有随机性）；持续失败说明需求描述
    # 不够具体，故给出第二条建议。
    if error.error_type == "llm_json_parse":
        return "重试一次；如果仍失败，可以把需求说得更具体。"

    if error.error_type == "tool_argument":
        return "补充缺少的工具参数后重试。"

    if error.error_type == "tool_execution":
        return "查看错误信息后调整输入，或改用更小范围的操作。"

    if error.error_type == "mediator_preprocess":
        return "换一种更明确的说法，或直接给出具体任务。"

    # 兜底：保证任何分类都有动作建议（含 skill_loading / memory_compact /
    # persona_update / cost_log / turn_hook / unknown 等未单列的分类）。
    return "根据上面的错误信息调整请求后重试。"

