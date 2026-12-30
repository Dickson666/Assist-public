"""模型输出的"取 JSON 对象"与"宽松取文本"（本仓库的唯一实现）。

**为什么存在**：同一件事原本在三个地方各写一份 —— 宏观规划的解析
（`agent/task_planner.py`）、交接物/完成简报的解析（`agent/task_handoff.py`）、
记忆整理的提取（`memory/consolidation.py`）。三处对"模型没只输出 JSON，还包了
围栏 / 夹了说明文字"的容忍口径各自演化：围栏剥离一处用正则、一处用
`startswith`，取不到候选时一处返回 `None`、一处返回原文。这类分叉不会报错，
只会让**同一段输出在某条路径解析失败、在另一条成功**，排查时看的是三份不同实现。

**与 `llm/json_repair.py` 的分工**（别混用）：
- 那个模块是**逐字符扫描的修复器**，面向"JSON 语法被模型写坏"（尾逗号、裸引号、
  控制字符）；
- 本模块只做**截取**：围栏剥离 + 首尾大括号兜底，不修语法。面向"合法 JSON 被包进
  围栏或夹进说明文字"。

共同约定：`extract_json_object` 取不到候选返回 `None`（不抛异常），由调用方按各自
的重试口径决定怎么报错 —— 这是"失败即失败"的显式表达，而不是返回一段必然解析
失败的原文让下游去炸。
"""

from __future__ import annotations

import json
import re

# ```json ... ``` 围栏（容忍语言标注、尾随空白；围栏必须是**整段**输出）。
_JSON_FENCE_RE = re.compile(
    r"\A\s*```[ \t]*[\w.-]*[ \t]*\r?\n(?P<body>.*?)\r?\n?[ \t]*```\s*\Z",
    re.DOTALL,
)


def strip_json_fence(text: str) -> str:
    """容忍 ``` / ```json 围栏：整段被围栏包裹时取围栏内文本，否则去首尾空白。

    两种形态都认：
    1. **整段就是围栏**（最常见）——由 `_JSON_FENCE_RE` 精确匹配，语言标注与前后
       空白一并吃掉；
    2. **围栏后面还跟着说明文字**（模型爱写"以下是结果：\\n```json …```\\n如需调整
       请告知"）——开场围栏剥掉即可，剩下的交给 `extract_json_object` 的大括号兜底。
    """
    match = _JSON_FENCE_RE.match(text)
    if match:
        return match.group("body")
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = stripped[3:]
        if stripped[:4].lower() == "json":
            stripped = stripped[4:]
        stripped = stripped.strip()
        if stripped.endswith("```"):
            stripped = stripped[:-3].strip()
    return stripped


def extract_json_object(text: str) -> str | None:
    """从模型输出提取 JSON 对象候选串（围栏容忍 + 首尾大括号兜底）。

    顺序即成本：先试"剥完围栏后整段就是 JSON"，再退化为"第一个 `{` 到最后一个
    `}`"。用 `rfind` 而不做括号配对是有意的：模型输出里嵌套或多余的花括号很常见，
    取最外层能容忍它们，而配对算法 / 正则在半结构化输入上更容易切错位置。

    取不到候选返回 `None`（不是返回原文）：调用方据此计入自己的重试口径。
    """
    candidate = strip_json_fence(str(text or ""))
    try:
        json.loads(candidate)
        return candidate
    except ValueError:
        pass
    first = candidate.find("{")
    last = candidate.rfind("}")
    if first != -1 and last > first:
        return candidate[first : last + 1]
    return None


def as_text(value: object) -> str:
    """把 LLM 返回的任意 JSON 值归一为文本（None → 空串，容器转 JSON）。

    宽松归一是刻意的：模型给"清单"时有时给数组、有时给一个字符串，两种都要能落进
    同一份文档字段，否则措辞差异会变成一次无意义的重试。
    """
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False)
