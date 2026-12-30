"""从 LLM 回复文本里**保守地**取出 JSON 对象（工具协议解析的第一道关口）。

职责：把"模型夹在解释文字/代码块里的 JSON"剥出来，并在极少数无歧义的形态上做
修复。消费者是 `agent/tool_call.py` 的两条解析入口
（单对象：`json_loads_single_object`；多对象/数组封套：`json_loads_objects`）。

关键设计不变量（**改动前必读**）：
- **保守优先于聪明**：本模块不纠正语义、不补字段、不做模糊匹配。唯一的"真修复"
  是把 `{"a", "b"}` 这种"裸字符串对象"改写成 `["a", "b"]`——因为它在 JSON 里
  根本非法，只有"模型想写数组"这一种解释。其余形态一律报错，由上层走重试或
  协议修复提示。猜错的 JSON 会让 agent 执行错误的工具调用，比报错贵得多。
- **不改变已有键值语义**：剥离只针对"对象外部的文本/代码块包裹"，对象内部原样保留。
- **异常层级用于区分处置方式**：`JSONRepairError`（ValueError 子类）是基类，
  `NoJSONObjectError`（根本没 JSON → 可当纯文本回复）与 `MultipleJSONObjectsError`
  （多个对象 → 是合法的多工具调用形态）都是它的子类。**因此在 except 中必须把
  子类排在基类之前**，否则永远命中不到。
- `JSONDecodeError` 不继承 `JSONRepairError`，调用方需分别捕获（见 agent/tool_call.py）。
- 解析统一用 `json.JSONDecoder(strict=False)`：容忍字符串里的裸控制字符
  （模型输出真实换行是常见毛病，strict=True 会直接失败）。

相关文档：docs/development-progress.md"错误处理与可观测性"（JSON 修复重试）。
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any


class JSONRepairError(ValueError):
    """Raised when a response cannot be conservatively reduced to one JSON object."""


class NoJSONObjectError(JSONRepairError):
    """Raised when no JSON object is present in the response."""


class MultipleJSONObjectsError(JSONRepairError):
    """Raised when more than one JSON object appears in a response."""


@dataclass(frozen=True)
class JSONRepairResult:
    """一次解析的结果与"我们动过什么"的说明。"""

    # 从原文中截出的 JSON 子串（不是整段回复），可直接再喂给 json.loads。
    json_text: str
    # 是否做过修复/剥离；False 表示原文即纯 JSON。
    repaired: bool
    # 人类可读的修复原因（中文，可能多条用"；"连接），进 trace 与重试提示。
    repair_reason: str = ""


def _repair_bare_string_objects(text: str) -> str | None:
    """Repair a common JSON mistake: an object containing bare strings.

    Only leaf objects that contain no ':' and at least one string are treated as
    lists, e.g. {"a", "b"} -> ["a", "b"]. Objects with key/value pairs are kept.
    String contents are skipped so nested-looking characters inside strings do
    not confuse the scanner.
    """

    # 无改动时返回 None（而不是原串）：调用方据此判断"修复没帮上忙"，
    # 避免把同一次解析重试一遍。
    repaired, changed = _repair_bare_string_region(text)
    return repaired if changed else None


def _repair_bare_string_region(text: str) -> tuple[str, bool]:
    """在下标 0 处对整体文本做一次"裸字符串对象 → 数组"的改写扫描。

    实现方式是手写扫描器（不用正则）：必须能区分"字符串内部的括号"与"结构括号"，
    所以遇到 `"` 就整段跳过。返回值第二项表示是否真的改写过——递归处理内层时用它
    向上传播"有改动"，避免外层误判。
    """
    output: list[str] = []
    index = 0
    changed = False
    length = len(text)

    while index < length:
        char = text[index]
        if char == '"':
            # 字符串整体搬运（含转义处理），其中的 {} 不参与结构判断。
            end = _skip_json_string(text, index)
            output.append(text[index:end])
            index = end
            continue
        if char == "{":
            end = _matching_json_brace(text, index)
            if end is None:
                # 括号不闭合（响应被截断）：原样输出，让后续 json.loads 报错，
                # 本函数不负责修括号。
                output.append(char)
                index += 1
                continue
            inner = text[index + 1 : end]
            if _is_bare_string_list(inner):
                # 唯一的语义性修复：`{"a","b"}` → `["a","b"]`。
                output.append("[")
                output.append(inner)
                output.append("]")
                changed = True
            else:
                # 有键值对的普通对象：只递归处理内部（可能嵌着裸字符串对象）。
                repaired_inner, inner_changed = _repair_bare_string_region(inner)
                output.append("{")
                output.append(repaired_inner)
                output.append("}")
                if inner_changed:
                    changed = True
            # 跳过分隔符 `}` 本身（内容已在上面连同括号一起写出）。
            index = end + 1
            continue
        output.append(char)
        index += 1

    return "".join(output), changed


def _skip_json_string(text: str, start: int) -> int:
    """Return the index just after the JSON string starting at ``start``."""

    index = start + 1
    while index < len(text):
        char = text[index]
        if char == "\\":
            # 跳过转义符与其后的字符（`\"` 不算字符串结束、`\\` 同理）。
            index += 2
            continue
        if char == '"':
            return index + 1
        index += 1
    # 字符串未闭合：返回文本末尾，调用方视作"到此为止"，不抛异常。
    return len(text)


def _matching_json_brace(text: str, start: int) -> int | None:
    """Return the index of the '}' matching the '{' at ``start``."""

    depth = 0
    index = start
    while index < len(text):
        char = text[index]
        if char == '"':
            # 字符串内的括号不计数，否则 `{"a": "}"}` 会提前结束。
            index = _skip_json_string(text, index)
            continue
        if char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return index
        index += 1
    return None


def _is_bare_string_list(inner: str) -> bool:
    """True when ``inner`` is a comma-separated list of strings with no keys."""

    has_string = False
    index = 0
    while index < len(inner):
        char = inner[index]
        if char == '"':
            has_string = True
            index = _skip_json_string(inner, index)
            continue
        if char == ":":
            # 出现冒号即视为"有键的对象"，不是裸字符串列表。
            return False
        index += 1
    # 至少含一个字符串才改写：`{}` 这种空对象保持原样（它本来就是合法 JSON）。
    return has_string


def extract_single_json_object(response: str) -> JSONRepairResult:
    """Conservatively extract one JSON object without changing its semantics.

    This intentionally does not fix malformed JSON, infer missing fields, or merge
    multiple objects. It only strips common response wrappers around one object.
    """

    stripped = response.strip()
    if not stripped:
        raise NoJSONObjectError("响应中没有 JSON 对象。")

    # 先尝试剥掉"整段就是 ```json ... ```"的代码块包装（最常见的包裹形态）。
    fenced = _strip_single_fenced_block(stripped)
    if fenced != stripped:
        stripped = fenced.strip()
        fence_repaired = True
    else:
        fence_repaired = False

    # 从第一个 '{' 开始解码，从而自动丢掉前面的解释性文字（如"好的，我来调用："）。
    start = stripped.find("{")
    if start == -1:
        raise NoJSONObjectError("响应中没有 JSON 对象。")

    decoder = json.JSONDecoder(strict=False)
    try:
        # raw_decode 只解析一个值并返回结束位置，后续内容留给末尾检查。
        payload, end = decoder.raw_decode(stripped[start:])
    except json.JSONDecodeError as exc:
        # 原样上抛：调用方（json_loads_single_object）会在此触发一次裸字符串修复重试。
        raise exc

    # 顶层必须是对象：`"..."`/`123` 之类即使能解析也不是工具协议。
    if not isinstance(payload, dict):
        raise JSONRepairError("JSON 顶层必须是对象。")

    prefix = stripped[:start].strip()
    suffix = stripped[start + end :].strip()
    # 对象之后又出现 '{' → 视为多对象（转交多对象入口），而不是把后缀当噪声丢掉：
    # 否则第二个 tool_call 会被静默忽略，模型以为执行了两步。
    if _contains_json_object_start(suffix):
        raise MultipleJSONObjectsError("检测到多个 JSON 对象。该单对象解析器只接受一个 JSON 对象。")

    # 只记录真正做过的剥离动作，供 trace 判断这条决策是否"勉强可读"。
    repaired_reasons: list[str] = []
    if fence_repaired:
        repaired_reasons.append("移除包裹 JSON 的 Markdown 代码块")
    if prefix or suffix:
        repaired_reasons.append("移除单个 JSON 对象前后的非 JSON 文本")

    return JSONRepairResult(
        # 返回的是原文本中的精确子串（不含前后噪声），可被直接再解析。
        json_text=stripped[start : start + end],
        repaired=bool(repaired_reasons),
        repair_reason="；".join(repaired_reasons),
    )


def json_loads_single_object(response: str) -> tuple[dict[str, Any], JSONRepairResult]:
    """解析出唯一一个 JSON 对象；必要时做一次裸字符串修复重试。

    异常语义：无对象 → `NoJSONObjectError`；多对象 → `MultipleJSONObjectsError`；
    语法坏到无法修复 → 原始 `JSONDecodeError`（由上层给出针对性提示）。
    修复只尝试一次，不递归不循环——反复"修"容易把错误越改越离谱。
    """
    try:
        result = extract_single_json_object(response)
    except json.JSONDecodeError as exc:
        # 只在语法错时才尝试裸字符串修复；结构错（多对象等）不做修复。
        repaired = _repair_bare_string_objects(response)
        if repaired is None or repaired == response:
            # 修复无改动：把原始异常抛出（保留准确的行列号与 msg）。
            raise exc
        result = extract_single_json_object(repaired)
        # 把"做过裸字符串修复"追加到原有原因后面（可能本来就有剥离记录）。
        repair_reason = result.repair_reason
        if repair_reason:
            repair_reason += "；已将对象内裸字符串列表修复为数组"
        else:
            repair_reason = "已将对象内裸字符串列表修复为数组"
        result = JSONRepairResult(
            json_text=result.json_text,
            repaired=True,
            repair_reason=repair_reason,
        )
    # 再走一次标准解析（strict=False 容忍字符串内裸控制字符）。
    payload = json.loads(result.json_text, strict=False)
    if not isinstance(payload, dict):
        raise JSONRepairError("JSON 顶层必须是对象。")
    return payload, result


def json_loads_objects(
    response: str,
) -> list[tuple[dict[str, Any], JSONRepairResult]]:
    """Extract one or more JSON objects from a response.

    This is intentionally conservative: it does not repair malformed JSON or
    infer missing fields. It accepts multiple top-level objects separated by
    arbitrary text, as well as a single top-level array of objects.
    """

    stripped = response.strip()
    if not stripped:
        raise NoJSONObjectError("响应中没有 JSON 对象。")

    fenced = _strip_single_fenced_block(stripped)
    fence_repaired = fenced != stripped
    if fence_repaired:
        stripped = fenced.strip()

    # A top-level array of objects is a common multi-tool envelope.
    # 先试整体解析：`[{...}, {...}]` 这种"数组封套"必须整段解析才对，
    # 否则下面逐个找 '{' 的做法会把它当成两个独立对象（语义相同，但修复原因不同）。
    try:
        value = json.loads(stripped, strict=False)
    except json.JSONDecodeError:
        value = None
    if isinstance(value, list) and value and all(
        isinstance(item, dict) for item in value
    ):
        # 数组内元素类型不全是对象时**不**走这条快路，交给下面的逐对象扫描，
        # 保持"要么全是对象、要么按文本逐个提取"的可预期行为。
        reasons = []
        if fence_repaired:
            reasons.append("移除包裹 JSON 的 Markdown 代码块")
        repair_reason = "；".join(reasons)
        return [
            (
                item,
                JSONRepairResult(
                    # 数组封套下没有"原文子串"可对应，重新序列化该元素即可
                    # （json_text 的用途是再解析，重新 dumps 后语义一致）。
                    json_text=json.dumps(item, ensure_ascii=False),
                    repaired=bool(repair_reason),
                    repair_reason=repair_reason,
                ),
            )
            for item in value
        ]

    results: list[tuple[dict[str, Any], JSONRepairResult]] = []
    index = 0
    decoder = json.JSONDecoder(strict=False)
    while True:
        # 逐个扫描 '{'：对象之间的任意文本（换行、逗号、解释）都被跳过。
        start = stripped.find("{", index)
        if start == -1:
            break
        try:
            payload, end = decoder.raw_decode(stripped[start:])
        except json.JSONDecodeError as exc:
            # 一旦某个 '{' 处解析失败就整体失败：继续往后找会漏对象，
            # 造成"部分执行"，比直接报错更危险。
            raise exc
        if not isinstance(payload, dict):
            raise JSONRepairError("JSON 顶层必须是对象。")

        json_text = stripped[start : start + end]
        # 每个对象单独记录修复原因：前后有非 JSON 文本（含相邻对象）都算剥离。
        reasons = []
        if fence_repaired:
            reasons.append("移除包裹 JSON 的 Markdown 代码块")
        if stripped[:start].strip() or stripped[start + end :].strip():
            reasons.append("移除 JSON 对象前后的非 JSON 文本")
        repair_reason = "；".join(reasons)
        results.append(
            (
                payload,
                JSONRepairResult(
                    json_text=json_text,
                    repaired=bool(repair_reason),
                    repair_reason=repair_reason,
                ),
            )
        )
        index = start + end

    if not results:
        raise NoJSONObjectError("响应中没有 JSON 对象。")
    return results


def _strip_single_fenced_block(text: str) -> str:
    """整段就是一个 Markdown 代码块时返回其内容，否则原样返回。

    用 `fullmatch` 是关键：只有"全文恰好是一个代码块"才算包裹（此时内容可安全
    取出）。夹在文字中间的代码块由上游按"前后非 JSON 文本"处理，本函数不碰。
    """
    match = re.fullmatch(r"```(?:json|JSON)?\s*\n?(.*?)\n?```", text, re.DOTALL)
    if not match:
        return text
    return match.group(1)


def _contains_json_object_start(text: str) -> bool:
    """是否存在另一个 JSON 对象的**起始**（只检查 '{'，不做完整解析）。

    只用于"单对象入口"的多对象判定：这里要的是"后面还有东西"的信号，
    真正的完整性由调用方（多对象入口）负责。名字里的 start 即此含义，不要
    误以为是完整校验。
    """
    return "{" in text
