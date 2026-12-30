"""简报把控（M3，AGENTS.md §8 的计划层把控部分）。

从 ``agent/task_orchestrator.py`` 按职责拆出（2026-10，纯移动、行为不变）：
任务验收通过后、计划层**仅凭完成简报**对契约做语义把关（"做得对不对、有没有偏"，
与确定性验收器的"做完没"分工），verdict = accept / rework。

- ``evaluate_brief``：一次把控评估——固定 system 提示词钉死信息边界（仅凭简报
  与契约，禁止读产物 / 交接物全文），解析容忍围栏与首尾大括号兜底，非法输出
  重试 1 次，仍非法则告警并**默认接受**（不阻塞流水线；把控评估是一次独立
  ``.chat`` 调用、没有事件流，进度行在这里发）；
- ``govern_user_content``：把控评估的 user 内容组装（契约概要 + 简报全文）；
- ``FALLBACK_CORRECTION``：rework 但模型未给出更正说明时的兜底文案（由
  单任务执行侧消费）。

探索型阶段（verify 留空）没有确定性验收，system 提示词里写明凭 handoff 承诺
与简报语义判断、不因缺少机械验收证据判返工。

硬边界：仅标准库 + ``agent.task_records``（EvalVerdict）/ ``agent.task_plan``
（TaskContract）/ ``agent.task_handoff``（CompletionBrief）/ ``agent.task_planner``
（extract_json_object）/ ``agent.progress``；无 I/O、无工作区访问。
"""

from __future__ import annotations

import json

from agent.progress import ProgressSink, emit_progress
from agent.task_handoff import CompletionBrief
from agent.task_plan import TaskContract, handoff_item_lines, verify_spec_summary
from agent.task_records import EvalVerdict
# 宽松取文本与 JSON 对象提取的唯一实现都在 agent/llm_json.py。
from agent.llm_json import as_text, extract_json_object

__all__ = ["EvalVerdict", "FALLBACK_CORRECTION", "evaluate_brief", "govern_user_content"]

# 把控评估调用次数上界：首次 + 重试 1 次（解析非法时）。
_EVAL_MAX_ATTEMPTS = 2

# 更正说明缺失时的兜底文案（rework 但 LLM 未给出 correction / reason）。
FALLBACK_CORRECTION = (
    "简报把控判定返工：请对照任务契约逐项核对并修正本轮产出（更正说明缺失，"
    "以契约原文为准）。"
)

# 把控评估 system 提示词（固定文案，钉死信息边界：仅凭简报与契约，禁止读产物）。
_EVAL_SYSTEM_PROMPT = (
    "你是计划层简报把控者。你只能依据下面的任务契约与完成简报做语义判断，"
    "禁止读取产物文件或交接物全文。评估要点：是否按契约完成、产出清单与契约"
    "是否一致、有无偏离目标、有无未申报的未完成事项。契约 verify 为空的阶段"
    "（探索型阶段，如调研 / 分析）没有确定性验收——凭其 handoff 承诺的结论条目"
    "与简报语义判断是否完成，不要因缺少机械验收证据而判定返工。\n"
    "只输出一个 JSON 对象，不要输出任何其他文字或代码围栏，格式：\n"
    '{"verdict": "accept" 或 "rework", "reason": "<判断理由>", '
    '"correction": "<verdict 为 rework 时给执行者的更正说明，accept 时留空>"}'
)


def _verdict_from_payload(payload: dict) -> EvalVerdict | None:
    """把控 JSON → EvalVerdict；verdict 非法返回 None（计入可重试失败）。"""
    verdict = payload.get("verdict")
    if verdict not in ("accept", "rework"):
        return None
    return EvalVerdict(
        verdict=str(verdict),
        correction=as_text(payload.get("correction")),
        reason=as_text(payload.get("reason")),
    )


def evaluate_brief(
    *,
    llm,
    contract: TaskContract,
    brief: CompletionBrief,
    warnings: list[str],
    progress_sink: ProgressSink | None = None,
) -> EvalVerdict:
    """一次把控评估：LLM 判 accept / rework；连续非法 → 默认 accept。"""
    # 把控评估是一次独立 LLM 调用（无工具循环、无事件流），在这里发进度，
    # 否则"任务已跑完、正在把控"这一段在 CLI 上是一片空白。
    emit_progress(
        progress_sink,
        "task",
        f"正在把控任务 {contract.id} 的完成简报（仅凭简报判断是否偏离契约）。",
        {"task_id": contract.id},
    )
    messages: list[dict] = [
        {"role": "system", "content": _EVAL_SYSTEM_PROMPT},
        {"role": "user", "content": govern_user_content(contract, brief)},
    ]
    last_error = ""
    for attempt in range(_EVAL_MAX_ATTEMPTS):
        if attempt:
            messages.append(
                {
                    "role": "user",
                    "content": (
                        f"上一轮输出非法（{last_error}）。"
                        "请重新只输出一个 JSON 对象："
                        '{"verdict": "accept" 或 "rework", "reason": "…", '
                        '"correction": "…"}。'
                    ),
                }
            )
        try:
            raw = llm.chat(messages)
        except Exception as error:  # noqa: BLE001 —— 评估异常按非法输出处理
            last_error = f"LLM 调用异常（{type(error).__name__}: {error}）"
            continue
        candidate = extract_json_object(raw)
        payload: object = None
        if candidate is not None:
            try:
                payload = json.loads(candidate)
            except ValueError:
                payload = None
        verdict = (
            _verdict_from_payload(payload)
            if isinstance(payload, dict)
            else None
        )
        if verdict is not None:
            return verdict
        last_error = "输出不是合法的把控 JSON（verdict 必须为 accept 或 rework）"
    warnings.append(
        f"任务 {contract.id}：把控评估连续 {_EVAL_MAX_ATTEMPTS} 次输出非法"
        f"（{last_error}），默认接受。"
    )
    return EvalVerdict(
        verdict="accept",
        reason="把控评估输出非法，默认接受（见 warnings）。",
    )


def govern_user_content(contract: TaskContract, brief: CompletionBrief) -> str:
    """把控评估 user 内容：契约概要（id/title/input/handoff/verify）+ 简报全文。"""
    handoff_lines = "\n".join(handoff_item_lines(contract.handoff.items)) or "  （无）"
    verify_text = verify_spec_summary(
        contract.verify, command_label="命令", artifact_label="产物"
    ) or "（无）"
    sections = [
        "任务契约：",
        f"- id：{contract.id}",
        f"- title：{contract.title}",
        f"- input：{contract.input or '（无）'}",
        f"- handoff.items：\n{handoff_lines}",
        f"- verify 概要：{verify_text}",
        "",
        "完成简报全文（JSON）：",
        json.dumps(brief.to_dict(), ensure_ascii=False, indent=2),
    ]
    return "\n".join(sections)
