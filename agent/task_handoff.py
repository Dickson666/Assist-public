"""交接物 + 完成简报：生成、读取与下游注入（M3，AGENTS.md §7 / §8）。

任务验收通过后，**同一次 LLM 交互**产出两份结构化文档并落盘（§7 交接与简报
同源）：``<task_id>.handoff.json`` 交接物全文（只供下游注入）与
``<task_id>.brief.json`` 完成简报（计划层只读简报，不读产物 / 交接物全文）。

- 内容严格按 ``contract.handoff.items`` 逐项输出，键 = 条目原文，值 = 内容；
  未完成如实写——禁止"改进了若干文件"这类含糊表述（§7）；
- 简报字段固定：summary（≤200 字）/ produced（POSIX 相对路径清单）/
  conclusions / risks / deviations（§7 / §8，计划层凭它做把控决策）；
- LLM 只需提供 ``.chat(messages: list[dict]) -> str``（兼容 ``BaseLLM`` 与
  ``tests.helpers.SequenceLLM`` 风格的假实现）；要求只输出一个 JSON，容忍
  ```json 围栏；解析失败（含结构不完整）最多重试 1 次，再失败抛
  ``HandoffGenerationError``。

**读取与下游注入**（2026-10 从 ``agent/task_orchestrator.py`` 拆入，行为不变）：
``load_brief`` / ``load_handoff_document``（宽松容错，缺失 / 非法返回 None）与
``build_first_dispatch_context`` / ``build_redispatch_context``（§7 下游注入包
组装——只给**条目摘要 + 文件引用**，细节按需读文件，防上下文无界）。生成与
读取共用 ``artifacts_base`` 的路径规则，读到与写在同一处定义。

硬边界：仅标准库 + ``agent.task_plan``；无网络；落盘目录不存在则创建。
``TaskRunReport`` 仅作类型标注（``TYPE_CHECKING``）——运行时鸭子取值，
避免与 ``agent.task_session`` 互相导入（后者引用本模块的生成器）。
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from agent.llm_json import as_text, extract_json_object
from agent.task_plan import (
    TaskContract,
    handoff_item_lines,
    truncate_text,
    verify_spec_summary,
)

if TYPE_CHECKING:
    from agent.task_session import TaskRunReport

# brief.summary 的最大长度（字符数，§7："简报必须短"）。
SUMMARY_MAX_CHARS = 200
# 解析失败重试上限（不含首次）：即 LLM 至多被调 2 次。
_MAX_PARSE_RETRIES = 1


class HandoffGenerationError(Exception):
    """交接物 / 简报生成失败：LLM 输出重试后仍无法解析为合法结构。"""


@dataclass(frozen=True)
class HandoffDocument:
    """交接物文档：按 ``contract.handoff.items`` 逐项的结构化内容（§7）。"""

    # 所属阶段 id（与 TaskContract.id 一致）。
    task_id: str
    # 键 = 交接契约条目原文，值 = 该条目内容（未完成如实写）。
    items: dict[str, str]

    def to_dict(self) -> dict:
        """转成可 JSON 序列化的 dict（用 asdict，字段增删自动跟随）。"""
        return {"task_id": self.task_id, "items": dict(self.items)}

    @classmethod
    def from_dict(cls, payload: dict) -> "HandoffDocument":
        """从 dict 重建（缺失字段取默认值，JSON 往返无损）。"""
        return cls(
            task_id=payload.get("task_id", ""),
            items=dict(payload.get("items") or {}),
        )


@dataclass(frozen=True)
class CompletionBrief:
    """完成简报：计划层过程把控的唯一输入（§8，字段固定且必须短）。"""

    # 所属阶段 id（与 TaskContract.id 一致）。
    task_id: str
    # 做了什么（一句话，≤ SUMMARY_MAX_CHARS 字）。
    summary: str
    # 产出清单（POSIX 相对路径，供与契约产物核对）。
    produced: list[str]
    # 结论与测试结果。
    conclusions: str
    # 风险与已知限制。
    risks: str
    # 与契约的偏离说明（无偏离写空或"无"）。
    deviations: str

    def to_dict(self) -> dict:
        """转成可 JSON 序列化的 dict（用 asdict，字段增删自动跟随）。"""
        return {
            "task_id": self.task_id,
            "summary": self.summary,
            "produced": list(self.produced),
            "conclusions": self.conclusions,
            "risks": self.risks,
            "deviations": self.deviations,
        }

    @classmethod
    def from_dict(cls, payload: dict) -> "CompletionBrief":
        """从 dict 重建（缺失字段取默认值，JSON 往返无损）。"""
        return cls(
            task_id=payload.get("task_id", ""),
            summary=payload.get("summary", ""),
            produced=list(payload.get("produced") or []),
            conclusions=payload.get("conclusions", ""),
            risks=payload.get("risks", ""),
            deviations=payload.get("deviations", ""),
        )


def _as_posix_path(value: object) -> str:
    """路径归一为 POSIX 斜杠相对形式（AGENTS.md 两平台一致硬约束）。"""
    text = as_text(value).strip().replace("\\", "/")
    # 去掉前导 "./"，统一展示形态。
    while text.startswith("./"):
        text = text[2:]
    return text


def artifacts_base(
    workspace_root: str | Path,
    artifacts_dir: str,
    namespace: str = "",
) -> Path:
    """产物落盘根目录：``<workspace_root>/<artifacts_dir>[/<namespace>]``。

    ``namespace`` = 本次编排的 id（多编排并存时，两次编排里同名的阶段——比如都叫
    ``backend``——各写各自的 ``artifacts/<orch_id>/backend.handoff.json``，不会互相
    覆盖；此前只有单编排、按 ``<task_id>`` 平铺，第二次编排会把第一次的产物写掉）。

    空串 = **保持旧版平铺布局**：库调用与既有测试的路径口径因此完全不变。

    本函数是这条规则的**唯一定义**：`TaskSession._artifact_paths`、
    `HandoffGenerator._persist`、`TaskOrchestrator._load_handoff_document` 的公式回退
    都从同一处取根目录——三处各写一份正是"读到与写到不是同一个路径"这类 bug 的来源。
    """
    base = Path(workspace_root) / artifacts_dir
    return base / namespace if namespace else base


def build_generation_prompt(contract: TaskContract, *, extra_context: str = "") -> str:
    """构造交接生成的 user prompt（system 侧固定要求见 ``_SYSTEM_PROMPT``）。"""
    handoff_items = "\n".join(handoff_item_lines(contract.handoff.items))
    verify_text = verify_spec_summary(
        contract.verify,
        command_label="验收命令",
        artifact_label="验收产物",
    )
    sections = [
        f"任务 id：{contract.id}",
        f"宏观目标：{contract.title}",
        f"前置输入：{contract.input or '（无）'}",
        "确定性验收（已全部通过）：" + (verify_text or "（无）"),
        "交接物契约条目（必须逐项输出，键使用条目原文）：\n" + (handoff_items or "  （无）"),
    ]
    if extra_context.strip():
        sections.append(f"补充上下文（执行过程要点）：\n{extra_context.strip()}")
    return "\n\n".join(sections)


_SYSTEM_PROMPT = """你是任务交接物生成器。当前任务的确定性验收已通过，\
请完整生成提供给下一阶段的信息与给计划层的完成简报。只输出一个 JSON 对象，\
不要输出任何其他文字或代码围栏。格式：
{"handoff": {"<交接契约条目原文>": "<该条目内容>", ...}, \
"brief": {"summary": "<一句话，不超过200字>", "produced": ["<POSIX相对路径>"], \
"conclusions": "<结论与测试结果>", "risks": "<风险与已知限制>", \
"deviations": "<与契约的偏离说明>"}}
要求：handoff 的键必须严格使用给定条目原文、逐项输出，未完成的事项如实写\
（写明"未完成"与原因）；禁止"改进了若干文件"这类含糊表述，文件一律给出\
具体 POSIX 相对路径；brief 必须短。"""


class HandoffGenerator:
    """验收通过后的交接物 / 简报生成器（一次 LLM 交互，两份输出，落盘）。"""

    def __init__(
        self,
        llm,
        *,
        workspace_root: str | Path = ".",
        artifacts_dir: str = "artifacts",
        artifacts_namespace: str = "",
    ) -> None:
        """``llm`` 只需 ``.chat(messages: list[dict]) -> str``。

        ``artifacts_namespace`` 为空 = 平铺到 ``artifacts_dir`` 根下（旧口径）；
        非空 = 落到 ``artifacts_dir/<namespace>/`` 下（编排路径传编排 id）。
        """
        self._llm = llm
        self._workspace_root = Path(workspace_root)
        self._artifacts_dir = artifacts_dir
        self._artifacts_namespace = artifacts_namespace

    # ---- LLM 交互与解析 -------------------------------------------------

    def _parse_response(self, raw: str, contract: TaskContract) -> tuple[HandoffDocument, CompletionBrief]:
        """解析单轮输出为两份文档；结构不合法返回 None（计入可重试失败）。"""
        candidate = extract_json_object(raw)
        if candidate is None:
            raise _ParseFailure("输出里找不到 JSON 对象", raw)
        try:
            payload = json.loads(candidate)
        except json.JSONDecodeError as error:
            raise _ParseFailure(f"JSON 解析失败（{error.msg}，位置 {error.pos}）", raw) from error
        if not isinstance(payload, dict):
            raise _ParseFailure("顶层必须是 JSON 对象", raw)
        handoff_raw = payload.get("handoff")
        brief_raw = payload.get("brief")
        if not isinstance(handoff_raw, dict):
            raise _ParseFailure("缺少 \"handoff\" 对象", raw)
        if not isinstance(brief_raw, dict):
            raise _ParseFailure("缺少 \"brief\" 对象", raw)
        # 结构级校验通过后，字段级缺失/类型错一律宽松归一，不因措辞问题重试。
        items: dict[str, str] = {}
        for key in contract.handoff.items:
            if key not in handoff_raw or handoff_raw[key] is None:
                items[key] = "（生成器未收到该项内容，按未完成/未知如实记录）"
            else:
                items[key] = as_text(handoff_raw[key])
        produced_raw = brief_raw.get("produced")
        if isinstance(produced_raw, list):
            produced = [_as_posix_path(item) for item in produced_raw if as_text(item).strip()]
            produced = [item for item in produced if item]
        elif as_text(produced_raw).strip():
            produced = [_as_posix_path(produced_raw)]
        else:
            produced = []
        brief = CompletionBrief(
            task_id=contract.id,
            summary=as_text(brief_raw.get("summary"))[:SUMMARY_MAX_CHARS],
            produced=produced,
            conclusions=as_text(brief_raw.get("conclusions")),
            risks=as_text(brief_raw.get("risks")),
            deviations=as_text(brief_raw.get("deviations")),
        )
        return HandoffDocument(task_id=contract.id, items=items), brief

    def generate(
        self, contract: TaskContract, *, extra_context: str = ""
    ) -> tuple[HandoffDocument, CompletionBrief]:
        """生成（并落盘）交接物与完成简报；解析两次仍失败抛 ``HandoffGenerationError``。

        单次 LLM 调用要求只输出一个 JSON（§7 交接与简报同源）；首轮解析失败
        （含结构不完整）时重试 1 次，重试 prompt 附上解析错误与上轮原文。
        """
        messages: list[dict] = [
            {"role": "system", "content": _SYSTEM_PROMPT},
            {"role": "user", "content": build_generation_prompt(contract, extra_context=extra_context)},
        ]
        attempts: list[tuple[str, str]] = []  # (解析错误, 上轮原文)
        for _ in range(_MAX_PARSE_RETRIES + 1):
            if attempts:
                error_text, previous_raw = attempts[-1]
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            f"上一轮输出无法解析：{error_text}\n"
                            f"上一轮原文：\n{previous_raw}\n\n"
                            "请重新输出：只输出一个合法 JSON 对象，"
                            "包含 \"handoff\" 与 \"brief\" 两个对象，格式同前。"
                        ),
                    }
                )
            raw = self._llm.chat(messages)
            try:
                result = self._parse_response(raw, contract)
            except _ParseFailure as failure:
                attempts.append((failure.reason, failure.raw_text))
                continue
            break
        else:  # 重试耗尽仍未解析成功
            detail = "；".join(
                f"第 {index + 1} 次尝试：{error}，原文尾部：{raw[-200:]}"
                for index, (error, raw) in enumerate(attempts)
            )
            raise HandoffGenerationError(
                f"任务 {contract.id!r} 的交接物生成失败"
                f"（重试 {_MAX_PARSE_RETRIES} 次后仍无法解析）。{detail}。"
            )

        document, brief = result
        self._persist(document, brief)
        return document, brief

    # ---- 落盘 -----------------------------------------------------------

    def _persist(self, document: HandoffDocument, brief: CompletionBrief) -> None:
        """写 ``<artifacts_base>/<task_id>.handoff.json`` 与 ``<task_id>.brief.json``。"""
        base = artifacts_base(
            self._workspace_root, self._artifacts_dir, self._artifacts_namespace
        )
        base.mkdir(parents=True, exist_ok=True)
        handoff_path = base / f"{document.task_id}.handoff.json"
        brief_path = base / f"{document.task_id}.brief.json"
        handoff_path.write_text(
            json.dumps(document.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8"
        )
        brief_path.write_text(
            json.dumps(brief.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8"
        )


class _ParseFailure(Exception):
    """内部用：单轮输出解析失败（reason + 原文），驱动重试。"""

    def __init__(self, reason: str, raw_text: str) -> None:
        super().__init__(reason)
        self.reason = reason
        self.raw_text = raw_text


# ---------------------------------------------------------------------------
# 读取与下游注入（§7；2026-10 从编排器拆入，行为不变）
# ---------------------------------------------------------------------------

# 交接物条目摘要的单条长度上限（§7 下游注入只给摘要，防上下文无界）。
HANDOFF_ITEM_MAX_CHARS = 600


def load_brief(
    report: "TaskRunReport", workspace_root: str | Path
) -> CompletionBrief | None:
    """读 ``brief_path`` 的 JSON → CompletionBrief；任何失败返回 None。

    调用方对 None 的口径：简报是唯一把控通道，不可读时按"评估失败默认
    接受"放行（不阻塞流水线），告警由调用方记。
    """
    brief_path = str(getattr(report, "brief_path", "") or "")
    if not brief_path:
        return None
    candidates = [Path(brief_path)]
    relative = Path(brief_path)
    if not relative.is_absolute():
        candidates.append(Path(workspace_root) / relative)
    for path in candidates:
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(payload, dict):
            continue
        try:
            return CompletionBrief.from_dict(payload)
        except Exception:  # noqa: BLE001 —— 结构异常按不可读处理
            continue
    return None


def load_handoff_document(
    task_id: str,
    handoff_path_hint: str = "",
    *,
    workspace_root: str | Path = ".",
    artifacts_dir: str = "artifacts",
    namespace: str = "",
) -> HandoffDocument | None:
    """读 ``<task_id>.handoff.json``（§7 下游注入，宽松容错，不算读产物内容）。

    候选顺序：hint（最近一次 accepted 会话报告携带的落盘路径，先按 cwd 相对、
    再按 workspace_root 相对解析）→ 落盘公式
    ``artifacts_base(workspace_root, artifacts_dir, namespace)/<task_id>.handoff.json``；
    缺失 / 不可解析一律返回 None（是否记 warning 由调用方决定）。

    hint 是**首选**且与命名空间无关（它来自记录里的真实落盘路径），因此跨编排
    复用上游交接物靠的是 hint；公式只是 hint 缺失时的兜底。
    """
    candidates: list[Path] = []
    if handoff_path_hint:
        hint = Path(handoff_path_hint)
        candidates.append(hint)
        if not hint.is_absolute():
            candidates.append(Path(workspace_root) / hint)
    candidates.append(
        artifacts_base(workspace_root, artifacts_dir, namespace)
        / f"{task_id}.handoff.json"
    )
    for path in candidates:
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(payload, dict):
            continue
        try:
            document = HandoffDocument.from_dict(payload)
        except Exception:  # noqa: BLE001 —— 宽松容错
            continue
        if document.items:
            return document
    return None


def build_first_dispatch_context(
    contract: TaskContract,
    accepted_handoff_paths: dict[str, str],
    *,
    workspace_root: str | Path = ".",
    artifacts_dir: str = "artifacts",
    namespace: str = "",
    warnings: list[str],
) -> str:
    """首次派发的下行注入包（§7 / T5b）：直接上游交接条目摘要。

    - 范围：``contract.depends_on`` 的**直接上游**（一层，不递归传递）；
    - 来源：各上游最近一次 accepted 会话落盘的 ``<upstream_id>.handoff.json``
      （宽松容错；缺失 / 非法 → 跳过该上游并记 warning，不阻塞派发）；
    - 无直接上游或全部缺失 → 空串（维持 ``run()`` 原形态）；
    - 条目值截断规则与接力重派一致（``HANDOFF_ITEM_MAX_CHARS``）。
    """
    sections: list[str] = []
    for dep in contract.depends_on:
        document = load_handoff_document(
            dep,
            accepted_handoff_paths.get(dep, ""),
            workspace_root=workspace_root,
            artifacts_dir=artifacts_dir,
            namespace=namespace,
        )
        if document is None:
            warnings.append(
                f"任务 {contract.id}：上游 {dep} 的交接物缺失或不可读，"
                "已跳过该上游注入。"
            )
            continue
        lines = [f"来自上游阶段 {dep} 的交接物条目摘要（细节按需读文件）："]
        for key, value in document.items.items():
            lines.append(
                f"- {key}：{truncate_text(str(value), HANDOFF_ITEM_MAX_CHARS)}"
            )
        sections.append("\n".join(lines))
    if not sections:
        return ""
    header = (
        "[上游交接物摘要] 请在上游交付的基础上继续，对已产出的内容不重做"
        "（§7 防重复工作）。"
    )
    return header + "\n\n" + "\n\n".join(sections)


def build_redispatch_context(
    contract: TaskContract,
    correction: str,
    brief: CompletionBrief,
    previous_report: "TaskRunReport",
    *,
    workspace_root: str | Path = ".",
    artifacts_dir: str = "artifacts",
    namespace: str = "",
) -> str:
    """接力重派的下行注入包：更正说明 + 上轮简报摘要 + 交接物条目摘要（§7）。"""
    lines = [
        "[计划层返工重派] 本会话为接力重派：原任务产物已通过确定性验收，"
        "请在其基础上按更正说明修复，不要推倒重做。",
        "",
        f"更正说明：{correction}",
        "",
        "上一轮完成简报摘要：",
        f"- summary：{brief.summary}",
        f"- produced：{('、'.join(brief.produced)) if brief.produced else '（无）'}",
        f"- conclusions：{brief.conclusions}",
        f"- risks：{brief.risks}",
        f"- deviations：{brief.deviations}",
    ]
    document = load_handoff_document(
        contract.id,
        str(getattr(previous_report, "handoff_path", "") or ""),
        workspace_root=workspace_root,
        artifacts_dir=artifacts_dir,
        namespace=namespace,
    )
    if document is not None and document.items:
        lines.append("")
        lines.append("上轮交接物条目摘要（细节按需读文件）：")
        for key, value in document.items.items():
            lines.append(f"- {key}：{truncate_text(str(value), HANDOFF_ITEM_MAX_CHARS)}")
    return "\n".join(lines)
