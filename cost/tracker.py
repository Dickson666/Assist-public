"""成本/用量记账与会话日志（进程内累计 + JSONL 落盘）。

职责：
- `CostTracker`：累计每一次 LLM 调用的费用（`CostEvent`），按"阶段 kind"聚合，
  可选追加写入 `logs/costs.jsonl`，并给 CLI `/cost` 与 GUI 成本面板提供 `summary()`。
- `CostTrackingLLM`：装饰器式包装任意 `BaseLLM`，在每次调用后自动记账。
- `ConversationTraceLogger`：把完整的请求/响应消息写入 `logs/llm_conversations.jsonl`，
  用于排查"prompt 到底长什么样"。
- `llm_call_scope`：给"非直接调用方"（mediator / memory / skills）标注调用语义的入口。

关键设计不变量：
- **累计只在进程内**：`self.events` 是普通列表，进程重启即清零；持久化只发生在成本
  JSONL 与 conversation JSONL 里（历史统计靠读日志，不靠内存）。
- **调用语义靠 ContextVar 传递，不靠参数**：`CostTrackingLLM` 在装饰器上拿不到
  "这次调用是 mediator 还是主循环"，于是由调用方用 `with tracker.scope(kind, ...)`
  声明；未声明时 kind 落为 `"unclassified"`。用 ContextVar 而不是实例属性，
  是为了让并发会话（GUI 多连接）与嵌套 scope 互不串味。
- **labels 逐层合并、user_visible 逐层继承**：内层只覆盖自己显式给出的字段，
  这样"整体标记为用户可见、个别子调用标为后台"这类组合才写得出来。
- **金额一律以字符串落盘**（`_write_event` 里把 Decimal 换成 `str`）：JSON 没有
  Decimal 类型，直接 `json.dumps` 会抛 TypeError；`summary()` 同样返回字符串，
  保证展示层拿到的是精确十进制文本而不是二进制浮点近似。
- **记账失败不得影响主流程**：`record` 只在拿到响应后追加；异常路径只写会话日志、
  不写成本事件（没有 usage 无从计价），且原异常照常向上抛（`raise` 而非吞掉）。
- **conversation 日志含 prompt 全文**（含用户输入与记忆内容），属敏感数据，
  默认只在本地 `logs/` 下；配置项见 docs/config-reference.md `logging` 节。
"""

import json
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any, Callable, Iterator

from cost.aggregate import cache_hit_rate, empty_usage_bucket
from cost.calculator import CostBreakdown, calculate_cost
from cost.estimator import estimate_messages_tokens, estimate_text_tokens
from cost.pricing import get_pricing
from llm import BaseLLM, LLMResponse, Message, MultimodalMessage
from llm.streaming import LLMStreamDelta


@dataclass(frozen=True)
class LLMCallContext:
    """当前调用所处的语义上下文（由 `scope` 通过 ContextVar 注入）。"""

    # 调用阶段：如 "mediator_preprocess" / "memory_compact" / "agent_turn"。
    # 未在 scope 内调用时为 "unclassified"——发现这个值出现在 summary 里，
    # 通常说明某条调用路径忘了标注。
    kind: str = "unclassified"
    # 附加维度（如会话 id、工具名），用于按标签进一步筛选。
    labels: dict[str, str] = field(default_factory=dict)
    # 三态：True/False 表示"这次调用是否面向用户"；None 表示未知（由外层继承）。
    # 用 None 而不是 False，是为了让"显式标记为后台"与"根本没标记"可区分。
    user_visible: bool | None = None


# 当前上下文的载体。默认值让"没进任何 scope"也能安全取值，无需到处判 None。
# ContextVar 而非全局变量：GUI 后端并发处理多会话时各自持有独立副本。
_CURRENT_CONTEXT: ContextVar[LLMCallContext] = ContextVar(
    "cost_call_context",
    default=LLMCallContext(),
)


@dataclass(frozen=True)
class CostEvent:
    """一次 LLM 调用的成本事件（内存载体与 JSONL 记录同构）。"""

    timestamp: str
    provider: str
    model: str
    kind: str
    labels: dict[str, str]
    user_visible: bool | None
    # ↓ 供应方上报的真实 token 数（可能与估算值差距较大，账单以此为准）。
    input_tokens: int
    output_tokens: int
    total_tokens: int
    # ↓ 本地估算值：仅在没有 usage（如请求失败、供应方不返回）时提供"量级参考"，
    # 绝不能用于对外报账（估算规则见 cost/estimator.py）。
    estimated_input_tokens: int
    estimated_output_tokens: int
    estimated_total_tokens: int
    input_cost: Decimal
    output_cost: Decimal
    total_cost: Decimal
    currency: str
    # False = 价格表未登记该模型，金额为 0（见 cost/calculator.py）。
    priced: bool
    # 供应方原始 usage，原样保留便于事后核对计价口径。
    usage: dict[str, Any] | None
    cache_hit_tokens: int = 0
    cache_miss_tokens: int = 0
    # 思考模式的推理文本：只作观测（不参与协议解析），落盘便于排查。
    reasoning_content: str | None = None


@dataclass(frozen=True)
class ConversationEvent:
    """一次完整会话往返（请求消息 + 响应或错误）的日志记录。"""

    timestamp: str
    provider: str
    model: str
    kind: str
    labels: dict[str, str]
    user_visible: bool | None
    messages: list[Message]
    response_content: str | None = None
    reasoning_content: str | None = None
    usage: dict[str, Any] | None = None
    raw_response: dict[str, Any] | None = None
    # 失败时记录 "异常类型: 消息"；失败事件没有 response_* 字段。
    error: str | None = None


class ConversationTraceLogger:
    """Writes full LLM request/response messages to JSONL for prompt debugging."""

    def __init__(
        self,
        log_path: str = "logs/llm_conversations.jsonl",
        *,
        enabled: bool = True,
    ) -> None:
        self.log_path = Path(log_path)
        self.enabled = enabled
        # 同时保留内存副本：便于测试与"本次进程发了哪些 prompt"的即时查询。
        # 注意它只增不减，长会话会持有全部历史消息（见 record 的浅拷贝说明）。
        self.events: list[ConversationEvent] = []

    def record(
        self,
        *,
        provider: str,
        model: str,
        messages: list[Message],
        response: LLMResponse | None = None,
        error: str | None = None,
    ) -> ConversationEvent:
        """记录一次往返（成功传 `response`，失败传 `error`），并落盘。

        model 优先取响应里的真实模型名（可能因别名/路由与请求值不同），
        缺失时回落到请求时使用的 model。
        """
        context = _CURRENT_CONTEXT.get()
        event = ConversationEvent(
            timestamp=datetime.now(timezone.utc).isoformat(),
            provider=provider,
            model=(response.model if response and response.model else model),
            kind=context.kind,
            labels=context.labels,
            user_visible=context.user_visible,
            # 逐条浅拷贝：避免调用方随后 mutate 消息影响已落盘事件的内容。
            # 多模态消息的 content 是嵌套 list，浅拷贝不隔离其内部（已知取舍）。
            messages=[dict(message) for message in messages],
            response_content=response.content if response else None,
            reasoning_content=response.reasoning_content if response else None,
            usage=response.usage if response else None,
            raw_response=response.raw_response if response else None,
            error=error,
        )
        self.events.append(event)
        self._write_event(event)
        return event

    def _write_event(self, event: ConversationEvent) -> None:
        if not self.enabled:
            # 关闭时仍保留内存事件：enabled 只控制落盘（便于测试与只看内存的场景）。
            return
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.log_path.open("a", encoding="utf-8") as log_file:
            log_file.write(json.dumps(asdict(event), ensure_ascii=False) + "\n")


class CostTracker:
    """Tracks LLM usage cost and writes JSONL logs for later UI consumption."""

    def __init__(
        self,
        log_path: str = "logs/costs.jsonl",
        *,
        enabled: bool = True,
    ) -> None:
        self.log_path = Path(log_path)
        self.enabled = enabled
        # 进程内累计（重启清零，见模块 docstring）。
        self.events: list[CostEvent] = []

    def record(
        self,
        *,
        provider: str,
        model: str,
        usage: dict[str, Any] | None,
        messages: list[Message] | None = None,
        response_content: str = "",
        reasoning_content: str | None = None,
    ) -> CostEvent:
        """记一次调用：算金额 → 建事件 → 入内存 → 落盘。

        `kind` / `labels` / `user_visible` 不在此处传参，一律从当前
        `_CURRENT_CONTEXT` 取（见模块 docstring 的设计理由）。
        """
        # 缓存命中数按 OpenAI 口径取 prompt_tokens_details.cached_tokens；
        # 未命中数则用 prompt_tokens 减去命中数推导（DeepSeek 若不返回明细，
        # 这里会得到 0/全部未命中，只是缓存命中率失真，不影响金额口径）。
        details = (
            (usage.get("prompt_tokens_details") or {})
            if isinstance(usage, dict)
            else {}
        )
        cache_hit_tokens = int(details.get("cached_tokens") or 0)
        cache_miss_tokens = max(
            int((usage or {}).get("prompt_tokens") or 0) - cache_hit_tokens,
            0,
        )
        breakdown = calculate_cost(
            provider=provider,
            model=model,
            usage=usage,
            pricing=get_pricing(provider, model),
        )
        context = _CURRENT_CONTEXT.get()
        event = self._event_from_breakdown(
            breakdown,
            usage,
            context,
            # 估算值独立于真实 usage 记录：即使供应方给了 usage，也保留估算值
            # 作为"本地 tokenizer 视角"的对照。
            estimated_input_tokens=estimate_messages_tokens(messages or []),
            estimated_output_tokens=estimate_text_tokens(response_content),
            reasoning_content=reasoning_content,
            cache_hit_tokens=cache_hit_tokens,
            cache_miss_tokens=cache_miss_tokens,
        )
        self.events.append(event)
        self._write_event(event)
        return event

    @contextmanager
    def scope(
        self,
        kind: str,
        *,
        labels: dict[str, str] | None = None,
        user_visible: bool | None = None,
    ) -> Iterator[None]:
        """在 with 块内为所有 LLM 调用打上 kind/labels/user_visible。

        可嵌套：labels 与外层合并（内层同名键覆盖），user_visible 在**未显式给出**
        时继承外层（`None` 表示"不改变"，而不是"标记为未知"）。
        退出时用 reset(token) 精确复原（而不是重设 previous），
        保证异常路径与嵌套顺序都不会串状态。
        """
        previous = _CURRENT_CONTEXT.get()
        merged_labels = dict(previous.labels)
        merged_labels.update(labels or {})
        token = _CURRENT_CONTEXT.set(
            LLMCallContext(
                kind=kind,
                labels=merged_labels,
                user_visible=(
                    user_visible
                    if user_visible is not None
                    else previous.user_visible
                ),
            )
        )
        try:
            yield
        finally:
            # 必须放 finally：调用方抛异常时也要恢复上下文，
            # 否则后续调用会被错误地归到本次 kind 下。
            _CURRENT_CONTEXT.reset(token)

    def summary(self) -> dict[str, Any]:
        """按总量与 kind 聚合当前进程内的成本（供 `/cost` 与 GUI 面板）。

        金额字段用字符串返回（`str(Decimal)`）：既避免 float 误差，也避免 JSON
        序列化 Decimal 失败。`cache_hit_rate` 在无缓存数据时返回 0.0（而非除零）。
        """
        total_cost = sum((event.total_cost for event in self.events), Decimal("0"))
        input_tokens = sum(event.input_tokens for event in self.events)
        output_tokens = sum(event.output_tokens for event in self.events)
        total_tokens = sum(event.total_tokens for event in self.events)
        cache_hit_tokens = sum(event.cache_hit_tokens for event in self.events)
        cache_miss_tokens = sum(event.cache_miss_tokens for event in self.events)
        estimated_total_tokens = sum(
            event.estimated_total_tokens for event in self.events
        )
        # 分阶段累计：先建桶再逐事件填充，桶结构固定（含 total_cost 的 Decimal 初值），
        # 保证"某个 kind 只有 1 次调用"与"多次调用"返回同构的 dict。
        # 桶本身来自 `cost/aggregate.py`（与 webapp 用量页、Level 3 回归报表同一份
        # 结构定义）；`with_estimated=True` 是进程内特有的"估算 token"字段。
        by_kind: dict[str, dict[str, Any]] = {}
        for event in self.events:
            bucket = by_kind.setdefault(
                event.kind, empty_usage_bucket(with_estimated=True)
            )
            bucket["requests"] += 1
            bucket["input_tokens"] += event.input_tokens
            bucket["output_tokens"] += event.output_tokens
            bucket["total_tokens"] += event.total_tokens
            bucket["cache_hit_tokens"] += event.cache_hit_tokens
            bucket["cache_miss_tokens"] += event.cache_miss_tokens
            bucket["estimated_total_tokens"] += event.estimated_total_tokens
            bucket["total_cost"] += event.total_cost

        return {
            "requests": len(self.events),
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_tokens": total_tokens,
            "cache_hit_tokens": cache_hit_tokens,
            "cache_miss_tokens": cache_miss_tokens,
            "cache_hit_rate": cache_hit_rate(
                {
                    "cache_hit_tokens": cache_hit_tokens,
                    "cache_miss_tokens": cache_miss_tokens,
                }
            ),
            "estimated_total_tokens": estimated_total_tokens,
            "total_cost": str(total_cost),
            # 币种取最后一条事件：当前所有价格都是 USD，取末条只是兜底策略
            # （混用多币种时这个字段会失真，属于已知取舍）。
            "currency": self.events[-1].currency if self.events else "USD",
            # 按 kind 名字排序，输出稳定；total_cost 单独转字符串（其余为数字）。
            "by_kind": {
                kind: {
                    **{key: value for key, value in bucket.items() if key != "total_cost"},
                    "total_cost": str(bucket["total_cost"]),
                }
                for kind, bucket in sorted(by_kind.items())
            },
        }

    def _event_from_breakdown(
        self,
        breakdown: CostBreakdown,
        usage: dict[str, Any] | None,
        context: LLMCallContext,
        *,
        estimated_input_tokens: int,
        estimated_output_tokens: int,
        reasoning_content: str | None,
        cache_hit_tokens: int,
        cache_miss_tokens: int,
    ) -> CostEvent:
        """把换算结果与当前上下文组装成 CostEvent（时间戳在此刻取 UTC）。"""
        return CostEvent(
            timestamp=datetime.now(timezone.utc).isoformat(),
            provider=breakdown.provider,
            model=breakdown.model,
            kind=context.kind,
            labels=context.labels,
            user_visible=context.user_visible,
            input_tokens=breakdown.input_tokens,
            output_tokens=breakdown.output_tokens,
            total_tokens=breakdown.total_tokens,
            estimated_input_tokens=estimated_input_tokens,
            estimated_output_tokens=estimated_output_tokens,
            estimated_total_tokens=estimated_input_tokens + estimated_output_tokens,
            input_cost=breakdown.input_cost,
            output_cost=breakdown.output_cost,
            total_cost=breakdown.total_cost,
            currency=breakdown.currency,
            priced=breakdown.priced,
            usage=usage,
            cache_hit_tokens=cache_hit_tokens,
            cache_miss_tokens=cache_miss_tokens,
            reasoning_content=reasoning_content,
        )

    def _write_event(self, event: CostEvent) -> None:
        if not self.enabled:
            return
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        # asdict 会把 Decimal 原样带出，json.dumps 无法序列化 —— 三个金额字段
        # 先转字符串再写（内存中的事件仍保留 Decimal，不影响累计精度）。
        payload = asdict(event)
        payload["input_cost"] = str(event.input_cost)
        payload["output_cost"] = str(event.output_cost)
        payload["total_cost"] = str(event.total_cost)

        with self.log_path.open("a", encoding="utf-8") as log_file:
            log_file.write(json.dumps(payload, ensure_ascii=False) + "\n")


class CostTrackingLLM(BaseLLM):
    """LLM wrapper that records usage and estimated cost for every request."""

    def __init__(
        self,
        wrapped: BaseLLM,
        *,
        provider: str,
        model: str,
        tracker: CostTracker,
        conversation_logger: ConversationTraceLogger | None = None,
    ) -> None:
        # provider/model 由构造方显式给出（不从 wrapped 里探测）：包装层不认识
        # 供应方内部字段，配置才是唯一的语义来源。
        self.wrapped = wrapped
        self.provider = provider
        self.model = model
        self.tracker = tracker
        self.conversation_logger = conversation_logger

    def chat(self, messages: list[Message]) -> str:
        return self.chat_with_metadata(messages).content

    def chat_with_metadata(self, messages: list[Message]) -> LLMResponse:
        # 用 lambda 把调用延迟到记账函数内部：这样异常能在同一处被捕获并记录
        # （失败也要留 conversation 日志，否则最需要排查的那次调用反而没记录）。
        return self._call_and_record(
            messages,
            lambda: self.wrapped.chat_with_metadata(messages),
        )

    def chat_with_tools(
        self,
        messages: list[Message],
        tools: list[dict[str, Any]],
    ) -> LLMResponse:
        return self._call_and_record(
            messages,
            lambda: self.wrapped.chat_with_tools(messages, tools),
        )

    def chat_streaming(
        self,
        messages: list[Message],
        *,
        tools: list[dict[str, Any]] | None = None,
        on_delta: Callable[[LLMStreamDelta], None] | None = None,
    ) -> LLMResponse:
        """流式调用转发 + 记账（P1）：聚合结果按与非流式同一套账本记录一次。

        必须显式转发、不能依赖 `__getattr__`：透传会让调用绕过
        `_call_and_record`，cost 与 conversation 日志对所有流式调用**静默
        失明**——调用能成功，只是没有任何记录，比报错难查得多。
        增量经 on_delta 原样透传；记账发生在流结束之后（usage 取自聚合
        响应，供应方未回 usage 时走 tracker 的既有估算兜底）；中途失败则
        与非流式一致——只留 conversation 错误日志、不写成本事件、原异常上抛。
        """
        return self._call_and_record(
            messages,
            lambda: self.wrapped.chat_streaming(
                messages,
                tools=tools,
                on_delta=on_delta,
            ),
        )

    def chat_with_vision(self, messages: list[MultimodalMessage]) -> LLMResponse:
        """视觉调用与文本调用共用同一套成本账本（图片 token 也计入 usage）。"""
        # 必须显式转发：基类 `BaseLLM.chat_with_vision` 默认抛 NotImplementedError，
        # 而 chat.py / web/server.py / webapp 三个入口都用本类包装视觉客户端 ——
        # 不转发会让视觉能力在包装后彻底不可达，`image_view` 拿不到真实返回。
        return self._call_and_record(
            messages,
            lambda: self.wrapped.chat_with_vision(messages),
        )

    def __getattr__(self, name: str) -> Any:
        """把未显式转发的属性透传给被包装客户端。

        装饰器只为"需要记账的调用"写显式转发；其余能力若一概不可见，就会出现
        "包装后能力集合 ⊂ 被包装对象"的静默缺口。典型受害者是 `upload_file`：
        `agent_tools/vision_tools.py` 用 `getattr(client, "upload_file", None)`
        探测能力，不透传会让探测恒为 `None`，Files API 路径随之失效。

        透传同时保持了探测语义的**准确性**：被包装对象没有的能力，本类同样没有。
        """
        # 防御递归：`__init__` 尚未设置 wrapped、或请求的就是 wrapped 本身时，
        # 直接报缺失，而不是转去访问 self.wrapped。
        if name == "wrapped" or "wrapped" not in self.__dict__:
            raise AttributeError(name)
        return getattr(self.wrapped, name)

    def _call_and_record(
        self,
        messages: list[Message],
        call: Callable[[], LLMResponse],
    ) -> LLMResponse:
        """执行一次底层调用并记账；失败时只记会话日志，异常原样上抛。

        注意：**本包装类只转发 chat / chat_with_metadata / chat_with_tools**，
        不转发 `chat_with_vision` 与 `upload_file`——被包装客户端的这两个能力
        在包装后不可达（视觉调用会落到 `BaseLLM.chat_with_vision` 的
        NotImplementedError）。修改视觉链路时需要先补上转发。
        """
        try:
            response = call()
        except Exception as exc:
            if self.conversation_logger:
                # 失败也记一条：带上"异常类型: 消息"，便于对齐时间线。
                # 不写 cost 事件是因为没有 usage，计价无从谈起。
                self.conversation_logger.record(
                    provider=self.provider,
                    model=self.model,
                    messages=messages,
                    error=f"{type(exc).__name__}: {exc}",
                )
            raise
        if self.conversation_logger:
            self.conversation_logger.record(
                provider=self.provider,
                model=response.model or self.model,
                messages=messages,
                response=response,
            )
        # 记账用响应里的真实模型名（价格表按精确模型名匹配，别名会导致查不到价格）。
        self.tracker.record(
            provider=self.provider,
            model=response.model or self.model,
            usage=response.usage,
            messages=messages,
            response_content=response.content,
            reasoning_content=response.reasoning_content,
        )
        return response

    @contextmanager
    def scope(
        self,
        kind: str,
        *,
        labels: dict[str, str] | None = None,
        user_visible: bool | None = None,
    ) -> Iterator[None]:
        """转发到内部 tracker 的 scope（让调用方可以对 LLM 客户端直接开 scope）。"""
        with self.tracker.scope(kind, labels=labels, user_visible=user_visible):
            yield


@contextmanager
def llm_call_scope(
    llm_client: BaseLLM,
    kind: str,
    *,
    labels: dict[str, str] | None = None,
    user_visible: bool | None = None,
) -> Iterator[None]:
    """给任意 LLM 客户端标注调用语义（若它带 tracker）；否则静默直通。

    用 `getattr` 鸭子类型而不是 isinstance 检查 `CostTrackingLLM`：mediator /
    memory / skills 拿到的是注册表里的客户端，可能未包装（如测试里的 FakeLLM），
    这时记账自然不可用，但业务代码不该为此写分支——**未包装就退化为无操作**。
    """
    tracker = getattr(llm_client, "tracker", None)
    if isinstance(tracker, CostTracker):
        with tracker.scope(kind, labels=labels, user_visible=user_visible):
            yield
        return

    yield
