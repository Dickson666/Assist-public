"""把供应方 usage 与价格表换算成一次调用的费用明细。

职责：纯函数换算层——输入 `usage`（供应方原始 token 统计）与 `ModelPricing`
（可能为 None），输出不可变的 `CostBreakdown`。不做 IO、不累加、不落盘
（累加与落盘在 cost/tracker.py）。

关键设计不变量：
- **永远返回结果，不抛异常**：usage 缺字段、类型不对、价格查不到都只是"少算/记 0"。
  成本统计属于观测性功能，绝不能因为一个字段异常就打断 LLM 调用。
- **字段名双口径容错**：输入同时接受 OpenAI 风格（`prompt_tokens` /
  `completion_tokens` / `prompt_tokens_details.cached_tokens`）与通用风格
  （`input_tokens` / `output_tokens`），`or` 链保证任一侧存在即可用。
- **`priced=False` 是可预期的状态**：价格表里没有该模型时返回全 0 金额，
  调用方（tracker）据此在日志里留下 `priced` 标记，便于区分"真的没花钱"与
  "没查到价格"，不要把它当成错误。
- **输入侧计价分三种口径，按优先级判定**（顺序即优先级，改动会影响金额）：
  1. DeepSeek 口径：usage 里给了 `prompt_cache_hit_tokens` / `..._miss_tokens`
     且 provider 是 deepseek → 两段分别乘各自单价；
  2. OpenAI 口径：usage 给了 `cached_tokens` 且价格表有 `cached_input_per_million`
     → 命中段按缓存价、其余（`input_tokens - cached`，下限 0）按基准价；
  3. 无缓存信息 → 全部输入按基准价。
- 全程用 `Decimal`（token 数先转 Decimal 再乘除），与 pricing.py 保持一致的精度口径。
"""

from dataclasses import dataclass
from decimal import Decimal
from typing import Any

from cost.pricing import ModelPricing


@dataclass(frozen=True)
class CostBreakdown:
    """一次调用的费用明细（token 计数 + 金额 + 是否查到价格）。"""

    provider: str
    model: str
    input_tokens: int
    output_tokens: int
    # OpenAI 口径的缓存命中输入 token 数（prompt_tokens_details.cached_tokens）。
    cached_input_tokens: int
    # DeepSeek 口径的命中 / 未命中输入 token 数（两段相加才是总输入）。
    cache_hit_input_tokens: int
    cache_miss_input_tokens: int
    total_tokens: int
    input_cost: Decimal
    output_cost: Decimal
    total_cost: Decimal
    currency: str
    # False = 价格表里没有这个 (provider, model)，金额全为 0（不是错误，见模块 docstring）。
    priced: bool


def calculate_cost(
    *,
    provider: str,
    model: str,
    usage: dict[str, Any] | None,
    pricing: ModelPricing | None,
) -> CostBreakdown:
    """计算一次调用的费用明细（usage 可为 None，价格可为 None）。"""
    usage = usage or {}
    # `or` 链同时兼容两种字段命名；缺失时统一记 0（不要用 get 的默认值 +
    # 显式判 None，`or` 让 "0" 与 None 走同一条兜底路径，行为更一致）。
    input_tokens = int(usage.get("prompt_tokens") or usage.get("input_tokens") or 0)
    output_tokens = int(
        usage.get("completion_tokens") or usage.get("output_tokens") or 0
    )
    # 供应方给了 total 就直接信它；没给才用两段相加（供应方可能把缓存 token
    # 算进 total 的方式不同，自算会与服务端账单对不上）。
    total_tokens = int(usage.get("total_tokens") or input_tokens + output_tokens)

    prompt_details = usage.get("prompt_tokens_details") or {}
    cached_input_tokens = int(prompt_details.get("cached_tokens") or 0)
    cache_hit_input_tokens = int(usage.get("prompt_cache_hit_tokens") or 0)
    cache_miss_input_tokens = int(usage.get("prompt_cache_miss_tokens") or 0)

    if pricing is None:
        # 未登记价格的模型：仍然回填 token 计数（用量统计依然有效），金额记 0。
        return CostBreakdown(
            provider=provider,
            model=model,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cached_input_tokens=cached_input_tokens,
            cache_hit_input_tokens=cache_hit_input_tokens,
            cache_miss_input_tokens=cache_miss_input_tokens,
            total_tokens=total_tokens,
            input_cost=Decimal("0"),
            output_cost=Decimal("0"),
            total_cost=Decimal("0"),
            currency="USD",
            priced=False,
        )

    # 口径 1：DeepSeek 的命中/未命中两段计费。注意这里比较的是**原样传入**的
    # provider 字符串（不像 get_pricing 那样先 lower()），因此 caller 必须传小写
    # "deepseek"，否则会静默落到后面的口径分支、把缓存收益算丢。
    if provider == "deepseek" and (cache_hit_input_tokens or cache_miss_input_tokens):
        input_cost = _per_million_cost(
            cache_hit_input_tokens,
            pricing.cache_hit_input_per_million or pricing.input_per_million,
        ) + _per_million_cost(
            cache_miss_input_tokens,
            pricing.cache_miss_input_per_million or pricing.input_per_million,
        )
    # 口径 2：OpenAI 的"命中缓存 token 数"口径；只有价格表登记了缓存价才走。
    elif cached_input_tokens and pricing.cached_input_per_million is not None:
        # 未命中部分 = 总输入 - 命中数，下限 0：供应方偶尔会给出
        # cached > prompt 的脏数据，负 token 会算出负金额。
        uncached_input_tokens = max(input_tokens - cached_input_tokens, 0)
        input_cost = _per_million_cost(
            cached_input_tokens,
            pricing.cached_input_per_million,
        ) + _per_million_cost(uncached_input_tokens, pricing.input_per_million)
    else:
        # 口径 3：没有任何缓存信息，全部按基准价。
        input_cost = _per_million_cost(input_tokens, pricing.input_per_million)

    output_cost = _per_million_cost(output_tokens, pricing.output_per_million)
    # 金额相加保持 Decimal 精确；展示层的舍入由各调用方决定（tracker 存 str）。
    total_cost = input_cost + output_cost

    return CostBreakdown(
        provider=provider,
        model=model,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cached_input_tokens=cached_input_tokens,
        cache_hit_input_tokens=cache_hit_input_tokens,
        cache_miss_input_tokens=cache_miss_input_tokens,
        total_tokens=total_tokens,
        input_cost=input_cost,
        output_cost=output_cost,
        total_cost=total_cost,
        # 币种来自价格表（当前都是 USD）；未登记价格的路径硬编码 "USD"。
        currency=pricing.currency,
        priced=True,
    )


def _per_million_cost(tokens: int, price_per_million: Decimal) -> Decimal:
    """token 数 × 每百万单价 ÷ 1000000（全程 Decimal，不经过 float）。"""
    return (Decimal(tokens) * price_per_million) / Decimal("1000000")
