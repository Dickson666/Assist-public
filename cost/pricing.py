"""模型价格表（费用计算的唯一真源）。

职责：以 `(provider, model)` 为键给出每百万 token 的单价，供
`cost/calculator.py` 换算成金额。

关键设计不变量：
- **单价一律是"每百万 token"的 USD 金额**，且用 `Decimal` 而非 float：
  费用会被累加展示给用户，二进制浮点会在累加里漂移出 0.0000000001 之类的脏值；
  Decimal 也避免 `0.14` 这类价格在源码里被写成二进制近似值。
- **键是 `(provider.lower(), model)`**：provider 查表时统一小写（见 `get_pricing`），
  model 先过 `_MODEL_ALIASES` 别名归一化（API 响应回传名 → 表内登记名）再**精确
  匹配**——大小写写错或不在别名表里的写法仍直接查不到价格（表现为
  `priced=False`，费用记 0），不会抛错。
- **两套缓存计费口径并存**，对应两家供应方的 usage 字段：
  - `cached_input_per_million`：OpenAI 口径，usage 里给"命中缓存的 token 数"，
    未命中部分按 `input_per_million` 计（计算见 calculator）；
  - `cache_hit_input_per_million` / `cache_miss_input_per_million`：DeepSeek 口径，
    usage 直接给出命中/未命中两段 token 数，分别计价。
  同一模型只应有其中一套有值；DeepSeek 条目保留 `input_per_million` 作为兜底单价。
- **查不到价格不是错误**：`get_pricing` 返回 None，calculator 产出
  `priced=False` 的零金额结果。宁可显示 0 也不要因为新模型没进表就让整个 turn 失败。
- 本表是硬编码快照，改价需要人工同步；新增模型时请同时更新
  `llm/deepseek.py` / `llm/chatgpt.py` / `llm/nvidia.py` 的 `MODELS` 说明常量。
"""

from dataclasses import dataclass
from decimal import Decimal


@dataclass(frozen=True)
class ModelPricing:
    """单个模型的计价参数（全部为 USD / 每百万 token）。"""

    provider: str
    model: str
    # 基准输入价：无缓存明细时按此价计全部输入 token。
    input_per_million: Decimal
    output_per_million: Decimal
    # ↓ OpenAI 口径：命中缓存的输入单价（未命中的部分按 input_per_million 补算）。
    cached_input_per_million: Decimal | None = None
    # ↓ DeepSeek 口径：usage 直接分两段给出 token 数，各自单价独立。
    cache_hit_input_per_million: Decimal | None = None
    cache_miss_input_per_million: Decimal | None = None
    currency: str = "USD"


# 价格快照（每百万 token，USD）。键 = (provider 小写, 模型名精确匹配)。
PRICING: dict[tuple[str, str], ModelPricing] = {
    ("chatgpt", "gpt-5.5"): ModelPricing(
        provider="chatgpt",
        model="gpt-5.5",
        input_per_million=Decimal("5.00"),
        cached_input_per_million=Decimal("0.50"),
        output_per_million=Decimal("30.00"),
    ),
    ("chatgpt", "gpt-5.5-pro"): ModelPricing(
        provider="chatgpt",
        model="gpt-5.5-pro",
        input_per_million=Decimal("30.00"),
        output_per_million=Decimal("180.00"),
    ),
    ("chatgpt", "gpt-5.4"): ModelPricing(
        provider="chatgpt",
        model="gpt-5.4",
        input_per_million=Decimal("2.50"),
        cached_input_per_million=Decimal("0.25"),
        output_per_million=Decimal("15.00"),
    ),
    ("chatgpt", "gpt-5.4-mini"): ModelPricing(
        provider="chatgpt",
        model="gpt-5.4-mini",
        input_per_million=Decimal("0.75"),
        cached_input_per_million=Decimal("0.075"),
        output_per_million=Decimal("4.50"),
    ),
    ("chatgpt", "gpt-5.4-nano"): ModelPricing(
        provider="chatgpt",
        model="gpt-5.4-nano",
        input_per_million=Decimal("0.20"),
        cached_input_per_million=Decimal("0.02"),
        output_per_million=Decimal("1.25"),
    ),
    # DeepSeek 三条：命中缓存价约为未命中价的 2%~3%，是前缀缓存收益的来源
    # （docs/development-progress.md 的"会话级前缀快照"一节），也是为什么不能用
    # 逐轮工具选择改变前缀字节。
    ("deepseek", "deepseek-v4-flash"): ModelPricing(
        provider="deepseek",
        model="deepseek-v4-flash",
        input_per_million=Decimal("0.14"),
        cache_hit_input_per_million=Decimal("0.0028"),
        cache_miss_input_per_million=Decimal("0.14"),
        output_per_million=Decimal("0.28"),
    ),
    ("deepseek", "deepseek-v4-flash-vision-exp"): ModelPricing(
        provider="deepseek",
        model="deepseek-v4-flash-vision-exp",
        input_per_million=Decimal("0.22"),
        cache_hit_input_per_million=Decimal("0.007"),
        cache_miss_input_per_million=Decimal("0.22"),
        output_per_million=Decimal("0.66"),
    ),
    ("deepseek", "deepseek-v4-pro"): ModelPricing(
        provider="deepseek",
        model="deepseek-v4-pro",
        input_per_million=Decimal("0.435"),
        cache_hit_input_per_million=Decimal("0.003625"),
        cache_miss_input_per_million=Decimal("0.435"),
        output_per_million=Decimal("0.87"),
    ),
}


# 模型名别名归一化：把"API 响应体回传的模型名"映射回价格表的登记名。
# 背景：DeepSeek API 的响应体 model 字段回传的是服务端短别名，与请求参数里的
# 模型名不同（2026-09-30 实测：请求 "deepseek-v4-flash"，响应里是
# "deepseek-flash"）。记账链路（cost/tracker.py 的 `_call_and_record`）按约定
# 用响应里的真实模型名查价格表，不做这一步归一化就会整条链路 priced=False、
# `/cost` 显示 0。只做整名映射，不做模糊/前缀匹配，也不做兜底放行：表里没有
# 的模型仍返回 None（宁可显示 0 也不要算错钱）。新增别名时只加"实测见到的
# 回传名"，不要把推测的映射提前写进来。
_MODEL_ALIASES: dict[str, str] = {
    "deepseek-flash": "deepseek-v4-flash",
}


def get_pricing(provider: str, model: str) -> ModelPricing | None:
    """按 (provider, model) 查价格；未登记返回 None（不做模糊匹配、不抛异常）。

    只归一化 provider 的大小写；model 先查 `_MODEL_ALIASES` 别名表再精确匹配。
    别名表存在的原因是"API 返回名 ≠ 请求名"：DeepSeek 响应体的 model 字段回传
    服务端短别名（请求 "deepseek-v4-flash" 时响应里是 "deepseek-flash"），而
    tracker 按约定用响应名记账，不归一化就会全部查不到价格。别名只按整名替换，
    因此 "deepseek-v4-pro " 这种带空格或大小写不同的写法仍会查不到——调用方
    应使用配置里登记过的模型名。
    """
    return PRICING.get((provider.lower(), _MODEL_ALIASES.get(model, model)))
