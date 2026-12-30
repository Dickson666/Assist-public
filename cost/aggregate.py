"""用量 / 成本聚合：桶结构、字段名与累加口径的**唯一**真源。

**为什么存在**：同一张"8 键桶 + 逐事件累加"的表在三处各写了一遍 ——
`webapp/backend/app/service.py`（管理后台用量页）、`tools/run_level3_regression.py`
（回归报表）、`cost/tracker.py`（进程内 `/cost` 汇总）。其中回归脚本的 docstring
直接写着"**照抄了 webapp 侧同一套聚合口径**，保证两处报表对得上"——
"照抄以保证一致"恰恰是反向的保证：一致性靠人记着同步，而且**已经分叉**：
webapp 用 `Decimal` 累加金额、回归脚本用 `float`，两份报表的 `total_cost` 从此
可能差最后几位，而注释声称"对得上"。

本模块只做聚合，不读文件、不碰环境（调用方自己读 JSONL 再喂进来），因此三个
调用方（含 `webapp/` 那个依赖 FastAPI 的子项目）都能直接用 —— 它只 import 标准库。

金额口径：桶内**恒用 `Decimal`**（比较与累加必须是精确十进制），只在出口
(`usage_public_dict`) 转成字符串；需要 `float` 的老报表（回归脚本）用
`aggregate_cost_events(..., decimal=False)` 显式声明，并把结果写进报表即可。
"""

from __future__ import annotations

from decimal import Decimal
from typing import Any, Iterable, Mapping

# 桶里的数值字段：四个 token 计数 + 缓存命中 / 未命中 + 调用次数。
# 新增字段只改这里（`empty_usage_bucket` / `accumulate_usage_event` 都跟着走，
# 两者必须同步；别在调用方各补一个 `bucket["x"] = ...`）。
_TOKEN_FIELDS = (
    "input_tokens",
    "output_tokens",
    "total_tokens",
    "cache_hit_tokens",
    "cache_miss_tokens",
)


def empty_usage_bucket(
    *,
    decimal: bool = True,
    with_estimated: bool = False,
) -> dict[str, Any]:
    """一个空的用量累加桶。

    `decimal=True`（默认）：`total_cost` 用 `Decimal("0")` 起手，做精确十进制累加；
    `False` 用 `0.0`。`with_estimated=True` 多带一个 `estimated_total_tokens`
    （进程内 `CostTracker` 用它区分"按价格估算的 token"与真实用量）。

    键集合与顺序固定：某个分组"只有 1 次调用"与"多次调用"必须返回同构的 dict，
    否则前端表格会随数据量出现/消失一列。
    """
    zero: Any = Decimal("0") if decimal else 0.0
    bucket: dict[str, Any] = {"requests": 0}
    for field in _TOKEN_FIELDS:
        bucket[field] = 0
    if with_estimated:
        bucket["estimated_total_tokens"] = 0
    bucket["total_cost"] = zero
    return bucket


def accumulate_usage_event(bucket: dict[str, Any], event: Mapping[str, Any]) -> None:
    """把一个成本事件（`logging.cost_path` 里的一行 JSON）累加进桶。

    宽容是刻意的：用量的读取路径只保证"每行是 JSON 对象"，字段缺不缺、金额能不能
    解析都不保证（`_read_jsonl` 也会跳过坏行）。因此数值逐字段 `int(... or 0)` 兜底、
    金额用 try 兜住转换失败并跳过——**一行脏数据不该让整个用量页失败**。
    """
    bucket["requests"] = int(bucket.get("requests") or 0) + 1
    for field in _TOKEN_FIELDS:
        bucket[field] = int(bucket.get(field) or 0) + int(event.get(field) or 0)
    try:
        cost = Decimal(str(event.get("total_cost") or "0"))
    except Exception:
        # 金额解析失败：跳过这一笔，其余字段照常累加（见 docstring 的宽容口径）。
        return
    # 累加的**精度跟着桶走**：桶是 Decimal 起手就精确累加，是 float 起手（既有
    # float 报表）就转成 float 再累加。曾经这里只做 Decimal 加法，float 桶一加
    # 就抛 TypeError 并被上面的宽容分支吞掉 —— 于是 `decimal=False` 的报表
    # `total_cost` 恒为 0，且不报错。
    if isinstance(bucket["total_cost"], Decimal):
        bucket["total_cost"] = bucket["total_cost"] + cost
    else:
        bucket["total_cost"] = float(bucket["total_cost"]) + float(cost)


def cache_hit_rate(bucket: Mapping[str, Any]) -> float:
    """缓存命中率（0.0 ~ 1.0）；分母为 0 时回 0.0（而不是抛 ZeroDivisionError）。"""
    hit = int(bucket.get("cache_hit_tokens") or 0)
    miss = int(bucket.get("cache_miss_tokens") or 0)
    return hit / (hit + miss) if (hit + miss) > 0 else 0.0


def usage_public_dict(bucket: Mapping[str, Any]) -> dict[str, Any]:
    """出口视图：把 `total_cost` 转成字符串，其余字段原样。

    只在出口转换而不在累加时转，是因为 `Decimal` 与 `int` 可以混算，而 JSON 不能
    序列化 `Decimal`；字符串形式也让前端拿到精确值而不是浮点近似。
    """
    result = dict(bucket)
    result["total_cost"] = str(bucket["total_cost"])
    return result


def aggregate_cost_events(
    events: Iterable[Mapping[str, Any]],
    *,
    decimal: bool = False,
) -> dict[str, Any]:
    """把一批成本事件聚合成单张用量桶（含 `cache_hit_rate`）。

    `decimal=False` 是为了兼容既有的 float 报表（`tools/run_level3_regression.py`
    把 `total_cost` 直接写进 JSON 报表，不经过 `usage_public_dict`）。
    """
    bucket = empty_usage_bucket(decimal=decimal)
    for event in events:
        accumulate_usage_event(bucket, event)
    bucket["cache_hit_rate"] = cache_hit_rate(bucket)
    return bucket
