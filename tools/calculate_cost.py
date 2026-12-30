"""离线成本计算器：按 provider / model 与 token 数算一笔请求的预估费用。

用途是**排查与核对**，不是运行时组件：真正跑起来的记账走 `cost/` 里的
`CostTracker` / `CostTrackingLLM`（把真实 usage 落进 jsonl）。这里让你手动
喂 token 数，复算一次定价是否正确 —— 改价格表（`cost/pricing.py`）后应当先
用它验一遍，再去看真实日志。

用法：
  python tools/calculate_cost.py --provider deepseek --model deepseek-chat \\
      --input-tokens 1000 --output-tokens 500

注意几个参数是**不同厂商的不同缓存口径**，不要混填：
`--cached-input-tokens` 是 OpenAI 的 prompt_tokens_details.cached_tokens；
`--cache-hit-input-tokens` / `--cache-miss-input-tokens` 是 DeepSeek 的
prompt_cache_hit/miss_tokens。它们分别塞进 usage 字典的不同键，由定价层
自己挑自己认得的那些。
"""

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path


# 允许从任意工作目录调用：把仓库根插到 sys.path 首位，下面的 cost.* 才能 import。
# 这也解释了为什么 import 写在文件中部——必须在 sys.path 调整之后。
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from cost.calculator import calculate_cost
from cost.pricing import get_pricing


def build_parser() -> argparse.ArgumentParser:
    """命令行定义：provider / model 必填，token 各项默认 0。

    默认 0 而不是必填，是为了能只测「缓存价格」这一类单点问题（比如只想
    看 cache_hit 价格对不对，就不必编造输入输出 token 数）。
    """
    parser = argparse.ArgumentParser(description="Calculate estimated LLM request cost.")
    parser.add_argument("--provider", required=True, help="LLM provider")
    parser.add_argument("--model", required=True, help="LLM model")
    parser.add_argument("--input-tokens", type=int, default=0, help="Input tokens")
    parser.add_argument("--output-tokens", type=int, default=0, help="Output tokens")
    parser.add_argument(
        "--cached-input-tokens",
        type=int,
        default=0,
        help="OpenAI cached input tokens",
    )
    parser.add_argument(
        "--cache-hit-input-tokens",
        type=int,
        default=0,
        help="DeepSeek cache-hit input tokens",
    )
    parser.add_argument(
        "--cache-miss-input-tokens",
        type=int,
        default=0,
        help="DeepSeek cache-miss input tokens",
    )
    return parser


def main() -> None:
    """构造一份 usage 字典，调用定价层，把结果以 JSON 打到 stdout。"""
    args = build_parser().parse_args()
    # 手工拼一份「像真实 API 响应里的 usage」的结构：字段名刻意与上游一致
    # （OpenAI 的 prompt_tokens_details.cached_tokens、DeepSeek 的
    # prompt_cache_hit/miss_tokens），这样定价层可以用同一套解析逻辑处理
    # 真实响应与本次手填值。
    usage = {
        "prompt_tokens": args.input_tokens,
        "completion_tokens": args.output_tokens,
        "total_tokens": args.input_tokens + args.output_tokens,
        "prompt_tokens_details": {
            "cached_tokens": args.cached_input_tokens,
        },
        "prompt_cache_hit_tokens": args.cache_hit_input_tokens,
        "prompt_cache_miss_tokens": args.cache_miss_input_tokens,
    }

    # 价格表里查不到 (provider, model) 时 `get_pricing` 返回 None（不做模糊匹配、
    # 不报错），`calculate_cost` 收到 None 会**仍然回填 token 计数、金额记 0**。
    # 因此输出里 total_cost=0 有两种可能：真的不要钱，或模型名没登记 ——
    # 看着不对时先核对 `cost/pricing.py` 里的键名是否与传参完全一致。
    breakdown = calculate_cost(
        provider=args.provider,
        model=args.model,
        usage=usage,
        pricing=get_pricing(args.provider, args.model),
    )
    # breakdown 里的金额是 Decimal，json.dumps 不认识它；先 asdict 摊平，
    # 再把三个金额字段覆盖成字符串（保留精确值，不做 float 近似）。
    payload = asdict(breakdown)
    payload["input_cost"] = str(breakdown.input_cost)
    payload["output_cost"] = str(breakdown.output_cost)
    payload["total_cost"] = str(breakdown.total_cost)
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
