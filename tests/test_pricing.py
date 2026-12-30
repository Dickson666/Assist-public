import unittest
from decimal import Decimal

from cost.calculator import calculate_cost
from cost.pricing import get_pricing


class VisionPricingTest(unittest.TestCase):
    def test_vision_model_has_pricing(self):
        pricing = get_pricing("deepseek", "deepseek-v4-flash-vision-exp")
        self.assertIsNotNone(pricing)
        assert pricing is not None
        self.assertEqual(str(pricing.input_per_million), "0.22")
        self.assertEqual(str(pricing.cache_hit_input_per_million), "0.007")
        self.assertEqual(str(pricing.cache_miss_input_per_million), "0.22")
        self.assertEqual(str(pricing.output_per_million), "0.66")

    def test_vision_cost_calculates_deepseek_cache_split(self):
        pricing = get_pricing("deepseek", "deepseek-v4-flash-vision-exp")
        assert pricing is not None

        breakdown = calculate_cost(
            provider="deepseek",
            model="deepseek-v4-flash-vision-exp",
            usage={
                "prompt_tokens": 1000,
                "completion_tokens": 500,
                "prompt_cache_hit_tokens": 400,
                "prompt_cache_miss_tokens": 600,
            },
            pricing=pricing,
        )

        self.assertTrue(breakdown.priced)
        self.assertEqual(str(breakdown.input_cost), "0.0001348")
        self.assertEqual(str(breakdown.output_cost), "0.00033")
        self.assertEqual(str(breakdown.total_cost), "0.0004648")


class ModelAliasTest(unittest.TestCase):
    """get_pricing 的模型名别名归一化（API 返回名 ≠ 请求名）。

    背景（2026-09-30 实测）：请求 "deepseek-v4-flash" 时，DeepSeek 响应体的
    model 字段回传 "deepseek-flash"；记账用响应名查价格表，不归一化就会
    priced=False、/cost 显示 0。
    """

    def test_api_returned_alias_maps_to_registered_model(self):
        pricing = get_pricing("deepseek", "deepseek-flash")
        assert pricing is not None
        # 解析到的是登记条目本身，而不是别名造出来的新对象。
        self.assertEqual(pricing.model, "deepseek-v4-flash")
        self.assertEqual(str(pricing.input_per_million), "0.14")
        self.assertEqual(str(pricing.cache_hit_input_per_million), "0.0028")
        self.assertEqual(str(pricing.output_per_million), "0.28")

    def test_alias_lookup_equals_registered_entry(self):
        registered = get_pricing("deepseek", "deepseek-v4-flash")
        via_alias = get_pricing("deepseek", "deepseek-flash")
        assert registered is not None and via_alias is not None
        self.assertEqual(registered, via_alias)

    def test_unknown_model_still_returns_none(self):
        # 别名归一化不是兜底放行：表里没有的模型（拼错/未登记）仍返回 None，
        # 由上层记 priced=False 的零金额（宁可显示 0 也不要算错钱）。
        self.assertIsNone(get_pricing("deepseek", "unknown-model"))
        self.assertIsNone(get_pricing("deepseek", "deepseek-v5-flash"))

    def test_alias_only_applies_to_exact_name(self):
        # 别名按整名替换，不做子串/前缀/去空白匹配：变体写法仍查不到。
        self.assertIsNone(get_pricing("deepseek", "deepseek-flash "))
        self.assertIsNone(get_pricing("deepseek", "deepseek-flash-x"))


if __name__ == "__main__":
    unittest.main()
