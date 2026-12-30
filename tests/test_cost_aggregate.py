import unittest
from decimal import Decimal

from cost.aggregate import (
    aggregate_cost_events,
    accumulate_usage_event,
    cache_hit_rate,
    empty_usage_bucket,
    usage_public_dict,
)


class UsageBucketTest(unittest.TestCase):
    """用量桶的结构与累加口径（三处聚合共用一份，2026-11 收口）。"""

    def test_empty_bucket_shape_is_fixed(self):
        bucket = empty_usage_bucket()
        self.assertEqual(
            list(bucket),
            [
                "requests",
                "input_tokens",
                "output_tokens",
                "total_tokens",
                "cache_hit_tokens",
                "cache_miss_tokens",
                "total_cost",
            ],
        )
        # 默认用 Decimal 起手：金额累加必须是精确十进制。
        self.assertEqual(bucket["total_cost"], Decimal("0"))

    def test_estimated_field_is_opt_in(self):
        self.assertNotIn("estimated_total_tokens", empty_usage_bucket())
        bucket = empty_usage_bucket(with_estimated=True)
        self.assertEqual(bucket["estimated_total_tokens"], 0)
        # 进程内 CostTracker 的桶顺序：estimated 在 total_cost 之前。
        self.assertEqual(list(bucket)[-2:], ["estimated_total_tokens", "total_cost"])

    def test_requests_counts_one_per_event(self):
        """回归护栏：`requests` 必须等于事件数。

        曾经 webapp 的 `admin_usage` 把总计桶的 `requests` 预置成 `len(events)`，
        而累加又对每条事件 +1 —— 总计显示的是实际请求数的**两倍**，且总计与
        分项之和永远对不上。桶必须从空桶开始累加。
        """
        events = [
            {"input_tokens": 10, "output_tokens": 2, "total_cost": "0.5"},
            {"input_tokens": 5, "output_tokens": 1, "total_cost": "0.25"},
        ]
        bucket = aggregate_cost_events(events, decimal=True)
        self.assertEqual(bucket["requests"], len(events))
        # 分项桶从 0 起算，两种口径的 requests 必须一致。
        by_model: dict = {}
        for event in events:
            accumulate_usage_event(by_model.setdefault("m", empty_usage_bucket()), event)
        self.assertEqual(by_model["m"]["requests"], bucket["requests"])

    def test_decimal_cost_is_exact(self):
        bucket = empty_usage_bucket()
        for _ in range(3):
            accumulate_usage_event(bucket, {"total_cost": "0.1"})
        self.assertEqual(bucket["total_cost"], Decimal("0.3"))

    def test_float_cost_mode_for_existing_reports(self):
        bucket = aggregate_cost_events([{"total_cost": 0.1}], decimal=False)
        self.assertIsInstance(bucket["total_cost"], float)
        self.assertAlmostEqual(bucket["total_cost"], 0.1)

    def test_missing_and_bad_fields_are_tolerated(self):
        bucket = empty_usage_bucket()
        accumulate_usage_event(bucket, {})  # 全缺
        accumulate_usage_event(bucket, {"input_tokens": "7", "total_cost": "not-a-number"})
        accumulate_usage_event(bucket, {"input_tokens": None, "total_cost": None})
        self.assertEqual(bucket["requests"], 3)
        self.assertEqual(bucket["input_tokens"], 7)
        # 坏金额被跳过，但不超过 0 也不炸：桶里仍是 Decimal。
        self.assertEqual(bucket["total_cost"], Decimal("0"))

    def test_cache_hit_rate_handles_zero_denominator(self):
        self.assertEqual(cache_hit_rate(empty_usage_bucket()), 0.0)
        self.assertEqual(
            cache_hit_rate({"cache_hit_tokens": 3, "cache_miss_tokens": 1}), 0.75
        )

    def test_public_dict_stringifies_cost_only(self):
        bucket = empty_usage_bucket()
        accumulate_usage_event(bucket, {"total_cost": "0.5", "input_tokens": 4})
        public = usage_public_dict(bucket)
        self.assertEqual(public["total_cost"], "0.5")
        self.assertEqual(public["input_tokens"], 4)
        # 原桶不被改写（出口视图是拷贝）。
        self.assertIsInstance(bucket["total_cost"], Decimal)


if __name__ == "__main__":
    unittest.main()
