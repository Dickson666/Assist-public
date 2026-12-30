"""`time_context` 单测：时间戳格式、追加语义与幂等（纯逻辑，不碰磁盘/网络）。

覆盖的不变量（见 `time_context.py` 模块 docstring）：
1. 时间戳追加在用户原话**之后**（tail 侧），原话逐字节保留；
2. 空消息不追加；
3. 幂等：已带标记的文本不重复追加；
4. 格式含日期 / 时间 / 星期 / 时区偏移，naive 时间按本机时区解释。
"""

import unittest
from datetime import datetime, timedelta, timezone

from time_context import (
    MARKER,
    _format_offset,
    attach_time_stamp,
    format_time_stamp,
    time_stamp_line,
)


def _beijing_moment() -> datetime:
    return datetime(2026, 9, 30, 2, 15, 33, tzinfo=timezone(timedelta(hours=8)))


class FormatOffsetTest(unittest.TestCase):
    """偏移串渲染：与"本机在哪个时区"无关，因此直接测格式化函数。"""

    def test_whole_hours(self):
        self.assertEqual(_format_offset(timedelta(hours=8)), "UTC+08:00")
        self.assertEqual(_format_offset(timedelta(hours=-5)), "UTC-05:00")
        self.assertEqual(_format_offset(timedelta(0)), "UTC+00:00")

    def test_half_hour_and_minute_offsets(self):
        self.assertEqual(
            _format_offset(timedelta(hours=5, minutes=30)), "UTC+05:30"
        )
        self.assertEqual(
            _format_offset(timedelta(hours=-3, minutes=-30)), "UTC-03:30"
        )

    def test_none_is_treated_as_utc(self):
        self.assertEqual(_format_offset(None), "UTC+00:00")


class FormatTimeStampTest(unittest.TestCase):
    def test_fixed_moment_renders_date_time_weekday_and_offset(self):
        # 本机时区（UTC+08:00）下，同一时刻的 naive 与 aware 写法输出一致。
        self.assertEqual(
            format_time_stamp(_beijing_moment()),
            "2026-09-30 02:15:33 周三 · UTC+08:00（本机本地时间）",
        )

    def test_naive_moment_is_interpreted_as_local(self):
        text = format_time_stamp(datetime(2026, 9, 30, 2, 15, 33))
        self.assertRegex(text, r"^2026-09-30 02:15:33 周三 · UTC[+-]\d{2}:\d{2}（本机本地时间）$")

    def test_other_zone_moment_keeps_the_same_instant(self):
        # 别处的钟点（UTC+05:30）换算到本机时区后，与等价的 UTC 写法必须一致。
        moment = datetime(
            2026, 6, 1, 12, 0, tzinfo=timezone(timedelta(hours=5, minutes=30))
        )
        self.assertEqual(
            format_time_stamp(moment),
            format_time_stamp(moment.astimezone(timezone.utc)),
        )

    def test_negative_offset_moment_keeps_the_same_instant(self):
        moment = datetime(2026, 1, 2, 23, 5, 0, tzinfo=timezone(timedelta(hours=-5)))
        self.assertEqual(
            format_time_stamp(moment),
            format_time_stamp(moment.astimezone(timezone.utc)),
        )
        # 输出永远带**本机**偏移，而不是输入时刻的偏移。
        self.assertRegex(format_time_stamp(moment), r"UTC[+-]\d{2}:\d{2}（本机本地时间）$")


class AttachTimeStampTest(unittest.TestCase):
    def test_stamp_is_appended_after_user_text(self):
        result = attach_time_stamp("现在几点了？", _beijing_moment())
        self.assertEqual(
            result,
            "现在几点了？\n[当前时间 2026-09-30 02:15:33 周三 · UTC+08:00（本机本地时间）]",
        )
        self.assertTrue(result.startswith("现在几点了？\n"))

    def test_original_text_is_not_mutated(self):
        original = "现在几点了？"
        attach_time_stamp(original, _beijing_moment())
        self.assertEqual(original, "现在几点了？")

    def test_multiline_body_keeps_lines_intact(self):
        body = "第一行\n第二行"
        result = attach_time_stamp(body, _beijing_moment())
        self.assertTrue(result.startswith(body + "\n"))
        self.assertEqual(result.count(MARKER), 1)

    def test_idempotent_when_marker_already_present(self):
        once = attach_time_stamp("你好", _beijing_moment())
        self.assertEqual(attach_time_stamp(once, _beijing_moment()), once)

    def test_blank_or_none_message_is_returned_unchanged(self):
        self.assertEqual(attach_time_stamp("", _beijing_moment()), "")
        self.assertEqual(attach_time_stamp("   \n", _beijing_moment()), "   \n")
        self.assertEqual(attach_time_stamp(None, _beijing_moment()), "")

    def test_stamp_line_shape_and_single_marker(self):
        line = time_stamp_line(_beijing_moment())
        self.assertEqual(
            line,
            "[当前时间 2026-09-30 02:15:33 周三 · UTC+08:00（本机本地时间）]",
        )
        self.assertEqual(line.count(MARKER), 1)

    def test_real_clock_call_produces_a_stamp(self):
        # 不注入 now 的真实调用：只验证形状，避免对运行时刻做脆弱断言。
        result = attach_time_stamp("你好")
        self.assertRegex(
            result,
            r"^你好\n\[当前时间 \d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2} 周. · UTC[+-]\d{2}:\d{2}（本机本地时间）\]$",
        )


if __name__ == "__main__":
    unittest.main()
