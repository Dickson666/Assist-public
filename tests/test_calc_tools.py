"""calc 工具的单元测试。

重点覆盖任务口径的五条硬约束，外加两条部署事实：
1. **典型算式求值**：四则 / 整除 / 取模 / 幂 / 括号 / 一元正负 / 白名单函数
   与常量；int 原样、float 抹掉二进制尾差（`0.1+0.2` → `0.3`）。
2. **注入一律拒绝**：`__import__` / 属性访问 / 下标 / lambda / f-string /
   非白名单调用……全部拒绝，且错误文案说人话（不带 traceback、不带路径）。
3. **除零与溢出是用户可读错误**，不是裸异常栈。
4. **表达式长度上限 200 字符**（边界：恰好 200 合法）。
5. **大数防护前置**：`9**9**9` 这类指数爆炸算式必须在**计算前**被拒绝——
   本用例若未来回归（防护被删掉），会以"长时间无响应 / 内存暴涨"的方式
   大声失败，这正是它存在的意义。
6. 部署事实：calc 随 `build_default_registry()` 注册（read_only、单参数、
   schema 与输出无路径），voice 模式 `tool_names` 含 `calc` 且语音模板
   同步提及（增删名单必须同步模板的约定）。
"""

import json
import unittest
from pathlib import Path

from agent_tools import ToolError, ToolPermission, build_default_registry
from agent_tools.calc_tools import MAX_EXPRESSION_LENGTH, CalcTool
from config import load_config, resolve_config_path

REPO_ROOT = Path(__file__).resolve().parents[1]
# 仓库受跟踪的配置：本机有 config.json（不进库）就用它，否则回退到公开模板
# config.example.json（见 config.resolve_config_path）。
REPO_CONFIG_PATH = Path(resolve_config_path(str(REPO_ROOT / "config.json")))


class CalcToolTest(unittest.TestCase):
    def setUp(self):
        self.tool = CalcTool()

    def _run(self, expression: str):
        return self.tool.invoke({"expression": expression})

    def test_typical_arithmetic(self):
        """典型算式：结果文本准确，int 保持 int、float 抹掉二进制尾差。"""
        expectations = {
            "1+2": "3",
            "37*4*1.15": "170.2",
            "0.1+0.2": "0.3",
            "10/4": "2.5",
            "7//2": "3",
            "7%3": "1",
            "2**10": "1024",
            "2**-1": "0.5",
            "(2+3)*4": "20",
            "-3+5": "2",
            "5*-2": "-10",
            "sqrt(4)": "2",
            "sqrt(2)": "1.41421356237",
            "round(3.14159, 2)": "3.14",
            "floor(2.7)": "2",
            "ceil(2.1)": "3",
            "abs(-5)": "5",
            "min(3,1,2)": "1",
            "max(3,1,2)": "3",
            "pi": "3.14159265359",
            "pow(2,10)": "1024",
        }
        for expression, expected in expectations.items():
            with self.subTest(expression=expression):
                result = self._run(expression)
                self.assertTrue(result.success)
                self.assertEqual(result.content, expected)

    def test_data_keeps_numeric_types(self):
        """data 里回传结构化结果：int 是 int、float 是 float，可 JSON 序列化。"""
        int_result = self._run("1+2")
        self.assertIsInstance(int_result.data["result"], int)
        self.assertEqual(int_result.data["expression"], "1+2")
        float_result = self._run("10/4")
        self.assertIsInstance(float_result.data["result"], float)
        # data 会被 GUI / trace 消费，必须能无损过 json.dumps。
        json.dumps(int_result.data)
        json.dumps(float_result.data)

    def test_unit_mess_inputs_rejected_with_readable_message(self):
        """单位混乱 / 口语式输入：拒绝且说人话，绝不抛栈。"""
        cases = {
            # 中文混进算式 → 语法错误。
            "37乘4": "语法无效",
            # 百分号不是运算符（15% 要先换算成 0.15 或 *1.15）。
            "37*4+15%": "语法无效",
            # 单位名不是白名单常量。
            "kg*12": "不认识的名字：kg",
            # 字符串不是数字。
            "1 + 'a'": "不是数字",
        }
        for expression, fragment in cases.items():
            with self.subTest(expression=expression):
                with self.assertRaises(ToolError) as ctx:
                    self._run(expression)
                message = str(ctx.exception)
                self.assertIn(fragment, message)
                self.assertNotIn("Traceback", message)

    def test_injection_attempts_rejected(self):
        """`__import__` 注入与其它非算术语法一律拒绝。"""
        injections = [
            "__import__('os').getcwd()",
            "().__class__",
            "eval('1+1')",
            "open('config.json')",
            "(lambda x: x+1)(1)",
            "lambda x: x+1",
            "True+1",
            "1 if 1 else 2",
            "f'{1+1}'",
            "[1,2]",
            "{1,2}",
            "{}",
            "min(*[1,2])",
            "round(1.5, ndigits=0)",
            "pi.real",
            "1<<3",
            "not 1",
            "sqrt(2)(3)",
            "(x:=1)",
            "'a'*3",
        ]
        for expression in injections:
            with self.subTest(expression=expression):
                with self.assertRaises(ToolError) as ctx:
                    self._run(expression)
                message = str(ctx.exception)
                # 拒绝文案必须可读：不带 traceback，也不夹带求值结果。
                self.assertNotIn("Traceback", message)

    def test_division_by_zero_readable(self):
        for expression in ("1/0", "5 // 0", "7 % 0"):
            with self.subTest(expression=expression):
                with self.assertRaises(ToolError) as ctx:
                    self._run(expression)
                self.assertIn("除零", str(ctx.exception))

    def test_overflow_readable(self):
        with self.assertRaises(ToolError) as ctx:
            self._run("10.0**400")
        self.assertIn("溢出", str(ctx.exception))

        # 负数开平方是定义域错误，同样是"说人话"而非裸 ValueError。
        with self.assertRaises(ToolError) as ctx:
            self._run("sqrt(-1)")
        self.assertIn("定义域", str(ctx.exception))

    def test_huge_exponent_rejected_before_computation(self):
        """`9**9**9` 必须在计算前被拒绝（大数防护前置，见测试模块 docstring）。"""
        with self.assertRaises(ToolError) as ctx:
            self._run("9**9**9")
        self.assertIn("过大", str(ctx.exception))
        # 乘法旁路同样被每一步的量级上限堵住。
        with self.assertRaises(ToolError) as ctx:
            self._run("2**9999*2**9999")
        self.assertIn("过大", str(ctx.exception))

    def test_expression_length_limit(self):
        # 恰好 200 字符合法（200 位数字，int 原样返回）。
        boundary = "1" * MAX_EXPRESSION_LENGTH
        self.assertEqual(len(boundary), MAX_EXPRESSION_LENGTH)
        self.assertEqual(self._run(boundary).content, boundary)

        with self.assertRaises(ToolError) as ctx:
            self._run("1" * (MAX_EXPRESSION_LENGTH + 1))
        self.assertIn(str(MAX_EXPRESSION_LENGTH), str(ctx.exception))

    def test_empty_expression_rejected(self):
        for expression in ("", "   "):
            with self.subTest(expression=repr(expression)):
                with self.assertRaises(ToolError):
                    self._run(expression)


class CalcRegistrationTest(unittest.TestCase):
    """注册与部署事实：默认注册表可见、schema 无路径、voice 名单与模板同步。"""

    def setUp(self):
        self.registry = build_default_registry()

    def test_calc_registered_as_read_only(self):
        tool = self.registry.get("calc")
        self.assertIsInstance(tool, CalcTool)
        self.assertIs(tool.permission, ToolPermission.READ_ONLY)

    def test_spec_has_single_expression_param_and_no_path(self):
        spec = self.registry.get("calc").tool_spec()
        properties = spec["parameters"]["properties"]
        self.assertEqual(list(properties), ["expression"])
        self.assertEqual(spec["parameters"]["required"], ["expression"])
        # "工具面没有路径"：schema 全文不出现 path 字样（与 note 工具同一取向）。
        spec_json = json.dumps(spec, ensure_ascii=False)
        self.assertNotIn("path", spec_json.lower())

    def test_voice_mode_lists_calc_and_template_is_synced(self):
        """voice `tool_names` 含 calc，且语音模板同步提及（增删名单必须同步模板）。"""
        config = load_config(str(REPO_CONFIG_PATH))
        self.assertIn("calc", config.agent_modes.modes["voice"].tool_names)
        template = (REPO_ROOT / "prompt" / "mode_voice_tool_use.prompt").read_text(
            encoding="utf-8"
        )
        self.assertIn("calc", template)


if __name__ == "__main__":
    unittest.main()
