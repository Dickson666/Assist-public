"""calc：白名单算式求值工具——让换算/计算不依赖 LLM 心算。

职责：
- `calc`：把一个算术表达式（如 `37*4*1.15`、`sqrt(2)`）安全求值并返回结果
  （READ_ONLY，无副作用、无路径）。

为什么是这个方案（先讲为什么）：
- 换算/计算是语音高频问题，而 LLM 心算不可靠（乘除与百分比混合尤其容易错）。
  要把这类问题交出去，执行器必须**最小且可靠**：主路径"只用标准库"的约束下，
  `ast.parse(mode="eval")` + 白名单遍历是最小可靠方案——不引第三方表达式库，
  也绝不 `eval()`（表达式来自模型输出，属于不可信输入）。
- **白名单而非黑名单**：只放行"算术确实需要"的语法（数字、四则/整除/取模/幂、
  一元正负、括号、少量常量与函数），其余一切节点（属性访问、下标、字符串、
  lambda、比较逻辑、f-string、非白名单调用……）一律拒绝。黑名单永远追不完
  绕过手法，白名单的拒绝面是封闭的。
- **映射表是静态字面量**：`sqrt → math.sqrt` 直接绑定函数对象，不经过
  `getattr(math, name)` 之类的链——"名字 → 实现"在代码里一眼可查，不给
  拼接/改名出危险函数留任何通路。`pow` 用内建而不是 `math.pow`：与 `**`
  运算符同语义、保留整数精确性（`math.pow` 一律转 float，整数幂会丢精度）。

关键设计不变量：
1. **大数防护前置**：`9**9**9` 这类算式真正求值要算出上亿位的整数，会长时间
   占住执行线程——必须在计算**之前**按"结果的位数"拒绝。上限取 10000 个
   二进制位（约 3000 位十进制数字）：远超语音换算的需要，同时保证结果转
   字符串永远不会碰到 CPython 的 int→str 位数安全上限（默认 4300 位）。
2. **一切失败都说人话且带结构化编码**：语法错、不认识的写法、除零、溢出统一经
   `run()` 的 `_fail()` 出口返回 `ToolResult.fail`（error 文案可读 +
   `data.error_code`/`expression` 可机读，2026-11），绝不抛栈——模型需要的是
   "能改正后重试"的观测。
3. **注册时机**：本工具无状态、无配置依赖，随 `build_default_registry()` 与
   EchoTool / 系统工具同层注册，因此三个入口（chat.py / web/server.py /
   webapp service.py）天然都在 `build_mode_runtimes()` 之前拿到它——后者会
   把工具 schema 冻结进各模式的前缀快照（前缀缓存不变量）。voice 模式按
   名单选工具，`tool_names` 里加了 `calc` 才可见（增删名单须同步
   prompt/mode_voice_tool_use.prompt，参数细节不进模板）。
4. **输出只有结果**：content 是结果文本（int 原样、float 用 12 位有效数字
   抹掉二进制尾差，如 `0.1+0.2` → `0.3`）；表达式等结构化信息放 `data`。
   工具不接触文件系统与网络，输出里不可能出现路径。

相关文档：docs/development-progress.md（工具集）、README.md、
prompt/mode_voice_tool_use.prompt（使用时机）。
"""

from __future__ import annotations

import ast
import math
import operator
from typing import Any, Callable

from agent_tools.base import (
    BaseTool,
    ToolArguments,
    ToolError,
    ToolPermission,
    ToolResult,
)
from agent_tools.registry import ToolRegistry

# 表达式长度上限：语音场景的算式都很短；上限的意义是给恶意超长输入一个
# 确定性的拒绝点，而不是让解析器去消化它。
MAX_EXPRESSION_LENGTH = 200

# int 结果的位数上限（二进制位）。约 3000 位十进制数字：一是语音换算用不到，
# 二是保证 str(result) 永远低于 CPython 的 int→str 位数上限（默认 4300 位），
# 格式化本身不会失败。见模块 docstring 的不变量 1。
_MAX_INT_BITS = 10_000

_TOO_LARGE_MESSAGE = (
    "计算结果过大：超出本工具支持的数值范围（约 3000 位数字），"
    "请缩小数值或分步计算。"
)


def _checked_pow(base: Any, exponent: Any) -> Any:
    """幂运算（`**` 与 `pow()` 共用）：先估结果量级，再真正计算。

    大整数幂的代价在计算本身——`9**9**9` 要算出上亿位的整数，事后检查来不及。
    两个 int 相乘式的估算 `base.bit_length() * exponent` 就是结果位数（上界），
    超限直接拒绝；float 幂走浮点路径，溢出由 OverflowError 兜底（见 run()）。
    必须先于下面的白名单表定义：表里静态绑定的是本函数对象。
    """
    if (
        isinstance(base, int)
        and isinstance(exponent, int)
        and exponent > 0
        and base.bit_length() * exponent > _MAX_INT_BITS
    ):
        raise ToolError(_TOO_LARGE_MESSAGE)
    return base ** exponent


def _bounded(value: Any) -> Any:
    """给每一步 int 结果设量级上限（见模块 docstring 的不变量 1）。

    `bit_length()` 是 O(1)，放在每个运算步骤上代价可忽略；它同时堵住
    "幂不过限但乘法越乘越大"的旁路（如 `(2**4999) * (2**4999)`）。
    """
    if isinstance(value, int) and value.bit_length() > _MAX_INT_BITS:
        raise ToolError(_TOO_LARGE_MESSAGE)
    return value


# 名字白名单 → 值。inf / nan 也放行：除零、溢出场景模型可能想显式表达极限。
_CONSTANTS: dict[str, float] = {
    "pi": math.pi,
    "e": math.e,
    "tau": math.tau,
    "inf": math.inf,
    "nan": math.nan,
}

# 函数白名单：名字 → (实现, 最小参数数, 最大参数数；None = 可变参数)。
# 实现全部是纯函数：sqrt / floor / ceil 取自 math，pow / abs / round / min / max
# 是内建（pow 选内建的理由见模块 docstring）。
_FUNCTIONS: dict[str, tuple[Callable[..., Any], int, int | None]] = {
    "sqrt": (math.sqrt, 1, 1),
    "pow": (_checked_pow, 2, 2),
    "abs": (abs, 1, 1),
    "round": (round, 1, 2),
    "min": (min, 1, None),
    "max": (max, 1, None),
    "floor": (math.floor, 1, 1),
    "ceil": (math.ceil, 1, 1),
}

# 二元 / 一元运算白名单（ast 运算符类型 → 纯函数）。除法用真除；
# `not`（ast.Not）与 `~`（ast.Invert）不是算术，不进表。
_BINARY_OPS: dict[type[ast.operator], Callable[[Any, Any], Any]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: _checked_pow,
}
_UNARY_OPS: dict[type[ast.unaryop], Callable[[Any], Any]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

# 拒绝时的可读提示：常见"非算术"节点用人话描述，其余退回 AST 节点名。
_REJECTED_NODE_HINTS: dict[type[ast.AST], str] = {
    ast.Attribute: "属性访问（如 x.y）",
    ast.Subscript: "下标访问（如 a[0]）",
    ast.Compare: "比较运算",
    ast.BoolOp: "and / or 逻辑运算",
    ast.Lambda: "lambda 表达式",
    ast.IfExp: "三元表达式",
    ast.List: "列表",
    ast.Tuple: "元组",
    ast.Dict: "字典",
    ast.Set: "集合",
    ast.JoinedStr: "f-string",
    ast.NamedExpr: "赋值表达式（:=）",
    ast.ListComp: "列表推导式",
    ast.SetComp: "集合推导式",
    ast.DictComp: "字典推导式",
    ast.GeneratorExp: "生成器表达式",
    ast.Starred: "解包（*args）",
}

# 白名单之外出现的运算符 → 展示符号（比 AST 类名更可读）。
_REJECTED_OP_SYMBOLS: dict[type[ast.AST], str] = {
    ast.Not: "not",
    ast.Invert: "~",
    ast.LShift: "<<",
    ast.RShift: ">>",
    ast.BitOr: "|",
    ast.BitAnd: "&",
    ast.BitXor: "^",
    ast.MatMult: "@",
}


def _evaluate(node: ast.AST) -> Any:
    """白名单递归求值：只走下面列出的分支，其余节点一律拒绝。"""
    if isinstance(node, ast.Expression):
        return _evaluate(node.body)

    if isinstance(node, ast.Constant):
        value = node.value
        # bool 是 int 的子类，必须显式排除，否则 `True + 1` 会被当成 2 放行。
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ToolError(f"常量 {value!r} 不是数字：算式里只允许数字。")
        return value

    if isinstance(node, ast.Name):
        name = node.id
        if name in _CONSTANTS:
            return _CONSTANTS[name]
        if name in _FUNCTIONS:
            raise ToolError(f"{name} 是函数，需要带括号调用（如 sqrt(2)）。")
        raise ToolError(
            f"不认识的名字：{name}。可用常量：{', '.join(_CONSTANTS)}。"
        )

    if isinstance(node, ast.UnaryOp):
        op = _UNARY_OPS.get(type(node.op))
        if op is None:
            symbol = _REJECTED_OP_SYMBOLS.get(type(node.op), type(node.op).__name__)
            raise ToolError(f"不支持的运算符：{symbol}。只支持正负号。")
        return _bounded(op(_evaluate(node.operand)))

    if isinstance(node, ast.BinOp):
        op = _BINARY_OPS.get(type(node.op))
        if op is None:
            symbol = _REJECTED_OP_SYMBOLS.get(type(node.op), type(node.op).__name__)
            raise ToolError(
                f"不支持的运算符：{symbol}。只支持 + - * / // % ** 。"
            )
        left = _evaluate(node.left)
        right = _evaluate(node.right)
        return _bounded(op(left, right))

    if isinstance(node, ast.Call):
        func = node.func
        if not isinstance(func, ast.Name):
            raise ToolError(
                "只能按名字调用白名单内的函数，不支持链式调用或匿名函数。"
            )
        if func.id not in _FUNCTIONS:
            raise ToolError(
                f"不认识的函数：{func.id}。"
                f"可用函数：{', '.join(_FUNCTIONS)}。"
            )
        if node.keywords:
            raise ToolError("不支持关键字参数，请按位置传参（如 round(3.14159, 2)）。")
        impl, min_args, max_args = _FUNCTIONS[func.id]
        argc = len(node.args)
        if max_args is None:
            expected = f"至少 {min_args} 个参数"
        elif min_args == max_args:
            expected = f"{min_args} 个参数"
        else:
            expected = f"{min_args} 到 {max_args} 个参数"
        if argc < min_args or (max_args is not None and argc > max_args):
            raise ToolError(f"{func.id}() 需要{expected}，收到 {argc} 个。")
        args = [_evaluate(arg) for arg in node.args]
        return _bounded(impl(*args))

    hint = _REJECTED_NODE_HINTS.get(type(node), type(node).__name__)
    raise ToolError(f"不支持的表达式元素：{hint}。只支持算术求值。")


def _format_result(value: Any) -> str:
    """结果格式化：int 原样；float 用 12 位有效数字抹掉二进制尾差。

    12 位对语音换算绰绰有余，同时让 `0.1+0.2` 显示成 `0.3` 而不是
    `0.30000000000000004`；整数浮点（如 `sqrt(4)` → `2.0`）随之显示成 `2`，
    念出来更自然。int 结果的位数已被 `_MAX_INT_BITS` 约束，str() 不会触发
    CPython 的 int→str 位数上限。
    """
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if math.isnan(value):
            return "nan"
        if math.isinf(value):
            return "inf" if value > 0 else "-inf"
        return format(value, ".12g")
    # 正常路径到不了这里（求值只产 int/float）；留个兜底避免静默输出空串。
    return str(value)


class CalcTool(BaseTool):
    """白名单算式求值（READ_ONLY，无副作用、无路径）。"""

    name = "calc"
    description = (
        "计算一个算术表达式并返回数值结果（只读、无副作用）。"
        "支持 + - * / // % ** 、一元正负、括号，常量 pi/e/tau/inf/nan，"
        "函数 sqrt/pow/abs/round/min/max/floor/ceil。"
        "float 结果约 12 位有效数字（抹掉二进制尾差）；"
        "整数结果上限约 3000 位十进制数字，超出会被拒绝。"
    )
    category = "calc"
    keywords = ("计算", "算一下", "换算", "百分比", "开方", "calc", "calculate", "math")
    parameters_schema = {
        "type": "object",
        "properties": {
            "expression": {
                "type": "string",
                "description": (
                    "要计算的算式，Python 写法，如 37*4*1.15、(1+0.15)*80、sqrt(2)。"
                ),
            },
        },
        "required": ["expression"],
        "additionalProperties": False,
    }
    permission = ToolPermission.READ_ONLY

    def run(self, arguments: ToolArguments) -> ToolResult:
        expression = arguments["expression"]

        def _fail(message: str) -> ToolError:
            # 统一失败出口（2026-11 跨工具共性修复）：文案给人/模型读，
            # data.error_code / expression 给程序读——保持 raise 契约不变
            # （registry 会把 data 并进失败观测）。
            return ToolError(
                message,
                data={"error_code": "calc_error", "expression": expression},
            )

        if not expression.strip():
            raise _fail("表达式为空：请给出要计算的算式，如 37*4*1.15。")
        if len(expression) > MAX_EXPRESSION_LENGTH:
            raise _fail(
                f"表达式过长：{len(expression)} 字符，上限 {MAX_EXPRESSION_LENGTH}。"
                "请拆成多步计算。"
            )
        try:
            tree = ast.parse(expression, mode="eval")
        except SyntaxError as exc:
            raise _fail(
                f"算式语法无效（{exc.msg}）。请写 Python 风格算式，"
                "如 37*4*1.15、sqrt(2)。"
            ) from None

        try:
            result = _evaluate(tree)
        except ToolError as exc:
            raise
        except ZeroDivisionError:
            raise _fail("除零错误：算式里有除以 0（或对 0 整除 / 取模）。") from None
        except OverflowError:
            raise _fail("计算溢出：结果超出浮点数可表示范围，请缩小数值。") from None
        except ValueError:
            # 白名单函数里只有 sqrt(-1)、floor(nan) 这类定义域问题会抛 ValueError。
            raise _fail(
                "无法计算：数值超出函数定义域（如对负数开平方在实数范围内无定义）。"
            ) from None
        except RecursionError:
            raise _fail("表达式嵌套过深，无法求值。") from None

        return ToolResult.ok(
            _format_result(result),
            data={"expression": expression, "result": result},
        )


def register_calc_tools(registry: ToolRegistry) -> None:
    """注册 calc；无状态（不需要 store / 路径 / 网络配置）。"""
    registry.register(CalcTool())


__all__ = ["CalcTool", "MAX_EXPRESSION_LENGTH", "register_calc_tools"]
