"""工具框架基础契约：权限分级、参数校验与统一返回值。

职责：
- 定义所有 agent 工具共享的基类 `BaseTool`、结果载体 `ToolResult`、权限分级
  `ToolPermission`，以及工具参数用的 JSON Schema 类型别名；
- 把参数校验做成**声明式**：工具只声明 `parameters_schema`，由基类统一在
  `validate_arguments()` 里检查必填项、未知项、类型与枚举。校验集中在一处，
  是为了让所有工具对"模型写错参数"给出同一种错误文案与同一个拦截点。

关键设计不变量：
1. `invoke()` 是唯一执行入口：先 `validate_arguments()` 再 `run()`。凡非
   `ToolError` 的异常一律包成 `ToolError`，于是上层只需要认识一种异常类型：
   `ToolRegistry.invoke` → `harness.adapters.RegistryToolExecutor` →
   `harness.broker.ToolBroker`，最后由 broker 的"有请求必有观测"不变量降级成
   一条失败观测（异常若逃逸，助手消息里的 tool_call 就缺响应，OpenAI 兼容
   服务端会直接 400）。
2. `permission` 只是**声明**，不是执行点。真正的允许 / 需确认 / 拒绝由配置驱动
   的 `agent.permissions.ToolPermissionPolicy`（`tool_policy` 段，优先级
   `auto_deny_tools > require_confirmation_tools > auto_allow_tools >
   auto_allow_permissions`）判定，harness 侧经 `PolicyPermissionGate` 接进
   LoopEngine 的门禁顺序（允许名单 → 权限 → 去重 → 执行）。
   详见 docs/config-reference.md 的 `tool_policy` 一节。
3. 工具元数据（name / description / schema / keywords）是**类级常量**，实例化
   只做非空自检；`tool_spec()` 原样流出共享的 schema 对象，序列化时的深拷贝由
   `harness.adapters.specs_to_native_tools` 负责，避免调用方就地改坏注册表。

相关文档：docs/config-reference.md（`tool_policy`）、docs/development-progress.md（工具集
与权限策略现状）。
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import Any


# 工具参数 schema：只用 JSON Schema 的一个子集（type / properties / required /
# enum / additionalProperties）。刻意不支持 $ref / oneOf / anyOf 等进阶关键字，
# 因为不同模型服务端对它们的实现不一致，一旦下发就可能被静默忽略。
JSONSchema = dict[str, Any]
# 调用参数：与 schema 解耦的普通字典；校验与默认值填充都在工具自身完成。
ToolArguments = dict[str, Any]


class ToolPermission(str, Enum):
    """工具权限分级：模型请求工具时"能否自动执行"的判定依据。

    分级衡量的不是"危险程度排序"，而是**执行副作用的作用域**（判定依据见
    docs/config-reference.md 的 `tool_policy.auto_allow_permissions`）：

    - READ_ONLY（read_only）：只读、无副作用，如读文件、列目录、git status/diff。
      默认配置里唯一自动放行的级别；
    - LOCAL_WRITE（local_write）：只写本地工作区，如 file_write、保存记忆、
      运行可能写缓存的测试；
    - EXTERNAL_CALL（external_call）：把数据发往外部网络，如 web_fetch、
      web_search、image_view —— 风险在于数据外泄与不可控的外部延迟；
    - DESTRUCTIVE（destructive）：高风险 / 破坏性操作（2026-11 起命令工具已合并为
      单一 `command`，破坏性档由策略侧按命令内容分级，见 `CommandTool.permission_for`）。
      代码侧只做最低限度阻断，应通过权限策略要求用户确认。

    继承 `str` 是为了让权限值能直接进 JSON 与配置：`ToolPermission.READ_ONLY`
    等于字符串 `"read_only"`，既能与 `auto_allow_permissions` 里的字符串
    直接比较，也能无损序列化进 tool_spec / trace。
    """

    READ_ONLY = "read_only"
    LOCAL_WRITE = "local_write"
    EXTERNAL_CALL = "external_call"
    DESTRUCTIVE = "destructive"


class ToolError(Exception):
    """工具执行失败的统一异常根类型。

    "预期内的失败"（参数不合法、路径越界、命令被阻断、外部服务报错）都应抛本类
    或其子类：上层据此把它们转成面向模型的失败观测。非本类的意外异常由
    `harness.broker.ToolBroker` 兜底，同样降级为失败观测（只是会丢失结构化
    数据，见 `ToolResult.data` 的说明）。

    可选 `data`（2026-11 跨工具共性修复）：携带机器可读的失败负载（如
    `{"error_code": "calc_error", "expression": ...}`），`ToolRegistry.invoke`
    会把它并进失败观测的 `data`——"失败是数据"同时具备人话文案与结构化字段，
    且调用方仍保持 `raise ToolError` 的书写契约不变。
    """

    def __init__(self, message: str, *, data: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.data = data


class ToolParameterError(ToolError):
    """参数与声明的 schema 不符时抛出（缺必填 / 含未知参数 / 类型或枚举不匹配）。

    单独成类，是为了把"模型写错参数"与"工具执行本身出错"区分开：前者应当由
    模型改参数后重试，后者通常需要换一种做法。
    """


@dataclass(frozen=True)
class ToolResult:
    """工具执行结果的统一载体（冻结 dataclass，构造后不可改）。

    字段语义（与 `harness.broker.ToolOutcome` 对齐）：
    - `content`：面向模型的文本观测，LoopEngine 会按预算截断后写进上下文；
    - `error`：失败原因；`success=False` 时它才是回灌给模型的那段文本；
    - `data`：**结构化**结果（如 `{"exit_code": 1}`、entries 列表），不进
      prompt，只供验证策略 / GUI / trace 等下游读取；
    - `metadata`：附加信息（如 diff_summary、truncated 标记），同样不进 prompt。

    用 dataclass 而不是裸 dict，是为了让"成功但无内容""失败但带结构化数据"
    这两类边界情况有明确表达，并收敛出 `ok()` / `fail()` 两个语义化构造入口。
    """

    success: bool
    content: str = ""
    data: dict[str, Any] | None = None
    error: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def ok(
        cls,
        content: str = "",
        *,
        data: dict[str, Any] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> ToolResult:
        """构造成功结果：`error` 恒为 None，杜绝"成功却带错误文案"的矛盾状态。"""
        return cls(
            success=True,
            content=content,
            data=data,
            metadata=metadata or {},
        )

    @classmethod
    def fail(
        cls,
        error: str,
        *,
        content: str = "",
        data: dict[str, Any] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> ToolResult:
        """构造失败结果：`error` 必填，`content` 可留空由上层用 error 回灌。"""
        return cls(
            success=False,
            content=content,
            data=data,
            error=error,
            metadata=metadata or {},
        )


def require_int_range(
    name: str, value: int, *, minimum: int, maximum: int | None = None
) -> int:
    """数值参数的快速失败校验（2026-11 跨工具共性修复）。

    背景（工具探针实测）：多个工具曾把 `limit=0`、负数或超上限的取值**静默钳回
    默认值或边界**，模型无法得知自己的参数没有生效，违背"失败是明确反馈"的
    取向。约定改为：越界直接抛 `ToolError` 并注明合法区间，让模型改参数重试；
    各工具 schema 的 description 应同步写明默认值与上下限。
    """
    if value < minimum or (maximum is not None and value > maximum):
        bound = f">= {minimum}" if maximum is None else f"{minimum}..{maximum}"
        raise ToolError(f"参数 {name} 超出允许范围：{value}（合法区间：{bound}）。")
    return value


def truncate_for_output(text: str, max_chars: int) -> tuple[str, bool]:
    """按字符预算截断，尽量在行边界收口，并附加显式截断标记。

    返回 `(文本, 是否发生截断)`。旧各工具自带的 `_truncate` 有两个问题（2026-11
    探针实测）：`text[:max_chars]` 会把一行拦腰切断；部分调用点不带"还有更多"
    标记，模型会误以为看到的就是全部。行边界回退规则：切点前若有换行且退到
    该换行处仍能保留至少一半预算，则退到换行处（整行展示）；否则才在行内硬切。
    标记里带原始总长度，模型可据此改用更小粒度的读法（分页 / 过滤）。
    """
    if max_chars <= 0 or len(text) <= max_chars:
        return text, False
    cut = text[:max_chars]
    newline = cut.rfind("\n")
    if newline >= max_chars // 2:
        cut = cut[:newline]
    return (
        cut + f"\n...[已截断：显示前 {len(cut)} 字符，原始共 {len(text)} 字符]",
        True,
    )


class BaseTool(ABC):
    """所有可调用 agent 工具的基类。

    子类需要提供的类级常量：
    - `name` / `description`：必填，进 LLM 的 native tools 参数，是模型选择
      工具的唯一依据（description 写不清楚，模型就会乱选或漏选）；
    - `parameters_schema`：参数契约，供 `validate_arguments()` 校验；
    - `category` / `keywords`：供 `ToolSelector` 的关键词打分与 fallback 使用；
    - `permission`：权限声明，默认 READ_ONLY —— **默认值是保守的**，写工具
      必须显式改成 LOCAL_WRITE / DESTRUCTIVE，否则会被权限策略误判为可自动执行。

    子类需要实现 `run(arguments)`；不建议覆盖 `invoke()`，否则会绕过统一校验与
    异常归一化（`command_tools` 里唯一的例外是用于改写命令后再分发的场景）。
    """

    name: str
    description: str
    category: str = "general"
    keywords: tuple[str, ...] = ()
    parameters_schema: JSONSchema = {"type": "object", "properties": {}}
    permission: ToolPermission = ToolPermission.READ_ONLY

    def __init__(self) -> None:
        # 早失败：name / description 为空会让工具在 schema 列表里"存在但不可用"
        # （模型看不到有效描述，注册表也可能因重名覆盖），因此在实例化时就报错。
        if not self.name:
            raise ValueError("工具 name 不能为空。")
        if not self.description:
            raise ValueError("工具 description 不能为空。")

    def invoke(self, arguments: ToolArguments | None = None) -> ToolResult:
        """唯一的公开执行入口：先校验参数，再执行 `run()`。

        `arguments=None` 归一为 `{}`，让无参数工具（如 `important_memory_types`）
        可以省掉显式传空字典。

        异常归一化：`ToolError` 原样上抛（保留参数错误与执行错误的区分），其余
        异常包装为 `ToolError`。这样调用方只需处理一种异常类型；真正的
        "不抛异常"保证在 `ToolBroker` 那一层。
        """
        arguments = arguments or {}
        self.validate_arguments(arguments)

        try:
            return self.run(arguments)
        except ToolError:
            raise
        except Exception as exc:
            raise ToolError(f"工具执行失败：{exc}") from exc

    @abstractmethod
    def run(self, arguments: ToolArguments) -> ToolResult:
        """执行工具本体；`arguments` 已通过 `validate_arguments()` 校验。

        契约：
        - 传进来的参数**只保证满足 schema**（必填齐全、类型/枚举正确、无未知
          参数），不保证业务上合法（例如"路径不存在""文件不是文本"），因此
          `run()` 仍需做业务检查并抛 `ToolError`；
        - 可选参数要用 `arguments.get(name, default)` 取，默认值写在这里而不是
          schema 里（schema 只是给模型看的提示，不会自动填默认值）；
        - 返回值应是 `ToolResult.ok(...)` / `ToolResult.fail(...)`；
          `run()` 内部不应直接抛非 `ToolError` 的异常（会被包装，丢失类型语义）。
        """

    def validate_arguments(self, arguments: ToolArguments) -> None:
        """按 `parameters_schema` 做声明式校验，不通过则抛 `ToolParameterError`。

        校验范围（有意保持最小，避免过度约束模型）：
        1. 顶层必须是对象（dict）；
        2. 顶层 `type` 若声明则必须是 `object`；
        3. `required` 中的字段必须存在；
        4. `additionalProperties: false` 时拒绝未知字段 —— 这一条很重要：
           多传字段往往意味着模型把两个工具的入参搞混了，静默忽略会让它一直
           重试同样的错误调用，不如直接报错让它改；
        5. 已声明字段的类型（含 `type` 为数组的联合类型）与 `enum` 取值。

        `None` 对**可选**字段直接放行：模型常用 `null` 表示"不设置"，此时应
        走 `run()` 里的默认值分支，而不是因类型不符被拒。
        """
        if not isinstance(arguments, dict):
            raise ToolParameterError("工具参数必须是对象。")

        schema_type = self.parameters_schema.get("type")
        if schema_type and schema_type != "object":
            raise ToolParameterError("工具参数 schema 顶层 type 必须是 object。")

        properties = self.parameters_schema.get("properties", {})
        required = self.parameters_schema.get("required", [])
        additional_allowed = self.parameters_schema.get("additionalProperties", True)

        for name in required:
            if name not in arguments:
                raise ToolParameterError(f"缺少必填参数：{name}")

        if not additional_allowed:
            unknown = set(arguments) - set(properties)
            if unknown:
                unknown_names = ", ".join(sorted(unknown))
                raise ToolParameterError(f"包含未知参数：{unknown_names}")

        for name, value in arguments.items():
            # 未声明字段只在 additionalProperties=true 时才会走到这里：跳过类型
            # 检查（无 schema 可依），保持对扩展字段的容忍。
            if name not in properties:
                continue
            if value is None and name not in required:
                continue
            self._validate_value(name, value, properties[name])

    def tool_spec(self) -> dict[str, Any]:
        """完整的工具描述（进 LLM 的 native tools 参数与注册表 specs()）。

        注意 `parameters` 直接引用共享的 `parameters_schema` 对象，本方法不做
        深拷贝：调用方需要修改时须自行复制（`harness.adapters.specs_to_native_tools`
        已在序列化边界做了深拷贝）。
        """
        return {
            "name": self.name,
            "description": self.description,
            "category": self.category,
            "keywords": list(self.keywords),
            "parameters": self.parameters_schema,
            "permission": self.permission.value,
        }

    def _validate_value(self, name: str, value: Any, schema: JSONSchema) -> None:
        """校验单个字段的类型与枚举取值。"""
        # 未声明 type 的字段不限制类型（例如自由结构的 data 参数）。
        expected_type = schema.get("type")
        if expected_type is None:
            return

        # JSON Schema 允许 type 写成列表表示联合类型（如 ["string", "null"]）；
        # 命中任一分支即通过，错误提示按 " 或 " 拼接。
        if isinstance(expected_type, list):
            if not any(self._matches_type(value, item) for item in expected_type):
                expected = " 或 ".join(expected_type)
                raise ToolParameterError(
                    f"参数 {name} 类型错误，应为 {expected}。{self._type_hint(value)}"
                )
            return

        if not self._matches_type(value, expected_type):
            raise ToolParameterError(
                f"参数 {name} 类型错误，应为 {expected_type}。{self._type_hint(value)}"
            )

        # enum 只在类型校验通过后才看：先报类型错误，模型更容易定位问题。
        enum_values = schema.get("enum")
        if enum_values is not None and value not in enum_values:
            valid_values = ", ".join(str(item) for item in enum_values)
            raise ToolParameterError(f"参数 {name} 不在允许范围内：{valid_values}")

    @staticmethod
    def _type_hint(value: Any) -> str:
        """对常见"模型写错形态"附一句可执行的纠正提示（2026-11 探针发现）。

        探针实测：模型想传数字字符串时常漏引号（`"12345"` 写成 `12345`），
        只报"应为 string"会让模型重试同样的裸数字。
        """
        if isinstance(value, bool):
            return f"（收到布尔值 {value}）"
        if isinstance(value, (int, float)):
            return f"（收到数字 {value}；若要传数字字符串请加引号）"
        if isinstance(value, dict):
            return "（收到对象；标量参数请直接给值，不要嵌套）"
        if isinstance(value, list):
            return f"（收到数组，长度 {len(value)}）"
        return f"（收到 {type(value).__name__}）"

    def _matches_type(self, value: Any, expected_type: str) -> bool:
        """类型匹配判定（JSON Schema 类型名 → Python 类型）。

        两个刻意的处理：
        - `bool` 从 integer / number 中排除 —— Python 里 `bool` 是 `int` 的子类，
          不排除的话 `True` 会被当成合法的行号 / 超时时间；
        - 未知类型名一律返回 True（前向兼容）：schema 里出现本实现不认识的关键字
          时宁可放过，也不要让工具因校验器不认识某个类型而永远调不通。
        """
        if expected_type == "string":
            return isinstance(value, str)
        if expected_type == "integer":
            return isinstance(value, int) and not isinstance(value, bool)
        if expected_type == "number":
            return isinstance(value, (int, float)) and not isinstance(value, bool)
        if expected_type == "boolean":
            return isinstance(value, bool)
        if expected_type == "object":
            return isinstance(value, dict)
        if expected_type == "array":
            return isinstance(value, list)
        if expected_type == "null":
            return value is None
        return True
