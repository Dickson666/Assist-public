"""harness 循环策略与门禁（重构阶段 3）。

原先 runner 内嵌在 _run_loop 里的各类判断，各自收敛为独立、可注入、
可单独测试的小对象（内部重构记录 阶段 3 第 3 条）：

- AllowedToolGate：工具是否在允许名单；
- PermissionGate：权限放行 / 拒绝 / 需要用户确认；
- RepeatGuard：相同签名请求的重复调用保护；
- FailurePolicy：invalid 修复重试与工具失败 fail-fast 策略；
- StepPolicy：步数上限；
- ContinueSignal：一轮工具执行后是否继续。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

# 依赖方向：policies → protocol（单向，无需延迟导入）。
from harness.protocol import ToolCall, ToolObservation, tool_call_signature


# ---------- AllowedToolGate ----------


class AllowedToolGate:
    """工具名白名单门禁；未配置允许名单（None）视为不限制。

    易错点：“不限制”的判定依据是**是否传了集合**（`bool(allowed_tool_names)`），
    而不是集合是否为空。因此传一个空集合等于“不限制”而不是“全禁”；要表达拒绝
    一切，请改用 DenyAllPermissionGate。
    """

    def __init__(self, allowed_tool_names: set[str] | None = None) -> None:
        self._allowed = set(allowed_tool_names or ())
        self._restrictive = bool(allowed_tool_names)

    @property
    def restrictive(self) -> bool:
        """是否处于限制态（False = 放行一切工具名）。"""
        return self._restrictive

    def allows(self, request: ToolCall) -> bool:
        if not self._restrictive:
            return True
        return request.tool_name in self._allowed

    def allowed_tool_names(self) -> set[str]:
        """允许名单的拷贝（调用方改动不会反向影响门禁）。"""
        return set(self._allowed)


# ---------- PermissionGate ----------


@dataclass(frozen=True)
class PermissionDecision:
    """权限三态：放行 / 直接拒绝 / 需用户确认。

    `requires_confirmation=True` 只在 `allowed=False` 时才有意义：循环据此暂停并
    记录 pending（不执行工具、**不消耗去重槽位**），用户确认后走恢复路径直接执行；
    `allowed=True` 时其余字段被忽略。
    """

    allowed: bool
    requires_confirmation: bool = False
    # reason：暂停或拒绝时展示给用户的原因。
    reason: str = ""


class PermissionGate(Protocol):
    """权限判定端口；产品侧通过 harness.adapters.PolicyPermissionGate 注入真实策略。"""

    def decide(self, request: ToolCall) -> PermissionDecision:
        ...


class AllowAllPermissionGate:
    """默认门禁：全部放行（最小引擎语义，后续由工具策略注入）。"""

    def decide(self, request: ToolCall) -> PermissionDecision:
        return PermissionDecision(allowed=True)


class ConfirmAllPermissionGate:
    """测试/演示门禁：一律要求用户确认。"""

    def decide(self, request: ToolCall) -> PermissionDecision:
        return PermissionDecision(
            allowed=False,
            requires_confirmation=True,
            reason=f"工具 {request.tool_name} 需要用户确认。",
        )


class DenyAllPermissionGate:
    """测试/演示门禁：一律拒绝。"""

    def decide(self, request: ToolCall) -> PermissionDecision:
        return PermissionDecision(
            allowed=False,
            reason=f"工具 {request.tool_name} 被权限策略拒绝。",
        )


# ---------- RepeatGuard ----------


@dataclass(frozen=True)
class RepeatVerdict:
    """重复检查结论；`ok=False` 时 `reason` 会直接作为终止回复展示给用户。"""

    ok: bool
    reason: str = ""


class RepeatGuard:
    """重复调用保护：同一请求（request_id 或签名）最多执行 max_same 次。

    去重键优先用 `request_id`（两条解析路径都已保证其稳定），缺失时才退化为
    “工具名 + 排序归一化参数”。计数在 `check()` 通过时就**预占**槽位，因此每次
    run 都必须先 `reset()`；跨进程恢复则用构造参数 `seen` 灌回快照，否则重启后
    已执行过的请求会重新放行（阶段 5 的持久化要求）。
    """

    def __init__(
        self,
        max_same_tool_calls: int = 1,
        seen: dict[str, int] | None = None,
    ) -> None:
        self.max_same_tool_calls = max(1, int(max_same_tool_calls))
        self._seen: dict[str, int] = dict(seen or {})

    def reset(self) -> None:
        self._seen.clear()

    def seen(self) -> dict[str, int]:
        """已计次请求的拷贝（阶段 5 持久化用）。"""
        return dict(self._seen)

    def _key(self, request: ToolCall) -> str:
        # 解析路径一般都会补齐 request_id；为空时退化为签名（同工具同参数视为
        # 同一请求，宁可多拦一次也不放行重复执行）。
        return request.request_id or tool_call_signature(request)

    def check(self, request: ToolCall) -> RepeatVerdict:
        """检查并**占用**一次执行名额（通过时立即计次，语义见类 docstring）。"""
        key = self._key(request)
        count = self._seen.get(key, 0)
        if count >= self.max_same_tool_calls:
            return RepeatVerdict(
                ok=False,
                reason=(
                    f"工具 {request.tool_name} 的相同请求已达到执行上限"
                    f"（{self.max_same_tool_calls} 次）。"
                ),
            )
        self._seen[key] = count + 1
        return RepeatVerdict(ok=True)

    def mark_executed(self, request: ToolCall) -> None:
        """记录一次已获批准/已执行的请求，不触发拒绝。

        用于权限确认后的恢复路径：暂停时没有计次，审批通过后在此预占槽位，
        保证之后相同的请求仍会被重复保护拦截。
        """
        key = self._key(request)
        self._seen[key] = self._seen.get(key, 0) + 1


# ---------- FailurePolicy ----------


class FailurePolicy:
    """invalid 决策的修复重试次数与工具失败是否 fail-fast。

    两个开关彼此独立：修复重试针对“模型输出不符合协议”（重新问一次模型），
    fail-fast 针对“工具执行失败”（是否立刻终止循环）。默认都偏保守——repair
    1 次、工具失败不终止：工具失败是模型需要依据观测自行修正的正常分支，不是
    循环级错误。
    """

    def __init__(
        self,
        *,
        max_json_repair_retries: int = 1,
        fail_fast_on_tool_error: bool = False,
    ) -> None:
        self.max_json_repair_retries = max(0, int(max_json_repair_retries))
        self.fail_fast_on_tool_error = bool(fail_fast_on_tool_error)

    def should_retry_invalid(self, repair_attempt: int) -> bool:
        """repair_attempt 是本次决策已消耗的修复次数（0 起）。"""
        return repair_attempt < self.max_json_repair_retries


# ---------- StepPolicy ----------


class StepPolicy:
    """步数上限策略：最多允许 max_steps 批工具执行。

    `max_steps` 是**可写**字段（不是只读属性）：continuation 恢复时 LoopEngine 会
    临时提高上限、跑完再还原（见 LoopEngine.resume_with_continuation）。
    """

    def __init__(self, max_steps: int = 10) -> None:
        self.max_steps = max(1, int(max_steps))

    def exhausted(self, step: int) -> bool:
        """step 是**即将执行**的步序号（0 起），因此 max_steps=1 允许恰好一步。"""
        return step >= self.max_steps


# ---------- ContinueSignal ----------


class ContinueSignal(Protocol):
    """一轮工具执行之后是否需要继续（默认总是继续，由上层注入收敛策略）。"""

    def should_continue(self) -> bool:
        ...


class DefaultContinueSignal:
    """默认实现：永远继续，收敛完全交给模型自己给出 final_response。

    旧的 next_step director、只读步骤自动收尾、重复完成审判等“循环内收敛”机制已
    随嵌入式决策废弃，因此默认实现刻意保持纯粹；要提前收敛由上层注入自己的
    ContinueSignal，而不是在这里加隐式判断。
    """

    def should_continue(self) -> bool:
        return True
# ---------- VerificationPolicy（WP5） ----------


@dataclass(frozen=True)
class VerificationVerdict:
    ok: bool
    hint: str = ""  # 不通过时回灌给模型的 system 提示
    reason: str = ""


class VerificationPolicy(Protocol):
    """工具执行后的验证判定：只读观测、给提示，绝不自己执行工具。

    自己执行工具会形成嵌套循环，且会绕过 PermissionGate / RepeatGuard。
    真正的修复由模型在下一轮完成。
    """

    def verify(
        self,
        *,
        request: ToolCall,
        observation: ToolObservation,
        step: int,
    ) -> VerificationVerdict:
        ...


class NoopVerificationPolicy:
    """默认：永远通过（不注入即行为不变）。"""

    def verify(
        self,
        *,
        request: ToolCall,
        observation: ToolObservation,
        step: int,
    ) -> VerificationVerdict:
        return VerificationVerdict(ok=True)