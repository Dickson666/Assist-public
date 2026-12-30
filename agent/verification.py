"""命令类工具的失败验证策略：命令失败即回灌修复提示（不依赖 LLM）。

为什么存在：编码 agent 最常见的失败模式是"命令报错，模型却接着说完成了"。
`FailurePolicy.fail_fast_on_tool_error` 只会直接停下整个循环，不是修复回路；
本策略只做"读观测 → 判定 → 给提示"，把修复交给模型下一轮完成。

边界：
- 不执行任何工具（否则形成嵌套循环，且绕过 PermissionGate / RepeatGuard）；
- 只读 `ToolObservation.data` 里的 `exit_code`（agent_tools/command_tools.py
  与 git_tools.py 都在 data 里返回该字段）；
- 不通过时不抛异常、不中断循环，只是让 LoopEngine 追加一条 system 提示。
"""

from __future__ import annotations

from typing import Sequence

from harness.policies import VerificationVerdict
from harness.protocol import ToolCall, ToolObservation


class CommandFailureVerificationPolicy:
    """目标工具返回非零 exit_code 时判定不通过，并给出可操作的修复提示。"""

    def __init__(
        self,
        *,
        tool_names: Sequence[str],
        max_hint_chars: int = 400,
    ) -> None:
        # 冻结成 frozenset：判定每步都跑，成员测试要 O(1)；同时防止运行期被改。
        # 名字统一 str() 归一，配置里写成非字符串时也不会静默漏判。
        self.tool_names = frozenset(str(name) for name in tool_names)
        # 负数按 0 处理（0 的含义是"不截断"，见 _clip）。
        self.max_hint_chars = max(0, int(max_hint_chars))

    def verify(
        self,
        *,
        request: ToolCall,
        observation: ToolObservation,
        step: int,
    ) -> VerificationVerdict:
        """判定一次工具观测是否通过。

        返回 `ok=False` 时 LoopEngine 会把 `hint` 作为 system 消息追加进上下文，
        由模型在下一轮自行修复（本策略既不执行工具也不中断循环）。
        `step` 参数当前未使用，保留是为了满足 VerificationPolicy 协议签名。
        """
        # 不在白名单里的工具一律放行：验证只该覆盖"命令类"工具，不能顺手把
        # 文件读取之类无 exit_code 的操作也判成失败。
        if request.tool_name not in self.tool_names:
            return VerificationVerdict(ok=True)

        # 只读 data 里的 exit_code（约定由 command_tools / git_tools 写入）。
        # 无 data 或缺该字段时视为通过：验证策略无法判定时不得凭空判失败。
        # 注意 `in (0, None)` 用的是相等比较，因此 True（exit_code 被写成布尔）也会命中等价于 0。
        exit_code = (observation.data or {}).get("exit_code")
        if exit_code in (0, None):
            return VerificationVerdict(ok=True)

        # 失败观测里 error 更精确（工具自己的失败原因），content 是兜底；
        # 两者都空时给出空输出，hint 模板仍然成立。
        output = str(observation.error or observation.content or "").strip()
        hint = (
            f"上一步 `{request.tool_name}` 的退出码为 {exit_code}，说明它没有成功。\n"
            "请阅读下面的失败输出，定位原因并修正后重新执行；"
            "在命令成功之前不要声称任务完成。\n"
            f"失败输出：\n{self._clip(output)}"
        )
        return VerificationVerdict(
            ok=False,
            hint=hint,
            reason=f"命令退出码 {exit_code}",
        )

    def _clip(self, text: str) -> str:
        """按 max_hint_chars 截断失败输出；上限 <=0 表示不截断。"""
        if self.max_hint_chars <= 0 or len(text) <= self.max_hint_chars:
            return text
        return text[: self.max_hint_chars] + "\n...[已截断]"
