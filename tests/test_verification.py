"""验证回路测试（WP5）。

两条线：
- `agent/verification.py:CommandFailureVerificationPolicy` 策略本身的判定；
- `LoopEngine` 里的接线：不通过回灌一次修复提示、超额度不再回灌、
  `max_verification_retries=0` 时行为与改动前一致。
"""

import json
import unittest

from agent.verification import CommandFailureVerificationPolicy
from harness import (
    HarnessContext,
    LoopConfig,
    LoopEngine,
    ToolOutcome,
    user_message,
)
from harness.broker import ToolExecutor
from harness.protocol import EVENT_VERIFICATION
from llm import LLMResponse

PREFIX = [
    {"role": "system", "content": "你是编码助手。"},
    user_message("任务：跑测试"),
]


def text_final(content: str = "任务完成") -> LLMResponse:
    return LLMResponse(
        content=json.dumps(
            {"type": "final_response", "content": content},
            ensure_ascii=False,
        )
    )


def text_tool(tool_name: str = "python_run", arguments: dict | None = None):
    payload = {
        "type": "tool_call",
        "tool_name": tool_name,
        "reason": "验证",
        "intent": f"调用{tool_name}",
        "arguments": arguments or {"code": "assert False"},
    }
    return LLMResponse(content=json.dumps(payload, ensure_ascii=False))


class FakeModel:
    def __init__(self, responses: list[LLMResponse]) -> None:
        self.responses = list(responses)
        self.calls: list[list[dict]] = []

    def respond(self, messages, tool_specs=None):
        self.calls.append([dict(message) for message in messages])
        if not self.responses:
            raise AssertionError("FakeModel 没有更多响应。")
        return self.responses.pop(0)


class FakeExecutor(ToolExecutor):
    def __init__(self, outcomes: list[ToolOutcome]) -> None:
        self.outcomes = list(outcomes)

    def invoke(self, tool_name, arguments):
        if not self.outcomes:
            raise AssertionError("FakeExecutor 没有更多结果。")
        return self.outcomes.pop(0)


class CommandFailureVerificationPolicyTest(unittest.TestCase):
    def policy(self) -> CommandFailureVerificationPolicy:
        return CommandFailureVerificationPolicy(tool_names=["python_run"])

    def verify(self, *, tool_name="python_run", data=None, content="", error=""):
        from harness.protocol import ToolCall, ToolObservation

        return self.policy().verify(
            request=ToolCall(tool_name=tool_name, arguments={}),
            observation=ToolObservation(
                tool_call_id="call_1",
                tool_name=tool_name,
                status="error" if data and data.get("exit_code") else "success",
                content=content,
                error=error,
                data=data,
            ),
            step=0,
        )

    def test_nonzero_exit_code_fails_with_hint(self):
        verdict = self.verify(
            data={"exit_code": 1},
            content="AssertionError: boom",
        )

        self.assertFalse(verdict.ok)
        self.assertIn("退出码", verdict.hint)
        self.assertIn("AssertionError: boom", verdict.hint)
        self.assertEqual(verdict.reason, "命令退出码 1")

    def test_zero_exit_code_passes(self):
        self.assertTrue(self.verify(data={"exit_code": 0}).ok)

    def test_missing_exit_code_passes(self):
        self.assertTrue(self.verify(data=None).ok)
        self.assertTrue(self.verify(data={}).ok)

    def test_other_tools_are_not_verified(self):
        self.assertTrue(self.verify(tool_name="echo", data={"exit_code": 2}).ok)

    def test_hint_is_clipped(self):
        policy = CommandFailureVerificationPolicy(
            tool_names=["python_run"],
            max_hint_chars=20,
        )
        from harness.protocol import ToolCall, ToolObservation

        verdict = policy.verify(
            request=ToolCall(tool_name="python_run", arguments={}),
            observation=ToolObservation(
                tool_call_id="call_1",
                tool_name="python_run",
                status="error",
                content="x" * 500,
                data={"exit_code": 3},
            ),
            step=0,
        )

        self.assertFalse(verdict.ok)
        self.assertIn("已截断", verdict.hint)


class VerificationLoopTest(unittest.TestCase):
    def make_engine(self, *, responses, outcomes, max_retries: int):
        model = FakeModel(responses)
        executor = FakeExecutor(outcomes)
        engine = LoopEngine(
            model=model,
            executor=executor,
            config=LoopConfig(
                max_steps=5,
                max_same_tool_calls=5,
                max_verification_retries=max_retries,
            ),
            verification_policy=CommandFailureVerificationPolicy(
                tool_names=["python_run"]
            ),
        )
        return engine, model

    def failing(self, exit_code: int = 1) -> ToolOutcome:
        return ToolOutcome(
            success=True,
            content="boom",
            data={"exit_code": exit_code},
        )

    def test_failure_injects_one_repair_hint_and_loop_continues(self):
        engine, model = self.make_engine(
            responses=[
                text_tool(),
                text_tool(),
                text_final("修好了"),
            ],
            outcomes=[self.failing(), ToolOutcome(success=True, data={"exit_code": 0})],
            max_retries=1,
        )
        context = HarnessContext(stable_prefix=PREFIX)

        run = engine.run(context)

        self.assertEqual(run.result.stop_reason, "final_response")
        verification = [
            event for event in run.events if event.kind == EVENT_VERIFICATION
        ]
        self.assertEqual(len(verification), 1)
        self.assertEqual(verification[0].payload["tool_name"], "python_run")
        # 回灌的提示出现在第二次模型调用的上下文里。
        second_request = model.calls[1]
        self.assertTrue(
            any("退出码" in str(message.get("content")) for message in second_request)
        )

    def test_retry_budget_is_not_exceeded(self):
        engine, model = self.make_engine(
            responses=[text_tool(), text_tool(), text_tool(), text_final("结束")],
            outcomes=[self.failing(), self.failing(), self.failing()],
            max_retries=1,
        )
        context = HarnessContext(stable_prefix=PREFIX)

        run = engine.run(context)

        verification = [
            event for event in run.events if event.kind == EVENT_VERIFICATION
        ]
        # 每次都判定不通过 → 每次都发事件；但只回灌一条提示。
        self.assertEqual(len(verification), 3)
        hints = [
            message
            for message in context.ephemeral_tail
            if "退出码" in str(message.get("content"))
        ]
        self.assertEqual(len(hints), 1)

    def test_zero_retries_matches_previous_behaviour(self):
        engine, model = self.make_engine(
            responses=[text_tool(), text_final("结束")],
            outcomes=[self.failing()],
            max_retries=0,
        )
        context = HarnessContext(stable_prefix=PREFIX)

        run = engine.run(context)

        self.assertEqual(run.result.stop_reason, "final_response")
        # 仍然如实记录"验证不通过"，但不注入任何提示。
        verification = [
            event for event in run.events if event.kind == EVENT_VERIFICATION
        ]
        self.assertEqual(len(verification), 1)
        self.assertFalse(
            any("退出码" in str(message.get("content")) for message in model.calls[1])
        )

    def test_no_policy_emits_no_verification_event(self):
        model = FakeModel([text_tool(), text_final("结束")])
        engine = LoopEngine(
            model=model,
            executor=FakeExecutor([self.failing()]),
            config=LoopConfig(max_steps=5),
        )

        run = engine.run(HarnessContext(stable_prefix=PREFIX))

        self.assertEqual(
            [event for event in run.events if event.kind == EVENT_VERIFICATION],
            [],
        )


if __name__ == "__main__":
    unittest.main()
