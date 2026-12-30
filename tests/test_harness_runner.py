"""harness M2 运行器壳测试（HarnessRunner / LoopRun→AgentRunResult 映射）。"""

import json
import unittest

from agent.tool_call import ToolCall
from agent_tools import build_default_registry
from harness import ConfirmAllPermissionGate, LoopConfig
from harness.loop import LoopRun
from harness.protocol import LoopEvent, LoopResult
from harness.runner import (
    AgentRunConfig,
    HarnessRunner,
    loop_config_from_agent_run_config,
    loop_run_to_agent_run_result,
)
from llm import BaseLLM, LLMResponse

PREFIX = [{"role": "user", "content": "任务：echo hi"}]


def text_final(content: str = "任务完成") -> LLMResponse:
    return LLMResponse(
        content=json.dumps(
            {"type": "final_response", "content": content},
            ensure_ascii=False,
        )
    )


def text_tool() -> LLMResponse:
    payload = {
        "type": "tool_call",
        "tool_name": "echo",
        "reason": "验证",
        "intent": "调用echo",
        "arguments": {"text": "hi"},
    }
    return LLMResponse(content=json.dumps(payload, ensure_ascii=False))


class RecordingLLM(BaseLLM):
    def __init__(self, responses: list[LLMResponse]) -> None:
        self.responses = list(responses)

    def chat(self, messages: list[dict]) -> str:
        if not self.responses:
            raise AssertionError("没有更多响应")
        return self.responses.pop(0).content

    def chat_with_metadata(self, messages):
        if not self.responses:
            raise AssertionError("没有更多响应")
        return self.responses.pop(0)

    def chat_with_tools(self, messages, tools):
        if not self.responses:
            raise AssertionError("没有更多响应")
        return self.responses.pop(0)


class MappingTest(unittest.TestCase):
    def test_maps_loop_run_to_agent_run_result(self):
        request = ToolCall(
            tool_name="echo",
            arguments={"text": "hi"},
            request_id="call_1",
        )
        loop_run = LoopRun(
            result=LoopResult(
                stop_reason="final_response",
                step=2,
                tool_requests=(request,),
            ),
            events=(LoopEvent(kind="tool_end", step=1),),
        )

        result = loop_run_to_agent_run_result(
            loop_run,
            final_response="完成",
            selected_tools=["echo"],
            trace_id="trace_x",
        )

        self.assertEqual(result.final_response, "完成")
        self.assertEqual(result.stop_reason, "final_response")
        self.assertEqual(result.selected_tools, ["echo"])
        self.assertEqual(result.trace_id, "trace_x")
        self.assertEqual(len(result.tool_calls), 1)
        self.assertEqual(result.tool_calls[0]["tool_name"], "echo")
        self.assertEqual(result.tool_calls[0]["status"], "executed")
        self.assertIsNone(result.pending_action_id)


class LoopConfigMappingTest(unittest.TestCase):
    def test_agent_run_config_continuation_is_mapped(self):
        cfg = AgentRunConfig(max_tool_steps=1, continuation_tool_steps=2)
        self.assertEqual(
            loop_config_from_agent_run_config(cfg).continuation_steps,
            2,
        )

    def test_continuation_falls_back_to_zero_for_missing_field(self):
        class LegacyConfig:
            """没有 continuation_tool_steps 的旧配置对象。"""

        self.assertEqual(
            loop_config_from_agent_run_config(
                LegacyConfig()  # type: ignore[arg-type]
            ).continuation_steps,
            0,
        )


class HarnessRunnerSmokeTest(unittest.TestCase):
    def setUp(self) -> None:
        self.registry = build_default_registry()

    def test_run_reaches_pending_more_steps(self):
        """回归：continuation 额度映射后 pending_more_steps 在生产路径可达。"""
        llm = RecordingLLM(
            [text_tool(), text_tool(), text_tool(), text_final("额度用完，先说结论")]
        )
        runner = HarnessRunner(
            llm_client=llm,
            tool_registry=self.registry,
            allowed_tool_names=["echo"],
            config=loop_config_from_agent_run_config(
                AgentRunConfig(
                    max_tool_steps=1,
                    continuation_tool_steps=2,
                    max_same_tool_calls=3,
                )
            ),
        )

        result = runner.run(list(PREFIX), "任务：echo hi")

        self.assertEqual(result.stop_reason, "pending_more_steps")
        self.assertEqual(len(result.tool_calls), 1)

        continued = runner.resume_with_continuation()
        self.assertEqual(len(continued.tool_calls), 2)
        self.assertEqual(continued.stop_reason, "loop_exhausted")
        # 额度再次耗尽 → 收尾调用产出真实回答（而不是把 harness 的提示当回答）。
        self.assertEqual(continued.final_response, "额度用完，先说结论")

    def test_run_final_without_tools(self):
        llm = RecordingLLM([text_final("直接回答")])
        runner = HarnessRunner(
            llm_client=llm,
            tool_registry=self.registry,
            config=LoopConfig(max_steps=5),
        )

        result = runner.run(list(PREFIX), "任务：echo hi")

        self.assertEqual(result.final_response, "直接回答")
        self.assertEqual(result.stop_reason, "final_response")
        self.assertEqual(result.tool_calls, [])

    def test_run_executes_allowed_tool_then_final(self):
        llm = RecordingLLM([text_tool(), text_final("echo 完成")])
        runner = HarnessRunner(
            llm_client=llm,
            tool_registry=self.registry,
            allowed_tool_names=["echo"],
            config=LoopConfig(max_steps=5),
        )

        result = runner.run(list(PREFIX), "任务：echo hi")

        self.assertEqual(result.stop_reason, "final_response")
        self.assertEqual(result.final_response, "echo 完成")
        self.assertEqual(len(result.tool_calls), 1)
        self.assertEqual(result.tool_calls[0]["tool_name"], "echo")

    def test_pending_confirmation_then_resume_same_instance(self):
        llm = RecordingLLM([text_tool(), text_final("批准后完成")])
        runner = HarnessRunner(
            llm_client=llm,
            tool_registry=self.registry,
            allowed_tool_names=["echo"],
            permission_gate=ConfirmAllPermissionGate(),
            config=LoopConfig(max_steps=5),
        )

        paused = runner.run(list(PREFIX), "任务：echo hi")
        self.assertEqual(paused.stop_reason, "pending_confirmation")
        self.assertEqual(paused.tool_calls, [])

        resumed = runner.resume_after_approval()
        self.assertEqual(resumed.stop_reason, "final_response")
        self.assertEqual(resumed.final_response, "批准后完成")
        self.assertEqual(len(resumed.tool_calls), 1)

    def test_resume_without_pending_raises(self):
        llm = RecordingLLM([])
        runner = HarnessRunner(
            llm_client=llm,
            tool_registry=self.registry,
        )
        with self.assertRaises(ValueError):
            runner.resume_after_approval()


if __name__ == "__main__":
    unittest.main()
