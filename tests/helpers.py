from __future__ import annotations

import os
import shutil
import stat
from pathlib import Path

from llm import BaseLLM, LLMResponse, Message


def force_rmtree(path: str | Path) -> None:
    """删目录（清理测试临时工作区），**顺带清掉只读位**。

    为什么需要它：git 在 Windows 上把 `.git/objects/**` 置为**只读**，普通
    `shutil.rmtree` 会 PermissionError；而测试里清临时目录通常写成
    `rmtree(..., ignore_errors=True)`——那会把失败**吞掉**，于是临时 git 仓库留在
    `data/_tXX_scratch/` 里，污染**下一个**跑同一 scratch 的用例
    （实测：残留的 `gitws` 让另一个用例的目录清单断言多出一项）。
    """
    target = Path(path)

    def _retry(func, failed, _error) -> None:
        try:
            os.chmod(failed, stat.S_IWRITE)
            func(failed)
        except OSError:
            pass

    try:
        shutil.rmtree(target, onexc=_retry)
    except TypeError:  # pragma: no cover - Python < 3.12 的参数名不同
        shutil.rmtree(
            target, onerror=lambda func, failed, error: _retry(func, failed, error)
        )


class SequenceLLM(BaseLLM):
    def __init__(
        self,
        responses: list[str],
        *,
        reasoning_contents: list[str | None] | None = None,
        usage: dict | None = None,
        model: str = "test-model",
    ) -> None:
        self.responses = list(responses)
        self.reasoning_contents = list(reasoning_contents or [])
        self.calls: list[list[Message]] = []
        self.usage = usage or {
            "prompt_tokens": 10,
            "completion_tokens": 2,
            "total_tokens": 12,
        }
        self.model = model

    def chat(self, messages: list[Message]) -> str:
        self.calls.append(messages)
        if not self.responses:
            return '{"type":"final_response","content":"ok"}'
        return self.responses.pop(0)

    def chat_with_metadata(self, messages: list[Message]) -> LLMResponse:
        reasoning_content = (
            self.reasoning_contents.pop(0) if self.reasoning_contents else None
        )
        return LLMResponse(
            content=self.chat(messages),
            reasoning_content=reasoning_content,
            usage=self.usage,
            model=self.model,
        )
