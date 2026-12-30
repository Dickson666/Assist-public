"""TTS 后端接口：把「模型专属」的部分从 `TtsEngine` 里切出来。

设计约束（为什么长这样）：
- `plugin.py` / `streaming.py` **只**通过 `engine.synthesize_batch(...)` 触达模型，
  所以后端只要实现这一个生成入口，四类接口 + 流式全部自动可用，不需要改上层。
- `tools/test_service.py` / `tools/test_streaming.py` 直接注入 `engine._model` 等属性，
  且假模型是 **Qwen 形状**（`generate_custom_voice` / `get_supported_speakers`）。
  因此后端采用「策略对象 + 由 engine 持有 model」的形式，而不是「后端自己持有模型」，
  这样原有注入方式继续有效（零回归）。
- 后端模块**一律不在导入期** import torch / qwen_tts / kokoro：选 qwen3 时不应该要求
  装了 kokoro，反之亦然。

新增后端只需：实现本文件的三条 `abstractmethod`，在 `backends/__init__.py` 注册名字。
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np


@dataclass
class SynthRequest:
    """一次生成请求（上层语义，与具体模型无关）。"""

    texts: list[str]
    speaker: str
    language: str
    instruct: str | None = None
    max_new_tokens: int | None = None


@dataclass
class BackendCapabilities:
    """后端自述能力，供 `describe()` 如实上报给宿主。"""

    speakers: list[str] = field(default_factory=list)
    languages: list[str] = field(default_factory=list)
    supports_instruct: bool = False
    supports_voice_clone: bool = False
    # 是否支持一次模型调用生成多条（Kokoro 的 KPipeline 是顺序处理，不是真批）
    native_batch: bool = False
    # 单条文本的**保证**上限（字符）；0 = 无保证限制
    max_text_chars: int = 0
    sample_rate: int = 24000
    notes: str = ""


def trim_silence(wave: np.ndarray, sample_rate: int, keep_ms: int, thresh: float = 1e-3) -> np.ndarray:
    """裁掉首尾静音，每端保留 `keep_ms` 毫秒。`keep_ms<=0` 或全静音时原样返回。

    为什么需要：实测 Kokoro 逐句合成的每句自带 ~350ms 首静音 + ~750ms 尾静音，
    拼接后**每个接缝多出 +1.18s**（Qwen 同口径只有 +0.21s）。裁到 60ms 后
    与整段一次合成只差 +0.10s。详见早期实测记录。
    """
    if keep_ms <= 0 or wave.size == 0:
        return wave
    loud = np.where(np.abs(wave) > thresh)[0]
    if loud.size == 0:
        return wave
    keep = int(sample_rate * keep_ms / 1000)
    start = max(0, int(loud[0]) - keep)
    end = min(wave.size, int(loud[-1]) + 1 + keep)
    return wave[start:end]


class TtsBackend(ABC):
    """模型后端。生命周期由 `TtsEngine` 驱动，本类不保证线程安全。"""

    #: 配置里 `model.backend` 的取值
    name: str = ""
    #: 人类可读名，用于日志
    label: str = ""
    #: `model.path` 留空时使用的默认模型目录（相对 base_dir）
    default_path: str = ""

    def __init__(self) -> None:
        #: 由 `TtsEngine.bind()` 注入的 `ServiceConfig`（后端读自己的专属配置段）
        self.config: Any = None

    def bind(self, config: Any) -> None:
        """注入/刷新配置。`reload_config()` 后 engine 会重新 bind。"""
        self.config = config

    # ------------------------------------------------------------- 必须实现
    @abstractmethod
    def load(self, *, model_dir: Path, device: str, dtype: str, attn_implementation: str) -> Any:
        """加载模型并返回模型对象（会被存进 `engine._model`）。"""

    @abstractmethod
    def capabilities(self, model: Any) -> BackendCapabilities:
        """模型加载完成后自述能力。"""

    @abstractmethod
    def generate(
        self,
        model: Any,
        request: SynthRequest,
        generation: Any,
    ) -> list[tuple[np.ndarray, int]]:
        """把 `request.texts` 逐条合成为 `[(waveform, sample_rate)]`，顺序与输入一致。"""

    # ------------------------------------------------------------- 可选覆盖
    def runtime_device(self, model: Any, fallback: str) -> str:
        """实际运行的设备（用于 `status()`）；默认回退到配置值。"""
        return fallback

    def unload(self, model: Any) -> None:
        """释放模型侧资源（如 Kokoro 的 pipeline 缓存）。`engine.stop()` 会调用。"""
        return None

    def warmup_text(self, language: str) -> str:
        """预热用文本；换语言时子类可覆盖以选对应语言的短句。"""
        return "你好。"

    def describe_extra(self) -> dict[str, Any]:
        """追加到 `status()` / `describe()` 的后端专属字段。"""
        return {}
