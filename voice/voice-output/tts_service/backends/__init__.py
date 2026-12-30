"""后端注册表：按名字（配置里的 `model.backend`）创建后端实例。

新增一个后端只需要在这里加一行：`"名字": ("模块路径", "类名")`。
具体后端模块**延迟导入**，所以选 qwen3 时不要求安装 kokoro，反之亦然。
"""
from __future__ import annotations

import importlib
from typing import Any

from .base import BackendCapabilities, SynthRequest, TtsBackend, trim_silence

#: 注册表：规范名 -> (模块, 类)
_REGISTRY: dict[str, tuple[str, str]] = {
    "qwen3": ("tts_service.backends.qwen3", "Qwen3Backend"),
    "kokoro": ("tts_service.backends.kokoro", "KokoroBackend"),
}

#: 别名 -> 规范名（配置里写这些也能用）
_ALIASES: dict[str, str] = {
    "qwen": "qwen3",
    "qwen3-tts": "qwen3",
    "qwen-tts": "qwen3",
    "qwen3tts": "qwen3",
    "kokoro-82m": "kokoro",
    "kokoro82m": "kokoro",
}

__all__ = [
    "BackendCapabilities",
    "SynthRequest",
    "TtsBackend",
    "trim_silence",
    "available_backends",
    "canonical_name",
    "create_backend",
    "default_model_path",
]


def canonical_name(name: str) -> str:
    """把别名归一化成规范名；未知名字原样返回（由调用方决定是否报错）。"""
    key = (name or "").strip().lower()
    return _ALIASES.get(key, key)


def available_backends() -> list[str]:
    return sorted(_REGISTRY)


def create_backend(name: str, config: Any = None) -> TtsBackend:
    """按名字实例化后端并 bind 配置。未知名字抛 `ConfigError`。"""
    from ..config import ConfigError

    key = canonical_name(name)
    entry = _REGISTRY.get(key)
    if entry is None:
        raise ConfigError(
            f"未知的 model.backend: {name!r}；可用: {', '.join(available_backends())}"
        )
    module = importlib.import_module(entry[0])
    backend: TtsBackend = getattr(module, entry[1])()
    if config is not None:
        backend.bind(config)
    return backend


def default_model_path(name: str) -> str:
    """该后端在 `model.path` 留空时使用的默认模型目录。"""
    key = canonical_name(name)
    entry = _REGISTRY.get(key)
    if entry is None:
        return ""
    module = importlib.import_module(entry[0])
    return getattr(module, entry[1]).default_path
