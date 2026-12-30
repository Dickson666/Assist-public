"""Qwen3-TTS 服务化封装。

两种交付形态共用同一套内核：

- **独立 CLI 服务**（开发验证）：`python -m tts_service.cli`，常驻交互，输入文本出音频。
- **可集成插件**（任意宿主）：`TtsPlugin`，只暴露配置文件 / 启动 / 输入输出 / 日志四类接口。

**三种合成模式**（整句模式是原有能力，流式与批量是新增，互不影响）：

1. 整句模式：`synthesize()` / `synthesize_bytes()` / `submit()`
2. 批量模式：`synthesize_batch()` / `batch_bytes()` / `submit_batch()` —— 一次模型调用多条文本
3. 流式模式：`open_stream()` —— 把 TTS 当作 LLM 的流式下游，按句摄入、按批合成、块式产出

文件播放（消费侧，与合成正交）：`from tts_service.playback import WavPlayer`，
详见 `playback.py` 模块说明与 SERVICE.md。

最小用法::

    from tts_service import TtsPlugin

    plugin = TtsPlugin.from_config_file("config/service.json")
    plugin.start()
    try:
        wav_path = plugin.synthesize("你好，世界")          # 整句
        paths = plugin.synthesize_batch(["第一句", "第二句"])  # 批量
        with plugin.open_stream(on_audio=play) as s:          # 流式
            for delta in llm_stream:
                s.feed_text(delta)
    finally:
        plugin.stop()
"""
from __future__ import annotations

from .backends import (
    BackendCapabilities,
    TtsBackend,
    available_backends,
    create_backend,
)
from .config import (
    AudioConfig,
    ConfigError,
    GenerationConfig,
    KokoroConfig,
    LoggingConfig,
    ModelConfig,
    PlaybackConfig,
    QueueConfig,
    ServiceConfig,
    StreamingConfig,
    load_config,
)
from .engine import TtsEngine, query_free_vram_mib
from .errors import (
    BusyError,
    JobCancelledError,
    JobTimeoutError,
    ModelLoadError,
    NotReadyError,
    PlaybackError,
    SynthesisError,
    TtsError,
)
from .logging import LogRecord, ServiceLogger
from .playback import StreamPlayer, default_output_device, list_output_devices, WavPlayer, play_file, stop_playback
from .plugin import PLUGIN_NAME, VERSION, JobHandle, JobRecord, JobState, TtsPlugin
from .streaming import AudioChunk, SentenceSplitter, StreamConfig, StreamSession

__version__ = VERSION

__all__ = [
    # 插件主体
    "TtsPlugin",
    "JobHandle",
    "JobRecord",
    "JobState",
    "PLUGIN_NAME",
    "VERSION",
    "__version__",
    # 流式模式
    "StreamSession",
    "StreamConfig",
    "AudioChunk",
    "SentenceSplitter",
    # 文件播放（winsound 后端，零新依赖）+ 流式播放（sounddevice，可选依赖）
    "WavPlayer",
    "play_file",
    "stop_playback",
    "StreamPlayer",
    "default_output_device",
    "list_output_devices",
    # 内核
    "TtsEngine",
    "query_free_vram_mib",
    # 后端（模型可换：qwen3 / kokoro）
    "TtsBackend",
    "BackendCapabilities",
    "create_backend",
    "available_backends",
    # 配置
    "ServiceConfig",
    "ModelConfig",
    "AudioConfig",
    "GenerationConfig",
    "KokoroConfig",
    "QueueConfig",
    "StreamingConfig",
    "LoggingConfig",
    "PlaybackConfig",
    "load_config",
    # 日志
    "ServiceLogger",
    "LogRecord",
    # 错误
    "TtsError",
    "ConfigError",
    "NotReadyError",
    "BusyError",
    "ModelLoadError",
    "SynthesisError",
    "JobTimeoutError",
    "JobCancelledError",
    "PlaybackError",
]
