"""服务错误类型。宿主按类型分支处理，不要靠字符串匹配。"""
from __future__ import annotations

from .config import ConfigError as ConfigError  # noqa: F401  统一从这里导出

__all__ = [
    "ConfigError",
    "TtsError",
    "NotReadyError",
    "BusyError",
    "ModelLoadError",
    "SynthesisError",
    "JobTimeoutError",
    "JobCancelledError",
    "PlaybackError",
]


class TtsError(RuntimeError):
    """本服务所有错误的基类。"""


class NotReadyError(TtsError):
    """服务未就绪（未调用 start()，或已 stop()，或模型加载中）。"""


class BusyError(TtsError):
    """队列已满，过载快速失败。

    宿主应当稍后重试或降级，而不是无限等待。
    """

    def __init__(self, message: str, *, queued: int = 0, max_depth: int = 0) -> None:
        super().__init__(message)
        self.queued = queued
        self.max_depth = max_depth


class ModelLoadError(TtsError):
    """模型加载失败（路径缺失、显存不足、依赖缺失等）。"""


class SynthesisError(TtsError):
    """生成过程失败。"""


class JobTimeoutError(TtsError):
    """作业等待或生成超时。"""


class JobCancelledError(TtsError):
    """作业已被取消。"""


class PlaybackError(TtsError):
    """本地播放失败（格式不支持、音量非法、平台无 winsound、播放器已关闭等）。"""
