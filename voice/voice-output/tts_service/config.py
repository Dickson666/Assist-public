"""服务配置：默认值 → JSON 文件 → 环境变量覆盖，三层叠加后做校验。

设计对齐仓库既有范式（`config.py:expand_config_path`）：
- 路径字段支持 `~` 与 `${VAR}` / `$VAR` 展开，Windows / macOS 共用一份配置；
- 机器绝对路径不写死在代码里，一律走配置文件；
- 配置文件缺失不报错（用默认值），但显式传入的路径不存在要报错。
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

# 环境变量前缀：TTS_MODEL__DEVICE=cuda:0  =>  model.device
ENV_PREFIX = "TTS_"
ENV_SEP = "__"

_VAR_PATTERN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}|\$([A-Za-z_][A-Za-z0-9_]*)")

# playback.volume 的合法范围（与 tts_service/playback.py 保持一致）
_SECTION_FLOAT_MIN = 0.0
_PLAYBACK_VOLUME_MAX = 4.0


def expand_config_path(value: str) -> str:
    """展开 `~` 与 `$VAR` / `${VAR}`；未定义的变量原样保留（便于报错时定位）。"""

    def _sub(match: re.Match[str]) -> str:
        name = match.group(1) or match.group(2)
        return os.environ.get(name, match.group(0))

    return os.path.expanduser(_VAR_PATTERN.sub(_sub, value))


class ConfigError(ValueError):
    """配置非法（缺字段、类型不对、路径不存在等）。"""


@dataclass
class ModelConfig:
    """模型与设备。"""

    # 后端选择：qwen3 / kokoro（见 tts_service/backends/，可用别名如 qwen-tts）
    backend: str = "qwen3"
    # 模型目录；**留空表示使用该后端的默认目录**（backends.default_model_path）。
    # 这样换 backend 不需要同时改 path，也不会误指到另一个模型的目录。
    path: str = ""
    device: str = "cuda:0"
    dtype: str = "bfloat16"
    attn_implementation: str = "sdpa"
    # 显存预检门槛（MiB）：低于此值拒绝加载，避免直接 OOM
    min_free_vram_mib: int = 3500
    # 为 False 时跳过显存预检（仅用于无 GPU 的单元测试）
    require_gpu: bool = True

    def resolved_path(self, base_dir: Path) -> Path:
        """把（可能是相对的）模型路径解析为绝对路径。"""
        if self.path:
            raw = expand_config_path(self.path)
        else:  # 延迟导入：避免 config <-> backends 的循环导入
            from .backends import default_model_path

            raw = default_model_path(self.backend) or self.path
        candidate = Path(raw)
        if not candidate.is_absolute():
            candidate = base_dir / candidate
        return candidate.resolve()


@dataclass
class AudioConfig:
    """输出音频参数。"""

    sample_rate: int = 24000
    output_dir: str = "outputs/service"
    # 落盘文件名模板，可用 {job_id} {speaker} {timestamp}
    filename_template: str = "{timestamp}-{job_id}.wav"


@dataclass
class GenerationConfig:
    """生成参数（默认值取自模型自带 generation_config.json）。"""

    max_new_tokens: int = 1024
    language: str = "Chinese"
    speaker: str = "vivian"
    temperature: float | None = None
    top_p: float | None = None
    top_k: int | None = None
    repetition_penalty: float | None = None
    # 单条请求文本长度上限（字符），0 表示不限制；防止超长文本占满队列
    max_text_chars: int = 2000
    # 允许的音色白名单（小写）；空列表 = 采用模型自身报告的音色集合
    allowed_speakers: list[str] = field(default_factory=list)


@dataclass
class QueueConfig:
    """单卡串行队列：超出深度快速失败，而不是无限等待。"""

    max_depth: int = 8
    # 单个作业在队列里最长等待时间（秒）；0 表示不限制
    wait_timeout_s: float = 600.0
    # 单个作业生成上限（秒）；0 表示不限制
    job_timeout_s: float = 0.0
    # 保留的已完成作业记录数（内存里）
    history_size: int = 200


@dataclass
class StreamingConfig:
    """流式模式参数（新增模式，不影响整句接口）。

    默认值依据实测：首批 2 句压低首音延迟；后续批 8 句提高吞吐
    （混合长度实测 batch=8 时 RTF 1.07、batch=16 时 0.69，见早期实测记录）。
    """

    min_batch: int = 2
    max_batch: int = 8
    # 首句到达后最多再等多久就发批（秒）；0 = 凑够 min_batch 立即发
    first_batch_delay_s: float = 0.0
    # 允许在逗号等弱标点切分的最小片段长度；0 = 不用弱标点
    weak_split_min_chars: int = 40
    # 短于该长度的片段与后一句合并
    merge_below_chars: int = 6
    # 单片段硬上限，超长无标点时强制切
    hard_max_chars: int = 200
    # 音频块队列上限
    chunk_queue_size: int = 64
    # 批内长度差异上限（最长句/最短句）；超过则把短的先发掉，避免 padding 浪费。
    # 实测：1 长句 + 7 短句的批 RTF 1.98，而整齐批只有 0.74~0.78。
    max_len_ratio: float = 2.5


@dataclass
class KokoroConfig:
    """Kokoro 后端的专属选项（仅当 `model.backend == "kokoro"` 时生效）。

    默认值都来自实测，见早期实测记录：
    - `max_phonemes=500` 是截断防线。Kokoro 硬上限 510 音素，超过会**静默**丢弃
      且不打日志（`logger.disable("kokoro")`）。中文约 3.92 音素/字 → 约 128 汉字。
    - `trim_silence_ms=60` 是接缝防线。逐句合成每句自带 ~350ms 首 + ~750ms 尾静音，
      拼接后每接缝多 +1.18s；裁到 60ms 后与整段一次合成只差 +0.10s。
    """

    max_phonemes: int = 500
    trim_silence_ms: int = 60
    voices_subdir: str = "voices"
    # 只用于决定 ZHG2P 的版本（v1.0），不会联网
    repo_id: str = "hexgrad/Kokoro-82M"


@dataclass
class LoggingConfig:
    """日志接口配置。"""

    level: str = "INFO"
    # JSONL 落盘路径；空字符串表示不落盘
    jsonl_path: str = "logs/tts_service.jsonl"
    # 内存中保留的日志条数
    ring_size: int = 500
    # 是否把日志同时打到 stderr
    echo_stderr: bool = True


@dataclass
class PlaybackConfig:
    """本地播放选项（文件播放，随合成结果自动出声）。

    只影响 CLI 的自动播放行为；插件宿主按需组合 `tts_service.playback`。
    """

    enabled: bool = False
    # 播放音量（线性增益，1.0 = 原声）；范围 0~4
    volume: float = 1.0
    # 输出设备：空 = 系统默认设备（打开流时检测）；可写设备名（精确 → 子串匹配）
    # 或 list_output_devices() 里的序号。winsound 文件播放不支持选设备，忽略此字段。
    device: str = ""


@dataclass
class ServiceConfig:
    """服务完整配置。"""

    model: ModelConfig = field(default_factory=ModelConfig)
    audio: AudioConfig = field(default_factory=AudioConfig)
    generation: GenerationConfig = field(default_factory=GenerationConfig)
    queue: QueueConfig = field(default_factory=QueueConfig)
    streaming: StreamingConfig = field(default_factory=StreamingConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)
    playback: PlaybackConfig = field(default_factory=PlaybackConfig)
    kokoro: KokoroConfig = field(default_factory=KokoroConfig)
    # 配置来源（诊断用）
    source_files: list[str] = field(default_factory=list)

    # ---------------------------------------------------------------- 路径
    def output_dir(self, base_dir: Path) -> Path:
        raw = expand_config_path(self.audio.output_dir)
        candidate = Path(raw)
        if not candidate.is_absolute():
            candidate = base_dir / candidate
        return candidate

    def jsonl_path(self, base_dir: Path) -> Path | None:
        if not self.logging.jsonl_path:
            return None
        raw = expand_config_path(self.logging.jsonl_path)
        candidate = Path(raw)
        if not candidate.is_absolute():
            candidate = base_dir / candidate
        return candidate

    def to_dict(self, redact: bool = False) -> dict[str, Any]:
        """导出为纯 dict（可 JSON 序列化）。redact 预留给将来可能出现的敏感字段。"""
        data = asdict(self)
        return data

    # ---------------------------------------------------------------- 校验
    def validate(self) -> None:
        from .backends import available_backends, canonical_name

        if canonical_name(self.model.backend) not in available_backends():
            raise ConfigError(
                f"model.backend 非法: {self.model.backend!r}；"
                f"可用: {', '.join(available_backends())}"
            )
        if self.model.dtype not in {"bfloat16", "float16", "float32"}:
            raise ConfigError(f"model.dtype 非法: {self.model.dtype!r}")
        if self.model.attn_implementation not in {"sdpa", "eager"}:
            raise ConfigError(
                f"model.attn_implementation 非法: {self.model.attn_implementation!r}"
                "（flash_attention_2 在 Windows 不可用）"
            )
        if self.model.min_free_vram_mib < 0:
            raise ConfigError("model.min_free_vram_mib 不能为负")
        if self.audio.sample_rate <= 0:
            raise ConfigError("audio.sample_rate 必须为正")
        if self.generation.max_new_tokens <= 0:
            raise ConfigError("generation.max_new_tokens 必须为正")
        if not self.generation.speaker:
            raise ConfigError("generation.speaker 不能为空")
        if self.generation.max_text_chars < 0:
            raise ConfigError("generation.max_text_chars 不能为负")
        if not isinstance(self.generation.allowed_speakers, list):
            raise ConfigError("generation.allowed_speakers 必须是数组")
        if self.queue.max_depth <= 0:
            raise ConfigError("queue.max_depth 必须为正（串行队列至少要能放 1 个作业）")
        if self.queue.wait_timeout_s < 0 or self.queue.job_timeout_s < 0:
            raise ConfigError("queue 超时不能为负")
        if self.logging.ring_size <= 0:
            raise ConfigError("logging.ring_size 必须为正")
        if self.streaming.min_batch <= 0 or self.streaming.max_batch <= 0:
            raise ConfigError("streaming.min_batch / max_batch 必须为正")
        if self.streaming.min_batch > self.streaming.max_batch:
            raise ConfigError(
                f"streaming.min_batch({self.streaming.min_batch}) 不能大于 "
                f"max_batch({self.streaming.max_batch})"
            )
        if self.streaming.first_batch_delay_s < 0:
            raise ConfigError("streaming.first_batch_delay_s 不能为负")
        if self.streaming.chunk_queue_size <= 0:
            raise ConfigError("streaming.chunk_queue_size 必须为正")
        if self.streaming.hard_max_chars <= 0:
            raise ConfigError("streaming.hard_max_chars 必须为正")
        if self.streaming.max_len_ratio < 0:
            raise ConfigError("streaming.max_len_ratio 不能为负（0 表示不限制）")
        if self.logging.level.upper() not in {"DEBUG", "INFO", "WARNING", "ERROR"}:
            raise ConfigError(f"logging.level 非法: {self.logging.level!r}")
        if self.kokoro.max_phonemes <= 0 or self.kokoro.max_phonemes > 510:
            raise ConfigError(
                f"kokoro.max_phonemes 必须在 1~510 之间（Kokoro 硬上限 510）: "
                f"{self.kokoro.max_phonemes}"
            )
        if self.kokoro.trim_silence_ms < 0:
            raise ConfigError("kokoro.trim_silence_ms 不能为负（0 表示不裁剪）")
        if not self.kokoro.repo_id:
            raise ConfigError("kokoro.repo_id 不能为空")
        if not (_SECTION_FLOAT_MIN <= self.playback.volume <= _PLAYBACK_VOLUME_MAX):
            raise ConfigError(
                f"playback.volume 需在 {_SECTION_FLOAT_MIN}~{_PLAYBACK_VOLUME_MAX}: "
                f"{self.playback.volume}"
            )


# ------------------------------------------------------------------ 加载


def _deep_merge(target: dict[str, Any], patch: dict[str, Any]) -> dict[str, Any]:
    """递归合并：patch 覆盖 target，dict 逐层合并，其余类型直接替换。"""
    for key, value in patch.items():
        if isinstance(value, dict) and isinstance(target.get(key), dict):
            _deep_merge(target[key], value)
        else:
            target[key] = value
    return target


def _apply_env_overrides(data: dict[str, Any], env: dict[str, str] | None = None) -> list[str]:
    """把 TTS_SECTION__KEY 形式的环境变量写进配置。返回被覆盖的点分路径列表。"""
    env = os.environ if env is None else env
    applied: list[str] = []
    for name, raw in env.items():
        if not name.startswith(ENV_PREFIX) or name == ENV_PREFIX:
            continue
        path = name[len(ENV_PREFIX) :]
        if ENV_SEP not in path:
            continue
        keys = [k.lower() for k in path.split(ENV_SEP) if k]
        if not keys:
            continue
        node = data
        for key in keys[:-1]:
            nxt = node.get(key)
            if not isinstance(nxt, dict):
                nxt = {}
                node[key] = nxt
            node = nxt
        node[keys[-1]] = _coerce(raw)
        applied.append(".".join(keys))
    return sorted(applied)


def _coerce(raw: str) -> Any:
    """环境变量都是字符串，按 JSON 规则尽力还原类型，失败则保留字符串。"""
    lowered = raw.strip().lower()
    if lowered in {"true", "false"}:
        return lowered == "true"
    if lowered in {"none", "null", ""}:
        return None
    try:
        return json.loads(raw)
    except (ValueError, TypeError):
        return raw


def _dataclass_field_types(cls: type) -> dict[str, Any]:
    return {f.name: f for f in cls.__dataclass_fields__.values()}  # type: ignore[attr-defined]


def _build_section(cls: type, payload: Any, section: str) -> Any:
    """按 dataclass 定义挑字段，未知字段直接报错（避免拼错配置静默失效）。"""
    if payload is None:
        return cls()
    if not isinstance(payload, dict):
        raise ConfigError(f"配置段 {section} 必须是对象，实际是 {type(payload).__name__}")
    known = _dataclass_field_types(cls)
    unknown = sorted(set(payload) - set(known))
    if unknown:
        raise ConfigError(f"配置段 {section} 存在未知字段: {', '.join(unknown)}")
    return cls(**payload)


def load_config(
    path: str | Path | None = None,
    *,
    base_dir: str | Path | None = None,
    overrides: dict[str, Any] | None = None,
    env: dict[str, str] | None = None,
) -> tuple[ServiceConfig, Path]:
    """加载配置。

    参数:
        path: 配置文件路径；None 时尝试 `config/service.json`，不存在则用默认值。
        base_dir: 相对路径的基准目录；默认取配置文件所在目录的上一级（即 voice-output）。
        overrides: 代码级覆盖（优先级最高，用于测试）。
        env: 环境变量字典；默认取 os.environ。

    返回:
        (配置对象, 基准目录)
    """
    explicit = path is not None
    base = Path(base_dir).resolve() if base_dir is not None else None

    config_path: Path | None
    if explicit:
        config_path = Path(expand_config_path(str(path)))
        if not config_path.is_absolute() and base is not None:
            config_path = base / config_path
        config_path = config_path.resolve()
        if not config_path.is_file():
            raise ConfigError(f"配置文件不存在: {config_path}")
    else:
        guess = (base / "config" / "service.json") if base else None
        config_path = guess if guess and guess.is_file() else None

    if base is None:
        base = config_path.parents[1] if config_path is not None and len(config_path.parents) > 1 else Path.cwd()
        base = base.resolve()

    data: dict[str, Any] = {}
    source_files: list[str] = []
    if config_path is not None:
        try:
            data = json.loads(config_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ConfigError(f"配置文件不是合法 JSON: {config_path} ({exc})") from exc
        if not isinstance(data, dict):
            raise ConfigError(f"配置文件顶层必须是对象: {config_path}")
        source_files.append(str(config_path))

    _apply_env_overrides(data, env)
    if overrides:
        _deep_merge(data, overrides)

    data.pop("source_files", None)
    cfg = ServiceConfig(
        model=_build_section(ModelConfig, data.get("model"), "model"),
        audio=_build_section(AudioConfig, data.get("audio"), "audio"),
        generation=_build_section(GenerationConfig, data.get("generation"), "generation"),
        queue=_build_section(QueueConfig, data.get("queue"), "queue"),
        streaming=_build_section(StreamingConfig, data.get("streaming"), "streaming"),
        logging=_build_section(LoggingConfig, data.get("logging"), "logging"),
        playback=_build_section(PlaybackConfig, data.get("playback"), "playback"),
        kokoro=_build_section(KokoroConfig, data.get("kokoro"), "kokoro"),
        source_files=source_files,
    )
    unknown_top = sorted(
        set(data)
        - {"model", "audio", "generation", "queue", "streaming", "logging", "playback", "kokoro"}
    )
    if unknown_top:
        raise ConfigError(f"配置文件存在未知配置段: {', '.join(unknown_top)}")
    cfg.validate()
    return cfg, base


def config_with(cfg: ServiceConfig, **changes: Any) -> ServiceConfig:
    """返回替换了顶层字段的新配置（便于测试与宿主定制）。"""
    return replace(cfg, **changes)
