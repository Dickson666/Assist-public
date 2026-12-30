# -*- coding: utf-8 -*-
"""
voice_config.py —— voice 统一配置加载器（config.toml 的唯一读取入口）。

约定：
    - 内置默认值在 _DEFAULTS；config.toml 只覆盖想改的项（按段深合并）；
    - 相对路径一律相对 voice/ 根目录解析（resolve_path）；
    - 配置文件缺失/损坏时回退内置默认值并向 stderr 打警告，
      绝不让插件使用方因配置问题直接崩掉；
    - CFG 在进程内只加载一次（import 时求值）；修改 config.toml 后重启生效。

用法：
    from voice_config import CFG, resolve_path
    print(CFG.kws.keyword)
    models_dir = resolve_path(CFG.paths.models_dir)

设计说明：本模块只依赖标准库（tomllib/pathlib），被 asr_service 包与
sensevoice_pipeline 共同引用，是两者之间唯一的配置来源，避免循环导入。
"""

import sys
import tomllib
from copy import deepcopy
from pathlib import Path

VOICE_ROOT = Path(__file__).resolve().parent
CONFIG_FILE = VOICE_ROOT / "config.toml"

# ---------------------------------------------------------------------------
# 内置默认值：与初验实测参数一致；config.toml 出现即可覆盖（按段深合并）
# ---------------------------------------------------------------------------
_DEFAULTS = {
    "engine": {
        "backend": "torch",            # torch | sherpa（预留）
        "device": "auto",              # auto | cpu | cuda:0
        "lazy": True,                  # 懒加载模型
        "target_sr": 16000,            # 统一采样率
    },
    "pipeline": {
        "asr_model_id": "iic/SenseVoiceSmall",
        "vad_model_id": "fsmn-vad",
        "language": "auto",            # auto | zh | en | yue | ja | ko
        "use_itn": True,               # 标点 + 数字归一化（模型内建）
        "max_single_segment_ms": 30000,
        "pad_ms": 100,
        "min_segment_ms": 200,
    },
    "ptt": {
        "min_duration_s": 0.3,
        "default_key": "f9",
    },
    "kws": {
        "model_id": "iic/speech_charctc_kws_phone-xiaoyun",
        "keyword": "小云小云",
        "score": 0.0,
        "window_s": 3.0,
        "hop_s": 0.5,
        "pre_wake_s": 1.5,
        "end_silence_ms": 1200,
        "max_cmd_s": 15,
        "min_speech_s": 0.3,
    },
    "mic": {
        "block_ms": 50,
        "noise_ema": 0.95,
        "noise_factor": 3.0,
        "noise_min_rms": 200.0,
    },
    "paths": {
        "models_dir": "models",
        "modelscope_home": ".modelscope",
        "recordings_dir": "data/recordings",
    },
}


def _deep_merge(base: dict, override: dict) -> dict:
    """递归合并：override 里的值覆盖 base，其余保留（base 不被原地修改）。"""
    out = deepcopy(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = value
    return out


class _Section(dict):
    """让配置段支持属性访问：CFG.kws.keyword 等。"""

    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError as exc:
            raise AttributeError(f"配置项不存在: {name}") from exc

    def __setattr__(self, name, value):
        self[name] = value


def _wrap(d: dict) -> _Section:
    return _Section({k: _wrap(v) if isinstance(v, dict) else v for k, v in d.items()})


def _load_merged() -> dict:
    """读 config.toml 并与默认值深合并；缺失/损坏时回退默认值并警告。"""
    merged = deepcopy(_DEFAULTS)
    if CONFIG_FILE.exists():
        try:
            with open(CONFIG_FILE, "rb") as f:
                user = tomllib.load(f)
            merged = _deep_merge(merged, user)
        except Exception as exc:
            print(f"[voice_config] 警告：解析 {CONFIG_FILE} 失败（{exc}），已回退内置默认值",
                  file=sys.stderr)
    else:
        print(f"[voice_config] 提示：未找到 {CONFIG_FILE}，使用内置默认值", file=sys.stderr)
    return merged


CFG = _wrap(_load_merged())


def resolve_path(p) -> Path:
    """路径解析：绝对路径原样返回，相对路径基于 voice/ 根目录。"""
    path = Path(p)
    return path if path.is_absolute() else VOICE_ROOT / path


# 常用路径的预解析值（bootstrap / 会话类直接用）
MODELS_DIR = resolve_path(CFG.paths.models_dir)
MODELSCOPE_HOME = resolve_path(CFG.paths.modelscope_home)
RECORDINGS_DIR = resolve_path(CFG.paths.recordings_dir)
