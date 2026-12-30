# -*- coding: utf-8 -*-
"""
asr_service —— voice 语音服务的即插即用入口包。

其它服务/脚本引入本包的方式（一次性把 voice/ 加入 sys.path 即可）：

    import sys
    sys.path.insert(0, r"<仓库根>/voice")                # 换成你自己的仓库位置，或用 PYTHONPATH
    import asr_service

    # 1) 当引擎用：转写文件 / 内存音频
    engine = asr_service.create_engine()                 # 懒加载，首次转写才加载模型
    result = engine.transcribe_file("data/sample.wav")   # -> TranscriptionResult
    print(result.text)

    # 2) 当交互会话用：回调式拿结果
    session = asr_service.PushToTalkSession(engine, ptt_key="f9",
                                            on_result=lambda r, wav: print(r.text))
    session.run()                                        # 阻塞运行，Ctrl+C 退出

    session = asr_service.WakeWordSession(engine, on_result=lambda r, wav: print(r.text))
    session.run()

自举行为（__init__ 导入时完成，全部 setdefault，不覆盖外部配置）：
    1. 把 voice/site-packages（依赖所在）与 voice/ 本身挂进 sys.path；
       若存在 ../tmpdir/pysite 也一并挂入；
    2. 设置 MODELSCOPE_CACHE / MODELSCOPE_HOME 指向 voice/ 内部；
    3. 显式导入 sitecustomize（依赖目录里带了它才需要），用于修 `--target` 安装下的
       distutils 兼容问题；没有该模块则静默跳过。
"""

import os as _os
import sys as _sys
from importlib.util import find_spec as _find_spec
from pathlib import Path as _Path

_VOICE_ROOT = _Path(__file__).resolve().parent.parent   # voice/
_SITE = _VOICE_ROOT / "site-packages"
_SHIM = _VOICE_ROOT.parent / "tmpdir" / "pysite"

# 依赖并入宿主 venv 后（当前解释器已能解析 funasr），跳过 _SITE——
# 旧 site-packages 里的 CPU torch 会反向遮蔽 venv 的 CUDA torch。
# 独立运行（_SITE 本就在 PYTHONPATH 里）行为不变：
# funasr 能否解析与 _SITE 是否插入无关，守卫两种场景下都安全。
_DEPENDS_AVAILABLE = _find_spec("funasr") is not None

_site_entries = () if _DEPENDS_AVAILABLE else (_SITE,)
for _p in (*_site_entries, _VOICE_ROOT, _SHIM):
    if _p.is_dir() and str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))

# 统一配置加载（config.toml；缺失/损坏时回退内置默认值，见 voice_config.py）
import voice_config as _vc  # noqa: E402

# 模型缓存/SDK 目录收进 voice/（必须在 import funasr 之前设置；路径来自 config.toml [paths]）
_os.environ.setdefault("MODELSCOPE_CACHE", str(_vc.MODELS_DIR))
_os.environ.setdefault("MODELSCOPE_HOME", str(_vc.MODELSCOPE_HOME))

# 导入依赖目录里的 sitecustomize（没有该模块就静默跳过）
try:
    import sitecustomize as _sitecustomize  # noqa: F401
except Exception:  # pragma: no cover - 没有该模块时静默跳过
    pass

from .engine import ASREngine, TranscriptionResult, Segment, create_engine  # noqa: E402
from .recorders import (  # noqa: E402
    DEFAULT_KEYWORD,
    KEY_ALIASES,
    KWS_MODEL_ID,
    KwsWatcher,
    PushToTalkSession,
    WakeWordSession,
    kws_selftest,
    load_kws_model,
    print_transcription,
)

__version__ = "1.0.0"

__all__ = [
    "ASREngine",
    "TranscriptionResult",
    "Segment",
    "create_engine",
    "PushToTalkSession",
    "WakeWordSession",
    "KwsWatcher",
    "load_kws_model",
    "kws_selftest",
    "print_transcription",
    "KEY_ALIASES",
    "KWS_MODEL_ID",
    "DEFAULT_KEYWORD",
]
