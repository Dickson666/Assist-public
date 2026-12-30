# -*- coding: utf-8 -*-
"""
test_service.py —— asr_service 包的插件化通路测试（不碰麦克风/键盘）。

模拟"其它服务"引入本包的完整路径：
    sys.path 指向 voice/ -> import asr_service（自举） -> create_engine()
    -> transcribe_file / transcribe_array -> 校验结果。

用法：
    python test_service.py

测试音频需要先取回（见 README「测试音频」）：`data/jfk.flac` 由
`python download_audio.py` 联网取回，`data/test_concat_jfk.wav` 由它在运行时合成。
语音源缺失时本脚本显式跳过（打印原因并以非零码退出），不会当成通过。
"""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))          # 模拟外部服务把 voice/ 加入 sys.path

import asr_service                     # noqa: E402  触发包自举（sys.path/env/sitecustomize）
from download_audio import ensure_concat_fixture, ensure_jfk  # noqa: E402


def main() -> None:
    print("[0/3] 统一配置加载（config.toml）...")
    import voice_config
    assert voice_config.CFG.engine.target_sr == 16000, "engine.target_sr 配置异常"
    assert voice_config.MODELS_DIR.is_dir(), f"模型目录不存在: {voice_config.MODELS_DIR}"

    jfk = ensure_jfk()
    concat = ensure_concat_fixture()
    if jfk is None or concat is None:
        print("[跳过] 语音夹具不随公开仓库分发：先运行 python download_audio.py "
              "取回样例音频后重试。")
        sys.exit(2)

    print("[1/3] 引擎文件转写（jfk.flac）...")
    engine = asr_service.create_engine(lazy=False)
    result = engine.transcribe_file(jfk)
    print(f"      text: {result.text}")
    print(f"      segments: {result.n_segments} | vad_ms: {result.vad_ms} | asr_ms: {result.asr_ms}")
    assert result.n_segments >= 1 and "fellow americans" in result.text.lower(), "文件转写结果异常"

    print("[2/3] 内存数组转写（test_concat_jfk.wav，双语句分割用例）...")
    import soundfile as sf
    audio, sr = sf.read(str(concat), dtype="int16")
    if audio.ndim > 1:
        audio = audio.mean(axis=1).astype("int16")
    r2 = engine.transcribe_array(audio, sr)
    print(f"      text: {r2.text[:80]}...")
    assert r2.n_segments >= 2, f"数组转写分段异常（{r2.n_segments} 段，应为 >=2）"

    print("[3/3] 包面导出检查...")
    for name in ("PushToTalkSession", "WakeWordSession", "KwsWatcher",
                 "load_kws_model", "kws_selftest", "KEY_ALIASES", "DEFAULT_KEYWORD"):
        assert hasattr(asr_service, name), f"缺少导出: {name}"

    print("asr_service 插件化通路测试通过 ✔")


if __name__ == "__main__":
    main()
