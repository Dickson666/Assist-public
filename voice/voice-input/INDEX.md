# voice-input 目录索引

> 本地语音识别子项目（FunASR + SenseVoice-Small）。环境、安装与测试音频见
> [README.md](README.md)。

## 快速开始

```powershell
$env:PYTHONPATH       = "<仓库根>\voice\site-packages"
$env:MODELSCOPE_CACHE = "<仓库根>\voice\models"
$env:MODELSCOPE_HOME  = "<仓库根>\voice\.modelscope"

<你的 Python>\python.exe hello_sensevoice.py [音频路径]
```

（`<仓库根>`、`<你的 Python>` 按本机填写。）

## 文件一览

| 条目 | 类型 | 说明 |
| --- | --- | --- |
| `README.md` | 文档 | 环境、安装依赖、测试音频、运行方式与已知告警 |
| `INDEX.md` | 文档 | 本文件：目录索引 |
| `hello_sensevoice.py` | 程序 | 文件转文字：走完整管线（VAD 离线分割 → 逐段识别） |
| `ptt_sensevoice.py` | 程序 | 按键说话：按住录音、松手存 WAV 并识别；`--key` / `--device` |
| `kws_sensevoice.py` | 程序 | 关键词唤醒（fsmn-kws「小云小云」）→ 自动录音 → 转文字；`--word` / `--score` / `--selftest` |
| `asr_service/` | 包 | 即插即用服务包：`ASREngine` + `PushToTalkSession` / `WakeWordSession` + 自举逻辑 |
| `sensevoice_pipeline.py` | 程序 | 管线共用模块：VAD 分割 → 切片 → 逐段识别 → 拼接 |
| `test_pipeline.py` | 程序 | 管线通路测试 + 文件转文字 CLI |
| `test_service.py` | 程序 | `asr_service` 插件化通路测试 |
| `download_audio.py` | 程序 | 取回测试音频（`jfk.flac`），并运行时合成双语句拼接夹具 |
| `voice_config.py` | 程序 | 配置加载器：默认值兜底 + `config.toml` 深合并 + 相对路径解析 |
| `config.toml` | 配置 | 模型 ID、设备、VAD 分段参数、唤醒词、端点阈值、录音目录等 |
| `requirements.txt` | 配置 | 依赖清单与重装命令 |
| `fetch_sdists.py`、`build_sdists.py` | 程序 | 生成 `wheels/` 里 4 个只有 sdist 的依赖 wheel（jieba / oss2 / crcmod / antlr4） |
| `INTEGRATION.md` | 文档 | 插件化集成指南：API 示例、回调一览、下游消费方式、内存要求 |
| `PTT.md` | 文档 | 按键说话的使用说明、人工测试步骤与故障排查 |
| `KWS.md` | 文档 | 关键词唤醒的使用说明、离线与真机测试步骤、故障排查 |
| `data/` | 目录 | 本机生成的测试音频（`download_audio.py` 取回 / 合成）与 PTT 录音存档 |
| `models/` | 目录 | 模型缓存（由 `MODELSCOPE_CACHE` 指向此处） |
| `.modelscope/` | 目录 | ModelScope SDK 配置目录（由 `MODELSCOPE_HOME` 指向此处） |
| `wheels/` | 目录 | 离线 wheelhouse（约 368 MB）：可用 `--no-index` 完全离线重装 |
| `site-packages/` | 目录 | 依赖安装目录，由 README「安装依赖」里的命令生成 |

## 外部依赖

| 路径 | 说明 |
| --- | --- |
| `<你的 Python 安装目录>\` | 系统 Python 3.12 解释器 |
| `voice\models\`、`voice\.modelscope\` | 模型缓存与 ModelScope SDK 配置目录 |

## 模型速查

| 模型 | 位置 |
| --- | --- |
| SenseVoiceSmall | `models\models\iic--SenseVoiceSmall`（约 893 MB，见 README） |
| fsmn-vad | `models\models\iic--speech_fsmn_vad_zh-cn-16k-common-pytorch`（约 4 MB，见 README） |
| charctc-kws | `models\models\iic--speech_charctc_kws_phone-xiaoyun`（约 146 MB，见 KWS.md） |
