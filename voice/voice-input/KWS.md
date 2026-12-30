# KWS 关键词唤醒模式（kws_sensevoice.py）使用与测试说明

> 免按键语音唤醒：常驻监听麦克风 → fsmn-kws（CTC 关键词检测）命中唤醒词 →
> 自动采集指令语音 → fsmn-vad 分割 → SenseVoice 转文字。
> 环境准备、依赖与识别管线详见 [PTT.md](PTT.md) 与 [README.md](README.md)，本文只讲唤醒模式本身。

## 1. 工作流程

```
麦克风常开 ──> 滑动窗口(3s) 每 0.5s 喂 fsmn-kws 关键词检测
                        │
                  命中『小云小云』(score ≥ 门槛)
                        ▼
              [唤醒] 采集指令语音（含唤醒前 1.5s 回看，避免掐头）
                        │
        能量端点：说过话后静音 1.2s（或达 15s 上限）
                        ▼
        存 WAV(rec_时间戳.wav) ──> fsmn-vad 离线分割 ──> 逐段 SenseVoice
                        ▼
              控制台打印 [识别结果]（与 PTT 模式完全一致）
```

- 唤醒词模型：`iic/speech_charctc_kws_phone-xiaoyun`（CTC 语音唤醒-移动端-单麦-16k-小云小云，
  ModelScope 官方离线 KWS 模型，本地 `models\models\iic--speech_charctc_kws_phone-xiaoyun`，145.7 MB）；
- `keywords.json` 显示该模型的主唤醒词即"小云小云"；`--word` 可以换任意中文短语
  （只是配置解码候选，并非训练新词），**非训练词的命中率会明显下降**；
- 唤醒延迟 ≈ 0.5s 检测间隔 + 小模型推理（几十 ms）；
- 误报控制：`--score` 提高置信度门槛；提交/忽略后 KWS 滑窗清零，指令音频不会被再次当成唤醒词。

## 2. 启动与参数

> 环境变量与 PTT 模式相同，见 [PTT.md](PTT.md) §2。

```powershell
<你的 Python>\python.exe kws_sensevoice.py                 # 监听"小云小云"
<你的 Python>\python.exe kws_sensevoice.py --score 0.5     # 提高误报门槛
<你的 Python>\python.exe kws_sensevoice.py --device 2      # 换麦克风
<你的 Python>\python.exe kws_sensevoice.py --selftest      # 离线通路测试
```

（`<你的 Python>` 指本机 3.12 解释器所在目录，按本机填写）

启动后看到 `唤醒词『小云小云』监听中...` 即就绪；`Ctrl+C` 退出。录音保存位置与
PTT 相同（`data\recordings\`），识别输出格式也一致。

## 3. 测试方法

### 3.1 离线通路测试（无需麦克风，本会话已全部通过）

```powershell
python kws_sensevoice.py --selftest                                    # 自动用模型仓库官方样例
python kws_sensevoice.py --selftest <任意wav>                          # 指定文件（负向：应 0 命中）
```

实测记录（2026-09-22）：

| 用例 | 结果 |
| --- | --- |
| 官方样例 `kws_xiaoyunxiaoyun.wav`（4.5s，含唤醒词） | **2.75s 处命中，score 0.995**（滑窗内持续命中属正常，实际应用首次命中即转入录音态） |
| `data/jfk.flac`（11s，不含唤醒词；样例音频**不随仓库分发**，先跑 `python download_audio.py` 取回） | 0 命中（无误报，检测链路完整执行） |

### 3.2 真机测试步骤

1. 启动 `kws_sensevoice.py`（环境变量见 PTT.md §2），等 `监听中...` 提示；
2. 距麦克风正常距离，清楚说 **"小云小云"** → 控制台应出现
   `[唤醒] 检测到『小云小云』(score 0.9x)，请说指令...`；
3. 紧接着说一句指令（如"今天天气怎么样"），**说完停顿 1 秒左右**；
4. 控制台出现 `[已提交]` → `[识别结果] 今天天气怎么样？` → `[录音文件] ...`；
5. 边界用例：
   - 只喊唤醒词不说指令 → `[忽略] 唤醒后未检测到说话内容`；
   - 说完立即再说一次唤醒词 → 第一条指令提交后才会重新进入监听；
   - 连续多轮唤醒 → 每轮独立录音、独立识别。

## 4. 故障排查

| 现象 | 可能原因 | 处理 |
| --- | --- | --- |
| 喊了唤醒词没反应 | 发音/语速与训练分布差异大；距离远噪声大 | 吐字清晰、距离 30~50cm；`--score 0` 重试；必要时换 `--device` |
| 频繁误唤醒 | 环境噪声 / 电视人声 | 提高 `--score`（如 0.5）；脚本内 `NOISE_FACTOR` 调大 |
| 唤醒了但没有识别输出 | 唤醒后没说话（<0.3s 语音） | 属设计行为；说话即可 |
| 指令被提前截断 | 停顿超过 1.2s 被判结束 | 调大 config.toml 的 `[kws].end_silence_ms`（如 2000） |
| 唤醒延迟明显 | 检测间隔 + 推理 | 默认 ≈1s；可调小 config.toml 的 `[kws].hop_s`（如 0.3） |

## 5. 实现说明（给后续维护者）

- **为什么是滑窗而不是流式分块**：已装 funasr 1.4.16 的 `FsmnKWS.inference`
  不消费流式 cache（源码 `funasr/models/fsmn_kws/model.py`），逐块喂会丢上下文；
  官方流式方案 `iic/speech_sanm_kws_phone-xiaoyun-commands-online` 需要 funasr
  git 修复版（PR #3655/#3656），不适配当前 pip 版本。滑窗（3s 窗 >> 唤醒词长）
  无跨块截断问题，且小模型推理开销可忽略。
- **模型 ID 纠错记录**：网上旧示例写的 `iic/speech_fsmn_kws_zh-cn-16k-common(-pytorch)`
  在 ModelScope 已不存在（404），官方 [KWS 指南](https://github.com/modelscope/FunASR/blob/main/docs/keyword_spotting_zh.md)
  指定离线模型为 `iic/speech_charctc_kws_phone-xiaoyun`。
- **唤醒词解码**：CTC + tokens/seg_dict 前缀解码（`funasr/utils/kws_utils.py`），
  `keywords` 在每次 `generate(keywords=...)` 时传入。
- **端点检测**：能量法（噪声底 EMA × 3 为语音门限），只负责"何时停"；精确分段
  仍由管线里的 fsmn-vad 完成，两层互不冲突。
- **线程模型**：与 PTT 相同——音频回调只入队、主线程跑状态机与 KWS、
  ASR 工作线程做落盘与识别。
