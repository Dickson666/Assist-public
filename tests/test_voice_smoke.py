"""真机语音烟测（`RUN_VOICE_TESTS=1` 门控，默认整类跳过）。

与 `tests/test_llm_smoke.py` 的门控约定一致：默认不产生任何模型加载与音频
输出；显式开启后才会拉起真实子进程（TTS 需要 GPU 与显存；ASR 需要麦克风
驱动）。跑法：

    set RUN_VOICE_TESTS=1
    python -m unittest tests.test_voice_smoke -v

说明：
- TTS 用例验证 host-integration 契约的真机通路（握手 → 合成回执 → wav 落盘）；
- ASR 用例只验证 PTT 子进程能拉起并存活（模型加载），**不**要求人按键说话；
  完整的人工链路（按住 PTT 说话 → 识别 → 播报）见 `docs/development-progress.md` 的
  voice 段落，属手工验收项。
"""

import os
import time
import unittest

from config import load_config
from voice_host import AsrProcess, TtsProcess, wav_play_seconds

_RUN_VOICE_TESTS = os.environ.get("RUN_VOICE_TESTS") == "1"


@unittest.skipUnless(
    _RUN_VOICE_TESTS,
    "真机语音烟测：设置 RUN_VOICE_TESTS=1 开启（会拉起 GPU/音频子进程）",
)
class TestRealTtsProcess(unittest.TestCase):
    """真实 TTS 子进程：握手 + 一次合成（服务侧自动播放）。"""

    @classmethod
    def setUpClass(cls):
        voice_config = load_config().voice
        cls.tts = TtsProcess(
            python=voice_config.tts_python,
            config_path=voice_config.tts_config,
            startup_timeout_s=voice_config.tts_startup_timeout_s,
            synth_timeout_s=voice_config.tts_synth_timeout_s,
        )
        cls.tts.start()
        cls.ready = cls.tts.wait_ready()

    @classmethod
    def tearDownClass(cls):
        cls.tts.close()

    def test_handshake(self):
        self.assertTrue(
            self.ready,
            "TTS 握手超时：进程退出或未就绪（排查 logs/voice_tts.stderr.log）",
        )

    def test_speak_returns_existing_wav(self):
        if not self.ready:
            self.skipTest("TTS 未就绪，跳过合成用例")
        path = self.tts.speak("语音通道测试。")
        self.assertTrue(path and path.endswith(".wav"), f"回执异常：{path!r}")
        seconds = wav_play_seconds(path)
        self.assertIsNotNone(seconds, f"产物不是合法 wav：{path}")
        self.assertGreater(seconds, 0.1)

    def test_speak_stream_plays_through(self):
        """流式播报主路径：按句边合成边播，以 [stream] 统计行为完成信号。"""
        if not self.ready:
            self.skipTest("TTS 未就绪，跳过流式播报用例")
        stats = self.tts.speak_stream("语音通道测试。这是流式播报。")
        self.assertIn("已播完", stats)


@unittest.skipUnless(
    _RUN_VOICE_TESTS,
    "真机语音烟测：设置 RUN_VOICE_TESTS=1 开启（会拉起 GPU/音频子进程）",
)
class TestRealAsrProcess(unittest.TestCase):
    """真实 ASR 子进程：拉起 + 存活（不要求人按键说话）。"""

    def test_ptt_process_stays_alive(self):
        voice_config = load_config().voice
        asr = AsrProcess(
            launcher=voice_config.asr_launcher,
            mode="ptt",
            ptt_key=voice_config.asr_ptt_key,
            # 与 VoiceHost._start_asr 同形态：venv 直启（voice.bat 已退役删除）。
            python=voice_config.asr_python or None,
        )
        asr.start()
        try:
            # 不按键：进程应在模型加载期间保持存活（缓存加载约 5s）。
            time.sleep(3)
            self.assertTrue(asr.is_running, "PTT 子进程启动后 3s 内退出")
        finally:
            asr.stop()


@unittest.skipUnless(
    _RUN_VOICE_TESTS,
    "真机语音烟测：设置 RUN_VOICE_TESTS=1 开启（会拉起 GPU/音频子进程）",
)
class TestRealKwsProcess(unittest.TestCase):
    """真实 KWS 子进程：拉起 + 存活（不要求人喊唤醒词）。"""

    def test_kws_process_stays_alive(self):
        voice_config = load_config().voice
        asr = AsrProcess(
            launcher=voice_config.asr_launcher,
            mode="kws",
            ptt_key=voice_config.asr_ptt_key,
            # 与 VoiceHost._start_asr 同形态：venv 直启（voice.bat 已退役删除）。
            python=voice_config.asr_python or None,
        )
        asr.start()
        try:
            # 不喊唤醒词：kws 全模式加载 fsmn-kws + SenseVoice + fsmn-vad（约 5s），
            # 进程应保持存活。注意 `--key` 不能传给 kws（其 argparse 无此参数）。
            time.sleep(3)
            self.assertTrue(asr.is_running, "KWS 子进程启动后 3s 内退出")
        finally:
            asr.stop()


if __name__ == "__main__":
    unittest.main()
