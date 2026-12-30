"""Qwen3-TTS-12Hz-0.6B-CustomVoice 后端。

本文件是把原来 `engine.py` 里 Qwen 专属的三段代码**原样搬过来**（行为不变），
只是换了个位置，便于与 Kokoro 并列。改动它等于改动已验证的基线，
所以除非有实测依据，不要动这里的 kwargs 组装顺序与默认值。
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from .base import BackendCapabilities, SynthRequest, TtsBackend


class Qwen3Backend(TtsBackend):
    name = "qwen3"
    label = "Qwen3-TTS-12Hz-0.6B-CustomVoice"
    default_path = "models/Qwen3-TTS-12Hz-0.6B-CustomVoice"

    # ---------------------------------------------------------------- 生命周期
    def load(self, *, model_dir: Path, device: str, dtype: str, attn_implementation: str) -> Any:
        import torch

        from qwen_tts import Qwen3TTSModel

        # 12Hz 分词器由模型自身从 <model_dir>/speech_tokenizer/ 读取，
        # 无需额外参数，也不依赖网络（README §9.8）。
        return Qwen3TTSModel.from_pretrained(
            str(model_dir),
            device_map=device,
            dtype=getattr(torch, dtype),
            attn_implementation=attn_implementation,
        )

    def capabilities(self, model: Any) -> BackendCapabilities:
        speakers: list[str] = []
        languages: list[str] = []
        for attr, target in (
            ("get_supported_speakers", speakers),
            ("get_supported_languages", languages),
        ):
            getter = getattr(model, attr, None)
            if callable(getter):
                try:
                    target.extend(str(v).lower() for v in (getter() or []))
                except Exception:  # noqa: BLE001
                    pass
        return BackendCapabilities(
            speakers=speakers,
            languages=languages,
            supports_instruct=False,      # 0.6B-CustomVoice 不支持风格指令
            supports_voice_clone=False,   # 需 Base 系列
            native_batch=True,            # 真·一次调用生成多条（吞吐关键）
            max_text_chars=0,             # 由 generation.max_text_chars 管
            sample_rate=24000,
            notes="batch 模式一次模型调用生成多条；单条 RTF 约 5，靠攒批压到 ~1",
        )

    def runtime_device(self, model: Any, fallback: str) -> str:
        inner = getattr(model, "model", None)
        device = getattr(inner, "device", None)
        return str(device) if device is not None else fallback

    # ------------------------------------------------------------------ 生成
    def generate(
        self,
        model: Any,
        request: SynthRequest,
        generation: Any,
    ) -> list[tuple[np.ndarray, int]]:
        texts = request.texts
        n = len(texts)
        spk = (request.speaker or generation.speaker).lower()
        lang = request.language or generation.language
        kwargs: dict[str, Any] = {
            "text": texts if n > 1 else texts[0],
            "language": [lang] * n if n > 1 else lang,
            "speaker": [spk] * n if n > 1 else spk,
            "max_new_tokens": request.max_new_tokens or generation.max_new_tokens,
        }
        if request.instruct:
            kwargs["instruct"] = [request.instruct] * n if n > 1 else request.instruct
        for key, value in (
            ("temperature", generation.temperature),
            ("top_p", generation.top_p),
            ("top_k", generation.top_k),
            ("repetition_penalty", generation.repetition_penalty),
        ):
            if value is not None:
                kwargs[key] = value

        wavs, sr = model.generate_custom_voice(**kwargs)
        return [(np.asarray(w), int(sr)) for w in wavs]

    def warmup_text(self, language: str) -> str:
        return "你好。"
