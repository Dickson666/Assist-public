"""推理内核：模型生命周期（加载/释放/预热）+ 显存预检 + 单次生成。

只做「一件事做对」：把文本变成音频数组。并发、排队、日志落盘都在上层
（`plugin.py`）处理，所以这个类本身不保证线程安全。

**模型无关**：所有模型专属逻辑都在 `tts_service/backends/` 里，
由 `config.model.backend`（`qwen3` / `kokoro`）选择。本类负责的是与模型无关的部分：
显存预检、状态上报、串行锁、把请求交给后端。换后端不需要改 `plugin.py` / `streaming.py`。
"""
from __future__ import annotations

import subprocess
import threading
import time
from pathlib import Path
from typing import Any

from .backends import (
    BackendCapabilities,
    SynthRequest,
    TtsBackend,
    canonical_name,
    create_backend,
)
from .config import ServiceConfig
from .errors import ModelLoadError, NotReadyError, SynthesisError
from .logging import ServiceLogger, preview_text

_DTYPES = ("bfloat16", "float16", "float32")


def query_free_vram_mib(index: int = 0) -> tuple[int, int, str] | None:
    """返回 (free_mib, total_mib, gpu_name)；查不到返回 None。"""
    try:
        out = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=memory.free,memory.total,name",
                "--format=csv,noheader,nounits",
                "-i",
                str(index),
            ],
            capture_output=True,
            text=True,
            timeout=30,
            check=True,
        ).stdout.strip()
    except Exception:  # noqa: BLE001  没有 nvidia-smi / 无 GPU 都走这里
        return None
    if not out:
        return None
    # 名称字段可能含逗号，只切前两个数字
    try:
        free_s, total_s, name = out.split(", ", 2)
        return int(free_s), int(total_s), name
    except ValueError:
        return None


class TtsEngine:
    """模型持有者。start() 幂等，可由多个调用方共享。"""

    def __init__(self, config: ServiceConfig, base_dir: Path, logger: ServiceLogger) -> None:
        self.config = config
        self.base_dir = Path(base_dir)
        self.logger = logger
        self._model: Any = None
        self._torch: Any = None
        self._lock = threading.RLock()
        self._started_at: float | None = None
        self._load_seconds: float | None = None
        self._runtime_device: str | None = None
        self._speakers: list[str] = []
        self._languages: list[str] = []
        # 模型后端：由 config.model.backend 决定，模型专属逻辑全在它里面
        self._backend: TtsBackend = create_backend(config.model.backend, config)
        self._caps: BackendCapabilities = BackendCapabilities()

    # ------------------------------------------------------------ 后端
    @property
    def backend(self) -> TtsBackend:
        return self._backend

    @property
    def capabilities(self) -> BackendCapabilities:
        """后端自述能力（未 start 时是空的能力集）。"""
        return self._caps

    def _sync_backend(self) -> None:
        """让后端实例与当前配置一致（reload_config 可能换了 backend）。"""
        current = canonical_name(self._backend.name)
        wanted = canonical_name(self.config.model.backend)
        if current != wanted:
            self.logger.info(
                "backend.switched",
                f"后端切换 {current} -> {wanted}",
                extra={"from": current, "to": wanted},
            )
            self._backend = create_backend(self.config.model.backend, self.config)
        else:
            self._backend.bind(self.config)

    # ------------------------------------------------------------ 状态查询
    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    @property
    def speakers(self) -> list[str]:
        return list(self._speakers)

    @property
    def languages(self) -> list[str]:
        return list(self._languages)

    @property
    def runtime_device(self) -> str | None:
        return self._runtime_device

    @property
    def load_seconds(self) -> float | None:
        return self._load_seconds

    def model_dir(self) -> Path:
        return self.config.model.resolved_path(self.base_dir)

    # ------------------------------------------------------------ 生命周期
    def start(self, warmup: bool = False) -> dict[str, Any]:
        """加载模型。幂等：已加载则直接返回当前状态。"""
        with self._lock:
            if self._model is not None:
                return self.status()
            self._sync_backend()
            path = self.model_dir()
            if not path.is_dir():
                raise ModelLoadError(
                    f"模型目录不存在: {path}（backend={self._backend.name}）"
                )

            self._preflight_vram()

            try:
                import torch
            except ImportError as exc:  # pragma: no cover - 依赖缺失时给出可操作提示
                raise ModelLoadError(
                    f"无法导入 torch: {exc}。请使用 voice-output/.venv 下的解释器。"
                ) from exc
            self._torch = torch

            device_map = self._device_map()

            self.logger.info(
                "model.loading",
                f"加载模型 {path.name}（backend={self._backend.name}, "
                f"dtype={self.config.model.dtype}, device={device_map}）",
                extra={
                    "backend": self._backend.name,
                    "model_dir": str(path),
                    "dtype": self.config.model.dtype,
                    "device": device_map,
                },
            )
            t0 = time.time()
            try:
                model = self._backend.load(
                    model_dir=path,
                    device=device_map,
                    dtype=self.config.model.dtype,
                    attn_implementation=self.config.model.attn_implementation,
                )
            except ModelLoadError:
                raise
            except Exception as exc:  # noqa: BLE001
                raise ModelLoadError(
                    f"模型加载失败 [{self._backend.name}]: {type(exc).__name__}: {exc}"
                ) from exc

            self._model = model
            self._load_seconds = time.time() - t0
            self._started_at = time.time()
            self._capture_capabilities()

            if warmup:
                self._warmup()

            status = self.status()
            self.logger.info(
                "model.ready",
                f"模型就绪，耗时 {self._load_seconds:.1f}s",
                duration_s=self._load_seconds,
                extra={
                    "runtime_device": self._runtime_device,
                    "vram_allocated_mib": status.get("vram_allocated_mib"),
                },
            )
            return status

    def stop(self) -> None:
        """释放模型与显存。幂等。"""
        with self._lock:
            if self._model is None:
                return
            try:
                self._backend.unload(self._model)
            except Exception as exc:  # noqa: BLE001  释放失败不应阻断停止
                self.logger.warning("model.unload_warning", f"后端释放时告警: {exc}")
            self._model = None
            self._speakers = []
            self._languages = []
            self._runtime_device = None
            self._caps = BackendCapabilities()
            if self._torch is not None and self._torch.cuda.is_available():
                try:
                    self._torch.cuda.empty_cache()
                except Exception:  # noqa: BLE001
                    pass
            self.logger.info("model.unloaded", "模型已释放")

    def warmup(self) -> dict[str, Any]:
        """预热：跑一小段生成，把 CUDA kernel 与分配器提前热起来。

        需要已 start()。返回本次预热耗时信息。
        """
        with self._lock:
            if self._model is None:
                raise NotReadyError("warmup 需要先调用 start()")
            t0 = time.time()
            self._warmup()
            elapsed = time.time() - t0
            self.logger.info("model.warmup", f"预热完成 {elapsed:.1f}s", duration_s=elapsed)
            return {"warmup_seconds": elapsed}

    # ------------------------------------------------------------ 生成
    def synthesize(
        self,
        text: str,
        *,
        speaker: str | None = None,
        language: str | None = None,
        instruct: str | None = None,
        max_new_tokens: int | None = None,
    ) -> tuple[Any, int]:
        """把文本合成为 (waveform, sample_rate)。waveform 为 1 维 float 数组。"""
        normalized = (text or "").strip()
        if not normalized:
            raise SynthesisError("文本为空，拒绝生成")
        waveform, sr = self.synthesize_batch(
            [normalized],
            speaker=speaker,
            language=language,
            instruct=instruct,
            max_new_tokens=max_new_tokens,
        )[0]
        return waveform, sr

    def synthesize_batch(
        self,
        texts: list[str],
        *,
        speaker: str | None = None,
        language: str | None = None,
        instruct: str | None = None,
        max_new_tokens: int | None = None,
    ) -> list[tuple[Any, int]]:
        """批量合成：一次请求生成多条文本，返回与输入等长的 [(waveform, sample_rate)]。

        是否"一次模型调用"**取决于后端**（看 `capabilities().native_batch`）：
        - `qwen3`：真·批调用。这是它的吞吐关键——同一调用内处理 16 条，
          RTF 从 5.73 降到 0.69（详见早期实测记录）。
        - `kokoro`：顺序逐条。它的单条 RTF 已只有 0.06，批处理没有收益。
        无论哪种，本方法的语义（条数与顺序都与输入一致）不变。
        """
        normalized = [(t or "").strip() for t in texts]
        if not normalized:
            raise SynthesisError("批量文本为空")
        if any(not t for t in normalized):
            raise SynthesisError("批量文本中存在空条目，拒绝生成")

        with self._lock:
            model = self._model
            if model is None:
                raise NotReadyError("模型未加载，请先调用 start()")
            gen = self.config.generation
            spk = (speaker or gen.speaker).lower()
            lang = language or gen.language
            n = len(normalized)
            request = SynthRequest(
                texts=normalized,
                speaker=spk,
                language=lang,
                instruct=instruct,
                max_new_tokens=max_new_tokens,
            )
            t0 = time.time()
            try:
                raw = self._backend.generate(model, request, gen)
            except SynthesisError:
                raise
            except Exception as exc:  # noqa: BLE001
                self._maybe_release_after_oom(exc)
                raise SynthesisError(
                    f"生成失败 [{spk}/{lang}, batch={n}]: {type(exc).__name__}: {exc}"
                ) from exc
            elapsed = time.time() - t0

        out = [(w, int(sr)) for w, sr in raw]
        if len(out) != n:
            raise SynthesisError(
                f"后端 {self._backend.name} 返回条数不匹配：请求 {n} 条、返回 {len(out)} 条"
            )
        first_sr = out[0][1] if out else 0
        total_audio = sum(len(w) for w, _ in out) / float(first_sr) if first_sr else 0.0
        self.logger.debug(
            "synthesis.batch_done",
            f"批量生成 {len(out)} 条 / {total_audio:.2f}s 音频",
            speaker=spk,
            language=lang,
            text_length=sum(len(t) for t in normalized),
            duration_s=elapsed,
            audio_duration_s=total_audio,
            rtf=round(elapsed / total_audio, 2) if total_audio else None,
            extra={
                "batch_size": len(out),
                "backend": self._backend.name,
                "native_batch": self._caps.native_batch,
            },
        )
        return out

    # ------------------------------------------------------------ 内部
    def _device_map(self) -> str:
        device = self.config.model.device
        if self.config.model.require_gpu:
            torch = self._torch
            if torch is None or not torch.cuda.is_available():
                raise ModelLoadError(
                    "配置要求 GPU，但 torch.cuda.is_available() 为 False。"
                    "请检查 CUDA 版 torch 是否装对，或把 model.require_gpu 设为 false。"
                )
        return device

    def _preflight_vram(self) -> None:
        """加载前检查剩余显存，不足直接拒绝，避免 OOM 把整机拖死。"""
        if not self.config.model.require_gpu:
            return
        need = self.config.model.min_free_vram_mib
        info = query_free_vram_mib()
        if info is None:
            self.logger.warning(
                "vram.check_unavailable",
                "拿不到 nvidia-smi 显存信息，跳过预检",
            )
            return
        free, total, name = info
        if free < need:
            raise ModelLoadError(
                f"显存不足：需要至少 {need} MiB，当前仅 {free} MiB 可用 "
                f"（{name}，共 {total} MiB）。请释放显存后重试。"
            )
        self.logger.debug(
            "vram.ok",
            f"显存预检通过：{free} MiB 可用",
            extra={"free_mib": free, "total_mib": total, "gpu": name},
        )

    def _capture_capabilities(self) -> None:
        caps = self._backend.capabilities(self._model)
        self._caps = caps
        self._speakers = [str(s).lower() for s in caps.speakers]
        self._languages = [str(v).lower() for v in caps.languages]
        self._runtime_device = self._backend.runtime_device(
            self._model, self.config.model.device
        )

    def _warmup(self) -> None:
        try:
            self.synthesize(
                self._backend.warmup_text(self.config.generation.language),
                language=self.config.generation.language,
            )
        except SynthesisError as exc:
            # 预热失败不致命，但要让宿主看见
            self.logger.warning("model.warmup_failed", f"预热失败（不影响后续使用）: {exc}")

    def _maybe_release_after_oom(self, exc: Exception) -> None:
        message = str(exc).lower()
        if "out of memory" not in message:
            return
        self.logger.error("synthesis.oom", "生成时显存不足，已清空 CUDA 缓存")
        if self._torch is not None and self._torch.cuda.is_available():
            try:
                self._torch.cuda.empty_cache()
            except Exception:  # noqa: BLE001
                pass

    # ------------------------------------------------------------ 状态
    def status(self) -> dict[str, Any]:
        torch = self._torch
        vram: dict[str, Any] = {}
        if torch is not None and torch.cuda.is_available():
            try:
                vram = {
                    "vram_allocated_mib": round(torch.cuda.memory_allocated() / 2**20),
                    "vram_reserved_mib": round(torch.cuda.memory_reserved() / 2**20),
                }
                if self._model is not None:
                    vram["vram_peak_mib"] = round(torch.cuda.max_memory_allocated() / 2**20)
            except Exception:  # noqa: BLE001
                vram = {}
        return {
            "loaded": self.is_loaded,
            "backend": self._backend.name,
            "backend_label": self._backend.label,
            "model_dir": str(self.model_dir()),
            "device": self.config.model.device,
            "runtime_device": self._runtime_device,
            "dtype": self.config.model.dtype,
            "attn_implementation": self.config.model.attn_implementation,
            "load_seconds": round(self._load_seconds, 2) if self._load_seconds else None,
            "speakers": self.speakers,
            "languages": self.languages,
            "native_batch": self._caps.native_batch,
            "sample_rate": self._caps.sample_rate,
            "backend_options": self._backend.describe_extra(),
            **vram,
        }
