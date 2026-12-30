"""上游宿主视角的对接一致性验证（纯标准库，跨进程）。

模拟上游主服务（Assist harness）的接入方式——subprocess + stdout 解析 +
退出码映射，**不 import tts_service**，主路径零依赖。覆盖四类契约：

[A] say 一次性合成：exit 0 / stdout 是存在的 wav 绝对路径 / RIFF 头 / stderr 有 [tts:] 观测行
[B] status 状态查询：exit 0 / stdout 是合法 JSON / 含 ready/backend/sample_rate
[C] play 回放：存在的 wav exit 0；不存在的文件 exit 1（错误契约）
[D] 配置错误：--config 指向不存在的文件 → exit 2（配置错误契约）
[E] 交互协议（默认开，--skip-interactive 跳过）："服务已就绪" 握手 → 文本行 → "→ path" → :q exit 0

    .venv\\Scripts\\python.exe tools\\verify_host_integration.py
    # 宿主侧参数：
    #   --python <解释器路径>   服务解释器（默认 voice-output/.venv）
    #   --config <服务配置>     默认 config/service-kokoro.json（加载快）
    #   --skip-interactive      跳过 [E]（省一次模型加载）

预计 1.5~3 分钟：say / status / interactive 各做一次模型加载
（kokoro 冷加载实测 ~38s，热加载显著更快），合成走 kokoro RTF≈0.06 很快。
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent

PASS: list[str] = []
FAIL: list[str] = []


def check(name: str, condition: bool, detail: str = "") -> None:
    (PASS if condition else FAIL).append(name)
    print(f"  {'PASS' if condition else 'FAIL'}  {name}{('  <- ' + detail) if detail and not condition else ''}")


def run_service(py: str, args: list[str], timeout: float = 120.0, cwd: Path = ROOT,
                interactive: bool = False):
    """以宿主的方式调服务：显式 utf-8 解码（README §9.12：管道默认 cp936 会乱码）。"""
    cmd = [py, "-m", "tts_service.cli", *args]
    if not interactive:
        return subprocess.run(
            cmd, cwd=str(cwd), capture_output=True,
            text=True, encoding="utf-8", errors="replace", timeout=timeout,
        )
    # 交互协议：后台线程持续读 stdout（"tts> " 提示符无换行，主线程 readline 会卡死）
    proc = subprocess.Popen(
        cmd, cwd=str(cwd), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL, text=True, encoding="utf-8", errors="replace",
    )
    buf: list[str] = []

    def reader() -> None:
        for line in iter(proc.stdout.readline, ""):  # type: ignore[union-attr]
            buf.append(line)

    threading.Thread(target=reader, daemon=True).start()
    proc._out_buf = buf  # type: ignore[attr-defined]
    return proc


def test_say(py: str, config: Path, out_dir: Path) -> Path | None:
    print("\n[A] say 一次性合成")
    out_wav = out_dir / "host_it.wav"
    t0 = time.monotonic()
    try:
        proc = run_service(py, ["--config", str(config), "say", "宿主对接一致性验证，这句由上游主服务发起。", "-o", str(out_wav)], timeout=180.0)
    except subprocess.TimeoutExpired:
        check("say 在 180s 内完成", False)
        return None
    elapsed = time.monotonic() - t0
    check("退出码 0", proc.returncode == 0, f"rc={proc.returncode} stderr 末行={proc.stderr.strip().splitlines()[-1:]}")
    last_line = proc.stdout.strip().splitlines()[-1] if proc.stdout.strip() else ""
    check("stdout 末行是绝对 wav 路径", last_line.lower().endswith(".wav") and Path(last_line).is_absolute(), repr(last_line))
    path = Path(last_line) if last_line else None
    check("产物存在且 >44 字节", path is not None and path.is_file() and path.stat().st_size > 44)
    if path is not None and path.is_file():
        check("RIFF/WAVE 头正确", path.read_bytes()[:4] == b"RIFF" and path.read_bytes()[8:12] == b"WAVE")
    check("stderr 含 [tts:] 观测行（服务日志契约）", "[tts:" in (proc.stderr or ""))
    check("stdout 无污染（只有路径，无提示语）", proc.stdout.strip().count("\n") == 0, repr(proc.stdout.strip()[:80]))
    print(f"    耗时 {elapsed:.1f}s（含模型加载，宿主超时建议 ≥180s）")
    return path


def test_status(py: str, config: Path) -> None:
    print("\n[B] status 状态查询")
    try:
        proc = run_service(py, ["--config", str(config), "status"], timeout=120.0)
    except subprocess.TimeoutExpired:
        check("status 在 120s 内完成", False)
        return
    check("退出码 0", proc.returncode == 0, f"rc={proc.returncode}")
    try:
        data = json.loads(proc.stdout)
        check("stdout 是合法 JSON", True)
    except json.JSONDecodeError as exc:
        check("stdout 是合法 JSON", False, str(exc))
        return
    check("含 ready/backend/sample_rate 契约字段", all(k in data for k in ("ready", "backend", "sample_rate")))
    check("backend 与配置一致（kokoro）", data.get("backend") == "kokoro", str(data.get("backend")))


def test_play(py: str, wav: Path | None) -> None:
    print("\n[C] play 回放（会真实出声 1~2s）")
    if wav is None:
        print("  SKIP（[A] 未产出 wav）")
        return
    proc = run_service(py, ["play", str(wav)], timeout=60.0)
    check("存在的 wav → 退出码 0", proc.returncode == 0, f"rc={proc.returncode}")
    proc2 = run_service(py, ["play", str(ROOT / "outputs" / "不存在的文件.wav")], timeout=30.0)
    check("不存在的文件 → 退出码 1", proc2.returncode == 1, f"rc={proc2.returncode}")
    check("错误信息进 stderr", "播放失败" in (proc2.stderr or ""))


def test_config_error(py: str) -> None:
    print("\n[D] 配置错误契约")
    proc = run_service(py, ["--config", "config/definitely-missing.json", "status"], timeout=60.0)
    check("退出码 2（配置错误）", proc.returncode == 2, f"rc={proc.returncode}")
    check("stderr 含 [配置错误]", "配置错误" in (proc.stderr or ""))


def test_interactive(py: str, config: Path) -> None:
    print("\n[E] 交互协议（模型加载一次，反复合成）")
    import time as _t

    proc = run_service(py, ["--config", str(config), "interactive"], interactive=True)
    buf: list[str] = proc._out_buf  # type: ignore[attr-defined]
    try:
        # 握手：等「服务已就绪」行
        joined = ""
        deadline = _t.monotonic() + 180.0
        while _t.monotonic() < deadline and proc.poll() is None:
            joined = "".join(buf)
            if "服务已就绪" in joined:
                break
            time.sleep(0.2)
        check("握手行「服务已就绪」可达", "服务已就绪" in joined)
        if "服务已就绪" not in joined:
            proc.kill()
            return
        # 发合成请求 → 等「→ path」回执
        proc.stdin.write("宿主交互协议验证。\n")  # type: ignore[union-attr]
        proc.stdin.flush()  # type: ignore[union-attr]
        reply_start = len("".join(buf))
        deadline = _t.monotonic() + 120.0
        while _t.monotonic() < deadline and proc.poll() is None:
            if "→" in "".join(buf)[reply_start:] and ".wav" in "".join(buf)[reply_start:]:
                break
            time.sleep(0.2)
        reply = "".join(buf)[reply_start:]
        check("收到「→ path」回执", "→" in reply and ".wav" in reply, repr(reply[:120]))
        proc.stdin.write(":q\n")  # type: ignore[union-attr]
        proc.stdin.flush()  # type: ignore[union-attr]
        rc = proc.wait(timeout=30)
        check(":q 退出码 0", rc == 0, f"rc={rc}")
    finally:
        if proc.poll() is None:
            proc.kill()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--python", default=str(ROOT / ".venv" / "Scripts" / "python.exe"))
    ap.add_argument("--config", default=str(ROOT / "config" / "service-kokoro.json"))
    # 宿主要点：-o 必须指向宿主**自己可写**的目录；沙箱/受限环境里系统临时子目录不可写
    ap.add_argument("--out-dir", default=str(ROOT / "cache" / "host_it"))
    ap.add_argument("--skip-interactive", action="store_true")
    args = ap.parse_args()

    print("=" * 72)
    print("上游宿主视角的对接一致性验证（stdlib-only，不 import tts_service）")
    print(f"服务解释器 = {args.python}")
    print(f"服务配置   = {args.config}")
    print("=" * 72)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    wav = test_say(args.python, Path(args.config), out_dir)
    test_status(args.python, Path(args.config))
    test_play(args.python, wav)
    test_config_error(args.python)
    if not args.skip_interactive:
        test_interactive(args.python, Path(args.config))

    print("\n" + "=" * 72)
    print(f"通过 {len(PASS)} 项，失败 {len(FAIL)} 项")
    if FAIL:
        print("失败项:")
        for name in FAIL:
            print(f"  - {name}")
    print("=" * 72)
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
