@echo off
rem ============================================================
rem  tts.bat - TTS service CLI entry (backend: qwen3 | kokoro)
rem
rem  usage:
rem    tts.bat [--config config/service-kokoro.json]   interactive session (default)
rem    tts.bat say "text" -o out.wav  one-shot generate then exit
rem    tts.bat play out.wav           play local wav (no model load; multiple ok)
rem    tts.bat status                 print env/config status
rem    tts.bat devices                list speakers and languages
rem ============================================================
setlocal
chcp 65001 >nul

set "OUT_DIR=%~dp0."
set "PY=%OUT_DIR%\\.venv\\Scripts\\python.exe"
if not exist "%PY%" (
    echo [tts] venv python not found: %PY%
    echo [tts] run the README.md setup steps first
    exit /b 1
)

set "TMP=%OUT_DIR%\\cache\\tmp"
set "TEMP=%OUT_DIR%\\cache\\tmp"
set "MODELSCOPE_HOME=%OUT_DIR%\\models\\.ms_home"
set "MODELSCOPE_CACHE=%OUT_DIR%\\models\\.ms_home"
set "HF_HOME=%OUT_DIR%\\cache\\hf"
set "HF_HUB_OFFLINE=1"
set "PYTHONIOENCODING=utf-8"
if not exist "%TMP%" mkdir "%TMP%"

pushd "%OUT_DIR%"
"%PY%" -m tts_service.cli %*
set "RC=%ERRORLEVEL%"
popd
endlocal & exit /b %RC%
