@echo off
rem ============================================================
rem  run_tts.bat - run the local Qwen3-TTS deployment test
rem
rem  usage: run_tts.bat [--text "..."] [--speaker vivian] [--language Chinese]
rem                     [--instruct "..."] [--dtype bfloat16]
rem ============================================================
setlocal
chcp 65001 >nul

set "OUT_DIR=%~dp0."
set "PY=%OUT_DIR%\\.venv\\Scripts\\python.exe"
if not exist "%PY%" (
    echo [tts] venv python not found: %PY%
    exit /b 1
)

set "TMP=%OUT_DIR%\\cache\\tmp"
set "TEMP=%OUT_DIR%\\cache\\tmp"
set "MODELSCOPE_HOME=%OUT_DIR%\\models\\.ms_home"
set "MODELSCOPE_CACHE=%OUT_DIR%\\models\\.ms_home"
set "HF_HOME=%OUT_DIR%\\cache\\hf"
set "PYTHONIOENCODING=utf-8"
if not exist "%TMP%" mkdir "%TMP%"

pushd "%OUT_DIR%"
"%PY%" "tools\\test_qwen3_tts.py" %*
set "RC=%ERRORLEVEL%"
popd
endlocal & exit /b %RC%
