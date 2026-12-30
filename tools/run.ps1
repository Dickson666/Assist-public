# tools\run.ps1
$ErrorActionPreference = 'Stop'

# ---- 编码对齐：控制台代码页 + .NET 写控制台编码 + 子进程输出编码 ----
try { & chcp.com 65001 > $null } catch { }
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
[Console]::InputEncoding  = [System.Text.Encoding]::UTF8
$OutputEncoding           = [System.Text.Encoding]::UTF8

# Python 子进程：强制 UTF-8 输出，避免 uvicorn 日志乱码
$env:PYTHONIOENCODING = 'utf-8'
$env:PYTHONUTF8       = '1'
# Node 默认 UTF-8 输出，控制台已是 65001，无需额外设置

# ROOT = 本脚本所在目录（tools）的上一级，等价原 bash 的 "$(dirname ...)/.."
$ROOT_DIR = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $ROOT_DIR

# 端口：支持 GUI_BACKEND_PORT / GUI_FRONTEND_PORT 覆盖
$BACKEND_PORT  = if ($env:GUI_BACKEND_PORT)  { $env:GUI_BACKEND_PORT }  else { '8877' }
$FRONTEND_PORT = if ($env:GUI_FRONTEND_PORT) { $env:GUI_FRONTEND_PORT } else { '5173' }

$backendProc  = $null
$frontendProc = $null

function Stop-ProcessTree {
    param([int]$ProcessId)
    if ($ProcessId -gt 0) {
        & taskkill.exe /PID $ProcessId /T /F *> $null
    }
}

try {
    # ---------- 启动后端 ----------
    Write-Host "Starting backend: http://127.0.0.1:$BACKEND_PORT"
    $env:PYTHONPATH = $ROOT_DIR
    $pythonExe = Join-Path $ROOT_DIR '.venv\Scripts\python.exe'
    if (-not (Test-Path -LiteralPath $pythonExe)) {
        throw "Cannot find Python: $pythonExe"
    }
    $backendProc = Start-Process -FilePath $pythonExe `
        -ArgumentList @(
            '-m','uvicorn','webapp.backend.app.main:app',
            '--host','127.0.0.1','--port',$BACKEND_PORT
        ) `
        -WorkingDirectory $ROOT_DIR -NoNewWindow -PassThru

    # ---------- 启动前端 ----------
    Write-Host "Starting frontend: http://127.0.0.1:$FRONTEND_PORT"
    $env:VITE_API_URL = "http://127.0.0.1:$BACKEND_PORT"
    $env:VITE_WS_URL  = "ws://127.0.0.1:$BACKEND_PORT/ws/chat"
    $frontendDir = Join-Path $ROOT_DIR 'webapp\frontend'
    if (-not (Test-Path -LiteralPath $frontendDir)) {
        throw "Cannot find frontend directory: $frontendDir"
    }
    # 用 cmd /c 包一层：Start-Process 拿到的就是 cmd 的 PID，
    # 结束时 taskkill /T 能连带杀掉 npm.cmd -> node 整棵子进程树。
    $frontendCmdLine = "/c npm run dev -- --host 127.0.0.1 --port $FRONTEND_PORT --strictPort"
    $frontendProc = Start-Process -FilePath 'cmd.exe' `
        -ArgumentList $frontendCmdLine `
        -WorkingDirectory $frontendDir -NoNewWindow -PassThru

    # ---------- 等待两个进程都退出（等价 bash wait）----------
    while ($true) {
        $bAlive = $backendProc  -and (-not $backendProc.HasExited)
        $fAlive = $frontendProc -and (-not $frontendProc.HasExited)
        if (-not $bAlive -and -not $fAlive) { break }
        Start-Sleep -Milliseconds 500
    }
}
finally {
    # ---------- 清理（等价 trap cleanup）----------
    if ($backendProc)  { Stop-ProcessTree -ProcessId $backendProc.Id }
    if ($frontendProc) { Stop-ProcessTree -ProcessId $frontendProc.Id }
}