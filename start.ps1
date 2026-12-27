# Voice Studioを起動し、既定のブラウザで画面を開く。このウィンドウを閉じると終了する。
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
$port = if ($env:VOICE_STUDIO_PORT) { $env:VOICE_STUDIO_PORT } else { "8765" }
$url = "http://127.0.0.1:$port/"
try { Invoke-WebRequest "$($url)api/state" -UseBasicParsing -TimeoutSec 2 | Out-Null; Start-Process $url; exit 0 } catch { }
if (-not (Test-Path ".venv\Scripts\python.exe") -or -not (Test-Path "frontend\dist\index.html")) { throw "先に setup.ps1 を実行してください。" }
$env:PYTHONUTF8 = "1"
$env:PYTHONPATH = Join-Path $PSScriptRoot "backend"
Write-Host "Voice Studioを起動しています。使用中はこのウィンドウを閉じないでください。"
$env:VOICE_STUDIO_OPEN = "1"
& ".venv\Scripts\python.exe" -m voice_studio.server
