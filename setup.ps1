# Voice Studio セットアップ（Windows 10/11、Python 3.12、Node.js 22.12以上、NVIDIA GPU推奨）
# モデル取得時だけネットに接続する。キャッシュも含めてこのフォルダ内に置く。
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
$env:PYTHONUTF8 = "1"
$env:PIP_CACHE_DIR = Join-Path $PSScriptRoot ".cache\pip"
$env:TEMP = $env:TMP = Join-Path $PSScriptRoot ".cache\tmp"
New-Item -ItemType Directory -Force $env:PIP_CACHE_DIR, $env:TEMP | Out-Null

function Invoke-Checked([scriptblock]$Command, [string]$Label) {
    & $Command
    if ($LASTEXITCODE -ne 0) { throw "$Label に失敗しました（終了コード $LASTEXITCODE）" }
}

if (-not (Test-Path ".venv")) { Invoke-Checked { py -3.12 -m venv .venv } "仮想環境の作成" }
$python = ".venv\Scripts\python.exe"
Invoke-Checked { & $python -m pip install torch==2.7.1 torchaudio==2.7.1 --index-url https://download.pytorch.org/whl/cu126 } "PyTorchの導入"
& $python -m pip install --no-deps -r requirements\engine.lock.txt
if ($LASTEXITCODE -ne 0) {
    # 保存済みのダウンロードが壊れていると、ハッシュが合わず何度でも失敗する。取り直して一度だけやり直す。
    Write-Host "保存済みのファイルを使わずに、もう一度導入します。"
    Invoke-Checked { & $python -m pip install --no-cache-dir --no-deps -r requirements\engine.lock.txt } "依存関係の導入"
}
Invoke-Checked { & $python scripts\fetch_models.py } "モデルの取得"
$env:npm_config_cache = Join-Path $PSScriptRoot ".cache\npm"
Invoke-Checked { npm --prefix frontend ci --no-fund --no-audit } "画面の依存関係の導入"
Invoke-Checked { npm --prefix frontend run build } "画面のビルド"
Invoke-Checked { & $python -c "import torch; print('CUDA:', torch.cuda.is_available())" } "動作確認"
