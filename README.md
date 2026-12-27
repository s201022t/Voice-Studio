# Voice Studio

本人の声を学習し、日本語・英語の文章を読み上げるWindows向けアプリ。音声の処理はすべてPC内で行い、録音や学習結果を外部へ送らない。

現在はV1（実機とモデルの検証）まで。画面のあるアプリはV2で作る。検証結果は [docs/V1_FEASIBILITY.md](docs/V1_FEASIBILITY.md)。

## 必要なもの
- Windows 10/11、Python 3.12、Git
- NVIDIA GPU（VRAM 4GB以上。GTX 970で動作確認）
- 空き容量 20GB以上を推奨（依存関係、モデル、キャッシュを含む）

## セットアップ
```powershell
powershell -ExecutionPolicy Bypass -File setup.ps1
```
モデル取得時だけネットに接続する。取得物はリビジョンを固定し、主要な重みはSHA-256で照合する。

## 個人データ
録音、学習結果、生成音声は `local_data/` に保存し、Gitの管理対象にしない。コミット前に `python scripts/check_privacy.py` で確認できる。録音の手順は [docs/RECORDING.md](docs/RECORDING.md)。
