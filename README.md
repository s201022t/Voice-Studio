# Voice Studio

本人の声を学習し、日本語・英語の文章を読み上げるWindows向けアプリ。音声の処理はすべてPC内で行い、録音や学習結果を外部へ送らない。

録音、学習、放置中の自動改善、聞き比べ、読み上げを画面から行える。モデルの選定根拠は [docs/V1_FEASIBILITY.md](docs/V1_FEASIBILITY.md) と [docs/PROSODY.md](docs/PROSODY.md)、確認済みの範囲は [TEST_RESULTS.md](TEST_RESULTS.md)。

## 必要なもの
- Windows 10/11、Python 3.12、Node.js 22.12以上、Git
- NVIDIA GPU（VRAM 4GB以上。GTX 970で動作確認）
- 空き容量 30GB以上を推奨（依存関係、モデル、キャッシュを含む）

## セットアップ
```powershell
powershell -ExecutionPolicy Bypass -File setup.ps1
```
モデル取得時だけネットに接続する。取得物はリビジョンを固定し、主要な重みはSHA-256で照合する。

## 使い方
1. `Voice Studio.cmd` をダブルクリックすると、ブラウザに画面が開く。黒いウィンドウは使い終わるまで閉じない。
2. 「声の学習」で文を読んで録音し、試聴して採用する。日本語12分以上が目安。
3. 「学習を開始」を押す。停止しても、PCを切っても、続きから再開できる。学習のあと、声の組み合わせと設定を自動で比べ、声質と読みの正しさを保ったまま、抑揚が本人の録音に最も近い声を選ぶ（上限は30分、2時間、6時間から選ぶ）。終わったら「聞き比べ」で、どちらが自然かを自分の耳で選ぶ。
4. 「読み上げ」に日本語か英語の文章を入れて生成する。WAVで保存できる。うまく読めなかった文は自動で作り直す。

画面はこのPCの中（127.0.0.1）だけで動き、他の機器やサイトからは開けない。

## 個人データ
録音、学習結果、生成音声は `local_data/` に保存し、Gitの管理対象にしない。コミット前に `python scripts/check_privacy.py` で確認できる。録音の手順は [docs/RECORDING.md](docs/RECORDING.md)。
