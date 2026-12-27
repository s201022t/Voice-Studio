# Handoff（2026-12-27）
## 状態
V2の画面とローカルサーバーが動く。録音から学習、日英の読み上げまで、合成音声を仮の話者にして画面から通した。本人の録音はまだない。

## 構成
- `Voice Studio.cmd` → `start.ps1` → `python -m voice_studio.server`（127.0.0.1:8765）。画面は `frontend/`（React、`npm run build` で `dist/`）。
- `store.py` SQLite（clips / jobs / profiles）。`recording.py` 切り詰めと検査。`manager.py` 生成と学習の排他、停止、再開。
- `worker_train.py` 学習の1段ごとに1プロセス。段の結果は `local_data/jobs/<id>/<段>.json`、途中状態は `<段>.resume`。
- `worker_synth.py` 生成用の常駐プロセス。言語ごとに使う重みを切り替える。
- `gsv_runtime.py` 生成。`training.py` 特徴抽出と重み更新。`metrics.py` 自動評価。`lang_segmenter.py` 日英の分割。
- `scripts/v1/` V1の検証用。`scripts/test_resume.py` 停止と再開の実モデルテスト。`scripts/models.json` 取得物の固定リビジョンとハッシュ。
- `third_party/`、`models/`、`local_data/`、`.cache/` はGit管理外。

## 注意
- pipのキャッシュとTEMPは必ず作業フォルダ内（`.cache`）に置く。システムドライブの空きが少ない。
- numpyは2未満、torchは2.7.1+cu126に固定。依存を足すときは `-c requirements/constraints.txt` を付ける。
- モデルの読み込みに約1～2分かかる。読み上げ画面を開いた時点で準備を始める。
- 検証では環境変数 `VOICE_STUDIO_DATA` で保存先を分け、本人のデータ（`local_data/`）と混ぜない。
- このPCのレジストリでは `.js` が `text/plain` になっている。サーバー側で種別を固定している。
- 生成、学習、音声認識を同時に動かさない（RAM 8GB、VRAM 4GB）。
- PowerShell 5.1用の日本語入り.ps1はBOM付きUTF-8で保存する。

## 次
V3: 放置中の自動改善、一致確認の高速化、A/B試聴。
本人の録音がないため、本人の声の品質評価はBLOCKED。本人はまず日本語を約15分録音する（docs/RECORDING.md）。
