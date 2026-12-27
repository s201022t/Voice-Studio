# Handoff（2026-12-28）
## 状態
V3とV4の修正が動く。本人の録音196件で学習し、自動改善で選んだ声をアプリに入れてある（GPTは学習前、SoVITSは学習後）。本人の聞き比べの回答待ち。回答が済むまで品質合格としない。

## 構成
- `Voice Studio.cmd` → `start.ps1` → `python -m voice_studio.server`（127.0.0.1:8765）。画面は `frontend/`（React、`npm run build` で `dist/`）。
- `store.py` SQLite（clips / jobs / profiles）。`recording.py` 切り詰め、検査、ハム音の除去。`manager.py` 生成と学習の排他、停止、再開、聞き比べ。
- `worker_train.py` 学習の1段ごとに1プロセス（check→features→gpt→sovits→optimize）。段の結果は `local_data/jobs/<id>/<段>.json`、途中状態は `<段>.resume`。
- `optimize.py` 自動改善。重みの組み合わせ×参照音声×推論設定を検証文で比べる。測定は1件ずつ `optimize.state.json` に残る。
- `worker_synth.py` 生成用の常駐プロセス。言語ごとに使う重みを切り替える。
- `gsv_runtime.py` 1文ずつ生成し、`speech_check.py` で声が出ているかを調べ、だめなら種を変えて作り直す。
- `training.py` 特徴抽出と重み更新。`metrics.py` 自動評価。`lang_segmenter.py` 日英の分割。
- `scripts/test_logic.py` 論理テスト（モデル不要）。`scripts/test_speech.py` 新しい文での読み違いと途切れの測定。`scripts/test_resume.py` 停止と再開の実モデルテスト。
- `third_party/`、`models/`、`local_data/`、`.cache/` はGit管理外。

## 注意
- 開発中の確認は、本人がアプリを使っていないときに行う。`VOICE_STUDIO_DATA` と `VOICE_STUDIO_PORT` で保存先とポートを分け、本人のデータ（`local_data/`）と混ぜない。
- `local_data/studio.before-v3.sqlite3` はV3の声を入れる前の控え。以前の声も `profiles` に残っている。
- pipの保存済みファイルに1ビットの破損が見つかった。原因は未特定で、メモリの不調の可能性がある。録音の控えを別のディスクに取ることを本人に勧める。
- pipのキャッシュとTEMPは必ず作業フォルダ内（`.cache`）に置く。システムドライブの空きが少ない。
- numpyは2未満、torchは2.7.1+cu126に固定。依存を足すときは `-c requirements/constraints.txt` を付ける。
- モデルの読み込みに1～5分かかる（HDDのため、初回が遅い）。
- このPCのレジストリでは `.js` が `text/plain` になっている。サーバー側で種別を固定している。
- 生成、学習、音声認識を同時に動かさない（RAM 8GB、VRAM 4GB）。
- PowerShell 5.1用の日本語入り.ps1はBOM付きUTF-8で保存する。

## 次
本人の聞き比べの結果を見て、必要なら声を切り替えるか、録音を足して学習し直す。
漢字の読みは辞書しだいで外れる（例:「表に出る」が「ひょうにでる」、「辛いカレー」が「つらい」）。かなで書けば直る。よく出るものは `reading.py` に足す。
