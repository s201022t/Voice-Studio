# Handoff（2026-12-29）
## 状態
開発計画はV6～V10（DEVELOPMENT_V6_V10.md）。V6の高速化とV7の数字の読みまで動き、残りは TASKS.md の未完了の項目。以下はV5時点の記録。

V5まで動く。本人はV4を「声は似てきたが、抑揚が機械的」と評価し、不合格とした。V5は読み方と抑揚をIrodori-TTS（本人の録音で追加学習）、声質をGPT-SoVITSのSoVITS（同）が受け持つ。本人の録音で学習した声をアプリに入れてあり、聞き比べの相手はV4の声。本人の回答待ちで、済むまで品質合格としない。

## 構成
- `Voice Studio.cmd` → `start.ps1` → `python -m voice_studio.server`（127.0.0.1:8765）。画面は `frontend/`（React、`npm run build` で `dist/`）。
- `store.py` SQLite（clips / jobs / profiles）。`recording.py` 切り詰め、検査、ハム音の除去。`manager.py` 生成と学習の排他、停止、再開、聞き比べ。
- `worker_train.py` 学習の1段ごとに1プロセス（check→features→gpt→sovits→reader→optimize）。段の結果は `local_data/jobs/<id>/<段>.json`、途中状態は `<段>.resume`。
- `irodori.py` 読み方の生成。`irodori_training.py` その追加学習（LoRA）。`prosody.py` 高さ、間、速さの分析と抑揚の近さ。`naturalness.py` UTMOS（大きく崩れた候補を落とすだけ）。設計と根拠は docs/PROSODY.md。
- `optimize.py` 自動改善。読み方×重みの組み合わせ×参照音声×推論設定を検証文で比べ、上位を3つの乱数で測り直す。測定は1件ずつ `optimize.state.json` に残る。
- `worker_synth.py` 生成用の常駐プロセス。言語ごとに使う重みを切り替える。
- `voicer.py` 声質の変換だけを行う軽い版。通常の生成はこれと `irodori.py` だけで動き、GPTなどは読み込まない（`Synthesizer(reading=True)`）。
- `numerals.py` 数字や記号を言葉に直す。`reading.py` が呼ぶ。生成、音素、検査のすべてで直した後の文を使う。
- `scripts/bench_speed.py` 待ち時間の計測。`scripts/test_numbers.py` 数字の読みの単体テスト。
- `local_data/cache/` 手本の録音の特徴の控え。消しても作り直される。
- `gsv_runtime.py` 1文ずつ生成し、`speech_check.py` で声が出ているかを調べ、だめなら種を変えて作り直す。
- `training.py` 特徴抽出と重み更新。`metrics.py` 自動評価。`lang_segmenter.py` 日英の分割。
- `scripts/test_logic.py` 論理テスト（モデル不要）。`scripts/test_speech.py` 新しい文での読み違いと途切れの測定。`scripts/test_resume.py` 停止と再開の実モデルテスト。
- `third_party/`、`models/`、`local_data/`、`.cache/` はGit管理外。

## 注意
- 開発中の確認は、本人がアプリを使っていないときに行う。`VOICE_STUDIO_DATA` と `VOICE_STUDIO_PORT` で保存先とポートを分け、本人のデータ（`local_data/`）と混ぜない。
- `local_data/backup-v5/` にV5の声とDBの控えがある。
- `local_data/studio.before-v3.sqlite3` はV3、`studio.before-v5.sqlite3` はV5の声を入れる前の控え。以前の声も `profiles` に残っている。
- pipの保存済みファイルに1ビットの破損が見つかった。原因は未特定で、メモリの不調の可能性がある。録音の控えを別のディスクに取ることを本人に勧める。
- pipのキャッシュとTEMPは必ず作業フォルダ内（`.cache`）に置く。システムドライブの空きが少ない。
- numpyは2未満、torchは2.7.1+cu126に固定。依存を足すときは `-c requirements/constraints.txt` を付ける。
- モデルの準備は、PC起動直後で約75秒、その後は約55秒。段階ごとの時間は `local_data/synth.log` の `[準備]` に出る。
- このPCのレジストリでは `.js` が `text/plain` になっている。サーバー側で種別を固定している。
- 生成、学習、音声認識を同時に動かさない（RAM 8GB、VRAM 4GB）。
- PowerShell 5.1用の日本語入り.ps1はBOM付きUTF-8で保存する。

## 次
本人の聞き比べの結果を docs/QUALITY_REVIEW.md に記録し、足りなければ原因の文を聞き取って改善する。英語は録音が20文しかないので、録音を足す効果が最も大きいと見込む（未確認）。
漢字の読みは辞書しだいで外れる（例:「表に出る」が「ひょうにでる」、「辛いカレー」が「つらい」）。かなで書けば直る。よく出るものは `reading.py` に足す。
