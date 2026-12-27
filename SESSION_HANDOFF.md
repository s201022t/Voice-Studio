# Handoff（2026-12-27）
## 状態
V1の検証がほぼ完了。GTX 970でGPT-SoVITS v2ProPlusの日英生成と重み更新が実際に動く。詳細は docs/V1_FEASIBILITY.md。

## 構成
- `backend/voice_studio/gsv_runtime.py` 生成。`training.py` 特徴抽出と重み更新。`metrics.py` 自動評価。`lang_segmenter.py` 日英の分割（上流の言語判定は実行時に通信するため置き換え）。
- `scripts/v1/` 検証用スクリプト。`scripts/models.json` 取得物の固定リビジョンとハッシュ。
- `third_party/`、`models/`、`local_data/`、`.cache/` はGit管理外。

## 注意
- pipのキャッシュとTEMPは必ず作業フォルダ内（`.cache`）に置く。システムドライブの空きが少ない。
- numpyは2未満、torchは2.7.1+cu126に固定。依存を足すときは `-c requirements/constraints.txt` を付ける。
- モデルの読み込みに約1～2分かかるので、V2では常駐ワーカーにする。
- 生成、学習、音声認識を同時に動かさない（RAM 8GB、VRAM 4GB）。
- PowerShell 5.1用の日本語入り.ps1はBOM付きUTF-8で保存する。

## 次
V2: 録音・データ管理・学習・日英生成・再生を画面からつなぐ。学習側に途中保存と再開、中止を入れる。
本人の録音がないため、本人の声の品質評価はBLOCKED。
