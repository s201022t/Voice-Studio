# Test results
実機・実モデル・本人評価を区別して記録する。

## 2026-12-27 V1（実機 GTX 970、実モデル、参照音声はWindows標準の合成音声）
| 項目 | 結果 | 再現コマンド（引数は各スクリプト冒頭を参照） |
|---|---|---|
| CUDA動作（torch 2.7.1+cu126） | PASS | `python -c "import torch; print(torch.cuda.is_available())"` |
| GPT-SoVITS v2ProPlus 日英8文の生成 | PASS | `scripts/v1/probe_infer.py` |
| 特徴抽出（24文、90秒） | PASS | `scripts/v1/probe_train.py --stage features` |
| GPT重み更新 30ステップ | PASS | `scripts/v1/probe_train.py --stage gpt --steps 30` |
| SoVITS重み更新 100ステップ（バッチ1） | PASS | `scripts/v1/probe_train.py --stage sovits --steps 100` |
| 更新した重みでの日英8文の生成 | PASS | `scripts/v1/probe_infer.py --s1 ... --s2 ...` |
| 学習前後の自動評価 | PASS（類似度は日英とも上昇、誤り率は変化なし） | `scripts/v1/probe_eval.py` |
| Qwen3-TTS 0.6B 日英8文の生成 | 一部FAIL（日本語1文が破綻） | `scripts/v1/probe_qwen.py` |
| `setup.ps1` の新規環境での実行 | 未実施（構文確認のみ） | |
| 外部通信なしの確認 | 未実施（モデルのオフライン指定のみ。通信の監視はしていない） | |
| 本人の声での生成・学習 | BLOCKED（本人の録音待ち） | |
| 本人によるA/B試聴 | BLOCKED（同上） | |

数値は docs/V1_FEASIBILITY.md。人による試聴はまだ誰も行っていない。音声と測定の元データは `local_data/probe/` にあり、コミットしない。
