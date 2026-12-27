"""生成済みWAVを、ローカルASRの誤り率と独立話者埋め込みの類似度で評価する。
使い方: python scripts/v1/probe_eval.py --real DIR TAG [TAG ...]   (DIR=学習に使っていない元音声)
"""
import argparse, json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))
sys.stdout.reconfigure(encoding="utf-8")
ap = argparse.ArgumentParser()
ap.add_argument("--real", nargs="+", required=True, help="比較対象の元音声WAV")
ap.add_argument("--device", default="cpu")
ap.add_argument("tags", nargs="+")
a = ap.parse_args()

import numpy as np
from voice_studio.metrics import Recognizer, SpeakerSimilarity, error_rate

spk = SpeakerSimilarity()
real = [spk.embed(p) for p in a.real]
center = np.mean(real, axis=0); center /= np.linalg.norm(center)
print("元音声どうしの類似度（上限の目安）:", round(float(np.mean([r @ center for r in real])), 3))
asr = Recognizer(a.device)
for tag in a.tags:
    path = ROOT / "local_data/probe/out" / tag / "infer.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    for row in data["rows"]:
        wav = path.parent / row["file"]
        row["asr"] = asr.transcribe(wav, row["lang"])
        row["error"] = round(error_rate(row["text"], row["asr"], row["lang"]), 4)
        row["speaker_sim"] = round(float(spk.embed(wav) @ center), 4)
        print(tag, row["file"], "err", row["error"], "sim", row["speaker_sim"], "|", row["asr"], flush=True)
    for lang in ("ja", "en"):
        rows = [r for r in data["rows"] if r["lang"] == lang]
        if rows:
            data[f"{lang}_mean"] = {k: round(float(np.mean([r[k] for r in rows])), 4) for k in ("error", "speaker_sim", "rtf")}
            print("==", tag, lang, data[f"{lang}_mean"])
    path.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
