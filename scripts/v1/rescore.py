"""保存済みのASR結果から誤り率だけを計算し直し、平均を表示する。"""
import json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend")); sys.stdout.reconfigure(encoding="utf-8")
from voice_studio.metrics import error_rate
for tag in sys.argv[1:]:
    p = ROOT / "local_data/probe/out" / tag / "infer.json"
    d = json.loads(p.read_text(encoding="utf-8"))
    for r in d["rows"]:
        r["error"] = round(error_rate(r["text"], r["asr"], r["lang"]), 4)
    for lang in ("ja", "en"):
        rows = [r for r in d["rows"] if r["lang"] == lang]
        d[f"{lang}_mean"] = {k: round(sum(r[k] for r in rows) / len(rows), 4) for k in ("error", "speaker_sim")}
        d[f"{lang}_mean"]["rtf_warm"] = round(sum(r["rtf"] for r in rows[1:]) / max(1, len(rows) - 1), 2)
        print(tag, lang, d[f"{lang}_mean"], [(r["error"], r["asr"]) for r in rows if r["error"]])
    p.write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8")
