"""実モデルで日英の文を生成し、速度・メモリ・信号指標を記録する。
使い方: .venv/Scripts/python scripts/v1/probe_infer.py --ref WAV --ref-text TEXT --tag base [--device cpu] [--s1 X --s2 Y]
"""
import argparse, json, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))
sys.stdout.reconfigure(encoding="utf-8")

ap = argparse.ArgumentParser()
ap.add_argument("--ref", required=True)
ap.add_argument("--ref-text", required=True)
ap.add_argument("--ref-lang", default="ja")
ap.add_argument("--tag", required=True)
ap.add_argument("--device", default="cuda")
ap.add_argument("--full", action="store_true", help="半精度を使わない")
ap.add_argument("--s1"); ap.add_argument("--s2")
ap.add_argument("--limit", type=int, default=99)
a = ap.parse_args()
ref = Path(a.ref).resolve()
opt = {k: Path(v).resolve() for k, v in (("s1", a.s1), ("s2", a.s2)) if v}

import psutil, soundfile as sf, torch
from voice_studio.gsv_runtime import Synthesizer
from voice_studio.metrics import signal_stats

t = time.perf_counter()
synth = Synthesizer(a.device, half=not a.full, **opt)
load = time.perf_counter() - t
out = ROOT / "local_data" / "probe" / "out" / a.tag
out.mkdir(parents=True, exist_ok=True)
rows = []
for lang, lines in json.loads((ROOT / "scripts/v1/eval_sentences.json").read_text(encoding="utf-8")).items():
    for i, text in enumerate(lines[: a.limit]):
        rate, audio, sec = synth.synthesize(text, lang, ref, a.ref_text, a.ref_lang)
        name = f"{lang}_{i}.wav"
        sf.write(out / name, audio, rate)
        s = signal_stats(audio, rate)
        rows.append({"file": name, "lang": lang, "text": text, "rate": rate, "synth_sec": round(sec, 2),
                     "rtf": round(sec / max(s["seconds"], 0.01), 2), **s})
        print({k: v for k, v in rows[-1].items() if k != "text"}, flush=True)
mem = psutil.Process().memory_info()
summary = {"tag": a.tag, "device": a.device, "half": not a.full, "load_sec": round(load, 1),
           "peak_vram_mb": round(torch.cuda.max_memory_allocated() / 1e6) if a.device != "cpu" else 0,
           "peak_vram_reserved_mb": round(torch.cuda.max_memory_reserved() / 1e6) if a.device != "cpu" else 0,
           "peak_ram_mb": round(mem.peak_wset / 1e6), "peak_commit_mb": round(mem.peak_pagefile / 1e6), "rows": rows}
(out / "infer.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
print({k: v for k, v in summary.items() if k != "rows"})
