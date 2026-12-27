"""比較用: Qwen3-TTS 0.6B Base（Apache-2.0）で同じ文を生成する。qwen-ttsは.cache/qwen_pkgに隔離して置く。"""
import argparse, json, sys, time, types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "backend"), str(ROOT / "backend/voice_studio/shims"), str(ROOT / ".cache/qwen_pkg")]
sys.stdout.reconfigure(encoding="utf-8")
sys.modules.setdefault("sox", types.ModuleType("sox"))  # 25Hz版トークナイザ専用で、12Hz版では使わない
ap = argparse.ArgumentParser()
ap.add_argument("--ref", required=True); ap.add_argument("--ref-text", required=True)
ap.add_argument("--tag", default="qwen"); ap.add_argument("--dtype", default="float32")
ap.add_argument("--device", default="cuda"); ap.add_argument("--limit", type=int, default=99)
a = ap.parse_args()

import psutil, soundfile as sf, torch
from qwen_tts import Qwen3TTSModel
from voice_studio.metrics import signal_stats

t = time.perf_counter()
model = Qwen3TTSModel.from_pretrained(str(ROOT / "models/qwen3-tts-0.6b-base"), device_map=a.device,
                                      dtype=getattr(torch, a.dtype), attn_implementation="sdpa")
prompt = model.create_voice_clone_prompt(ref_audio=a.ref, ref_text=a.ref_text)
load = time.perf_counter() - t
out = ROOT / "local_data/probe/out" / a.tag
out.mkdir(parents=True, exist_ok=True)
rows = []
for lang, lines in json.loads((ROOT / "scripts/v1/eval_sentences.json").read_text(encoding="utf-8")).items():
    for i, text in enumerate(lines[: a.limit]):
        torch.manual_seed(1234)
        t = time.perf_counter()
        wavs, rate = model.generate_voice_clone(text=text, language={"ja": "Japanese", "en": "English"}[lang],
                                                voice_clone_prompt=prompt, max_new_tokens=300)
        sec = time.perf_counter() - t
        sf.write(out / f"{lang}_{i}.wav", wavs[0], rate)
        s = signal_stats(wavs[0], rate)
        rows.append({"file": f"{lang}_{i}.wav", "lang": lang, "text": text, "rate": rate, "synth_sec": round(sec, 2),
                     "rtf": round(sec / max(s["seconds"], 0.01), 2), **s})
        print({k: v for k, v in rows[-1].items() if k != "text"}, flush=True)
m = psutil.Process().memory_info()
gpu = a.device != "cpu"
summary = {"tag": a.tag, "dtype": a.dtype, "device": a.device, "load_sec": round(load, 1),
           "peak_vram_mb": round(torch.cuda.max_memory_allocated() / 1e6) if gpu else 0,
           "peak_vram_reserved_mb": round(torch.cuda.max_memory_reserved() / 1e6) if gpu else 0,
           "peak_ram_mb": round(m.peak_wset / 1e6), "peak_commit_mb": round(m.peak_pagefile / 1e6), "rows": rows}
(out / "infer.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
print({k: v for k, v in summary.items() if k != "rows"})
