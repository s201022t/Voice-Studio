"""仮データで重み更新を実際に回し、VRAM・速度・損失の推移を測る。
使い方: python scripts/v1/probe_train.py --list local_data/probe/synthetic/metadata.list --stage features|sovits|gpt --steps N
"""
import argparse, json, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))
sys.stdout.reconfigure(encoding="utf-8")
ap = argparse.ArgumentParser()
ap.add_argument("--list", required=True)
ap.add_argument("--stage", required=True, choices=["features", "sovits", "gpt"])
ap.add_argument("--steps", type=int, default=40)
ap.add_argument("--batch", type=int, default=1)
ap.add_argument("--holdout", type=int, default=4, help="末尾N文は学習に使わない")
a = ap.parse_args()
work = ROOT / "local_data/probe/train"
items_path = Path(a.list).resolve()

import psutil
from voice_studio import training

log = lambda row: print(json.dumps(row, ensure_ascii=False), flush=True)  # noqa: E731
items = training.read_list(items_path)
train = items[: -a.holdout]
t = time.perf_counter()
if a.stage == "features":
    training.extract_features(items, work / "features", log)
    result = {"seconds": round(time.perf_counter() - t, 1)}
else:
    paths = [work / "features" / (i["wav"].stem + ".pt") for i in train]
    if a.stage == "sovits":
        result = training.fit_sovits(paths, work / "s2.pth", a.steps, a.batch, log=log)
    else:
        result = training.fit_gpt(paths, work / "s1.ckpt", a.steps, log=log)
mem = psutil.Process().memory_info()
result.update(stage=a.stage, batch=a.batch, peak_ram_mb=round(mem.peak_wset / 1e6), peak_commit_mb=round(mem.peak_pagefile / 1e6))
(work / f"{a.stage}_b{a.batch}.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
log({k: v for k, v in result.items() if k != "history"})
