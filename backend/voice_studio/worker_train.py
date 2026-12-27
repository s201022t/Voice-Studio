"""学習ジョブの1段を実行するプロセス。段ごとにプロセスを分け、終わるたびにRAMとVRAMを確実に空ける。

使い方: python -m voice_studio.worker_train JOB_ID STAGE
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

STAGES = ["check", "features", "gpt", "sovits", "evaluate"]
ASR_LIMIT = 0.15  # 台本との食い違い（読みの誤り率）がこれを超える録音は学習に使わない
ERROR_TOLERANCE = 0.005
STOPPED, FAILED = 3, 1


def emit(row: dict) -> None:
    print(json.dumps(row, ensure_ascii=False), file=_channel, flush=True)


def write_json(path: Path, data) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(temporary, path)


class Job:
    def __init__(self, job_id: str):
        import psutil

        from .store import Store

        self.store = Store()
        self.id, self.dir = job_id, self.store.root / "jobs" / job_id
        self.params = self.store.job(job_id)["params"]
        parent = int(os.environ.get("VS_PARENT", "0"))
        self._parent_alive = (lambda: psutil.pid_exists(parent)) if parent else (lambda: True)

    def should_stop(self) -> bool:
        return (self.dir / "stop").exists() or not self._parent_alive()

    def check_stop(self) -> None:
        from .training import Stopped

        if self.should_stop():
            raise Stopped()

    def train_clips(self) -> list[dict]:
        chosen = set(json.loads((self.dir / "check.json").read_text(encoding="utf-8"))["train"])
        return [c for c in self.store.clips(accepted_only=True) if c["id"] in chosen]

    def audio(self, clip: dict) -> Path:
        """学習用に低いハム音を除いた複製。原本は変えない。"""
        import soundfile as sf

        from .recording import clean

        target = self.store.root / "features" / f"{clip['id']}.wav"
        if not target.is_file():
            samples, rate = sf.read(self.store.root / clip["file"], dtype="float32", always_2d=True)
            temporary = target.with_suffix(".part")
            sf.write(temporary, clean(samples.mean(axis=1), rate), rate, format="WAV", subtype="PCM_24")
            os.replace(temporary, target)
        return target

    def features(self) -> list[Path]:
        return [self.store.root / "features" / f"{c['id']}.pt" for c in self.train_clips()]

    def fingerprint(self, stage: str, steps: int) -> str:
        from .gsv_runtime import S1_BASE, S2G_BASE

        base = S1_BASE if stage == "gpt" else S2G_BASE
        data = [stage, steps, base.name, base.stat().st_size, sorted(c["sha256"] for c in self.train_clips())]
        return hashlib.sha256(json.dumps(data).encode()).hexdigest()


def check(job: Job) -> dict:
    """録音が台本どおりかをローカルASRで確かめ、食い違う録音を学習から外す。"""
    from .metrics import Recognizer, error_rate

    clips = job.store.clips(accepted_only=True)
    pending = [c for c in clips if c["asr_error"] is None]
    if pending:
        recognizer = Recognizer()
        for index, clip in enumerate(pending, 1):
            job.check_stop()
            text = recognizer.transcribe(job.store.root / clip["file"], clip["language"])
            job.store.set_asr(clip["id"], text, round(error_rate(clip["sentence"], text, clip["language"]), 4))
            emit({"stage": "check", "step": index, "steps": len(pending)})
        clips = job.store.clips(accepted_only=True)
    good = [c for c in clips if c["asr_error"] <= ASR_LIMIT]
    train = [c for c in good if c["split"] == "train"]
    if len(train) < 8 or not any(3.2 <= c["seconds"] <= 9.8 for c in train):
        raise ValueError("学習に使える録音が足りません。台本どおりの録音を増やしてください（3～10秒の文を含む8文以上）。")
    return {"train": [c["id"] for c in train], "excluded": [c["id"] for c in clips if c not in good],
            "seconds": round(sum(c["seconds"] for c in train), 1)}


def features(job: Job) -> dict:
    from .training import extract_features

    clips = job.train_clips()
    items = [{"wav": job.audio(c), "language": c["language"], "text": c["sentence"]} for c in clips]
    extract_features(items, job.store.root / "features", emit, job.check_stop)
    return {"clips": len(clips)}


def _fit(job: Job, stage: str) -> dict:
    from . import training

    paths = job.features()
    count = len(paths)
    if stage == "gpt":
        steps = job.params.get("gpt_steps") or min(800, max(40, count * 15 // 4))
        fit, target = training.fit_gpt, job.dir / "s1.ckpt"
    else:
        steps = job.params.get("sovits_steps") or min(2400, max(100, count * 8))
        fit, target = training.fit_sovits, job.dir / "s2.pth"
    checkpoint = training.Checkpoint(job.dir / f"{stage}.resume", job.fingerprint(stage, steps), should_stop=job.should_stop)
    result = fit(paths, target, steps, log=emit, checkpoint=checkpoint)
    checkpoint.clear()
    return result


def evaluate(job: Job) -> dict:
    """事前学習モデルと学習後モデルを同じ文・同じ参照・同じ乱数で比べ、悪化しなかった言語でだけ学習後モデルを採用する。"""
    import gc

    import numpy as np
    import soundfile as sf
    import torch

    from .gsv_runtime import S1_BASE, S2G_BASE, VERSION, Synthesizer
    from .metrics import Recognizer, SpeakerSimilarity, error_rate, signal_stats

    root = job.store.root
    speaker = SpeakerSimilarity()
    train = [c for c in job.train_clips()]
    embedded = {c["id"]: speaker.embed(job.audio(c)) for c in train}
    center = np.mean(list(embedded.values()), axis=0)
    center /= np.linalg.norm(center)
    # 評価の基準は学習にも参照にも使っていない検証用の録音。まだ無ければ学習用で代用し、その旨を記録する。
    held = [c for c in job.store.clips(accepted_only=True) if c["split"] == "validation" and (c["asr_error"] or 0) <= ASR_LIMIT]
    target = np.mean([speaker.embed(job.audio(c)) for c in held], axis=0) if held else center
    target = target / np.linalg.norm(target)
    usable = [c for c in train if 3.2 <= c["seconds"] <= 9.8]
    japanese = [c for c in usable if c["language"] == "ja"]
    reference = max(japanese or usable, key=lambda c: float(embedded[c["id"]] @ center))

    sentences = json.loads((Path(__file__).parent / "data/eval.json").read_text(encoding="utf-8"))
    out = job.dir / "eval"
    out.mkdir(exist_ok=True)
    variants = {"base": (S1_BASE, S2G_BASE), "tuned": (job.dir / "s1.ckpt", job.dir / "s2.pth")}
    total = sum(map(len, sentences.values())) * len(variants) * 2
    done, rows = 0, []
    synth = None
    for name, (s1, s2) in variants.items():
        if synth is None:
            synth = Synthesizer("cuda" if torch.cuda.is_available() else "cpu", s1=s1, s2=s2)
        else:
            synth.tts.init_t2s_weights(str(s1))
            synth.tts.init_vits_weights(str(s2))
        for language, texts in sentences.items():
            for index, text in enumerate(texts):
                job.check_stop()
                rate, audio, seconds = synth.synthesize(text, language, job.audio(reference), reference["sentence"], reference["language"])
                wav = out / f"{name}_{language}_{index}.wav"
                sf.write(wav, audio, rate)
                stats = signal_stats(audio, rate)
                rows.append({"variant": name, "language": language, "text": text, "file": wav.name, "synth_seconds": round(seconds, 2), **stats})
                done += 1
                emit({"stage": "evaluate", "step": done, "steps": total})
    synth = None
    gc.collect()
    torch.cuda.empty_cache()
    recognizer = Recognizer()
    for row in rows:
        job.check_stop()
        row["asr"] = recognizer.transcribe(out / row["file"], row["language"])
        row["error"] = round(error_rate(row["text"], row["asr"], row["language"]), 4)
        row["similarity"] = round(float(speaker.embed(out / row["file"]) @ target), 4)
        done += 1
        emit({"stage": "evaluate", "step": done, "steps": total})

    summary = {}
    for name in variants:
        for language in sentences:
            part = [r for r in rows if r["variant"] == name and r["language"] == language]
            summary.setdefault(name, {})[language] = {k: round(float(np.mean([r[k] for r in part])), 4) for k in ("error", "similarity")}
    better = {
        lang: summary["tuned"][lang]["error"] <= summary["base"][lang]["error"] + ERROR_TOLERANCE
        and summary["tuned"][lang]["similarity"] >= summary["base"][lang]["similarity"]
        for lang in sentences
    }
    profile_dir = root / "profiles" / job.id
    profile_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(job.audio(reference), profile_dir / "reference.wav")
    tuned = {"variant": "tuned", "s1": f"profiles/{job.id}/s1.ckpt", "s2": f"profiles/{job.id}/s2.pth"}
    if any(better.values()):
        for name in ("s1.ckpt", "s2.pth"):
            shutil.copy2(job.dir / name, profile_dir / name)
    profile = {"voices": {lang: tuned if good else {"variant": "base", "s1": None, "s2": None} for lang, good in better.items()},
               "reference": f"profiles/{job.id}/reference.wav", "reference_text": reference["sentence"],
               "reference_language": reference["language"], "metrics": summary, "clips": len(train), "seconds": round(sum(c["seconds"] for c in train), 1),
               "held_out_target": bool(held), "engine": VERSION}
    job.store.save_profile(job.id, profile)
    return {"tuned_adopted": better, "summary": summary, "rows": rows}


def main() -> int:
    from .training import Stopped

    job_id, stage = sys.argv[1:3]
    job = Job(job_id)
    if shutil.disk_usage(job.store.root).free < 4 * 1024**3:
        emit({"error": "空き容量が4GB未満です。不要なファイルを片付けてから再開してください。"})
        return FAILED
    try:
        result = {"check": check, "features": features, "gpt": lambda j: _fit(j, "gpt"), "sovits": lambda j: _fit(j, "sovits"), "evaluate": evaluate}[stage](job)
    except Stopped:
        return STOPPED
    except Exception as exc:
        import traceback

        traceback.print_exc()
        memory = "out of memory" in str(exc).lower()
        emit({"error": "GPUメモリが足りません。ゲームやブラウザを閉じてから再開してください。" if memory else str(exc) or type(exc).__name__})
        return FAILED
    write_json(job.dir / f"{stage}.json", result)
    return 0


if __name__ == "__main__":
    _channel = os.fdopen(os.dup(1), "w", encoding="utf-8", buffering=1)
    os.dup2(2, 1)
    sys.exit(main())
