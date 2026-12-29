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

STAGES = ["check", "features", "gpt", "sovits", "reader", "optimize"]
ASR_LIMIT = 0.15  # 台本との食い違い（読みの誤り率）がこれを超える録音は学習に使わない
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
        from .watch import Watch

        self.store = Store()
        self.id, self.dir = job_id, self.store.root / "jobs" / job_id
        self.params = self.store.job(job_id)["params"]
        parent = int(os.environ.get("VS_PARENT", "0"))
        self._watch, self._problem = Watch(self.store.root), None
        self._parent_alive = (lambda: psutil.pid_exists(parent)) if parent else (lambda: True)

    def should_stop(self) -> bool:
        if self._problem is None:
            self._problem = self._watch.problem()
            if self._problem:
                emit({"error": self._problem})
        return bool(self._problem) or (self.dir / "stop").exists() or not self._parent_alive()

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

        from .irodori import WEIGHTS

        base = {"gpt": S1_BASE, "sovits": S2G_BASE, "reader": WEIGHTS}[stage]
        data = [stage, steps, base.name, base.stat().st_size, sorted(c["sha256"] for c in self.train_clips())]
        return hashlib.sha256(json.dumps(data).encode()).hexdigest()


def check(job: Job) -> dict:
    """録音が台本どおりかをローカルASRで確かめ、食い違う録音を学習から外す。"""
    from .metrics import Recognizer

    clips = job.store.clips(accepted_only=True)
    pending = [c for c in clips if c["asr_error"] is None]
    if pending:
        recognizer = Recognizer()
        done = 0
        for language in ("ja", "en"):
            group = [c for c in pending if c["language"] == language]

            def save(index: int, text: str, error: float) -> None:
                nonlocal done
                job.store.set_asr(group[index]["id"], text, error)
                done += 1
                emit({"stage": "check", "step": done, "steps": len(pending)})
                job.check_stop()

            recognizer.score_many([job.store.root / c["file"] for c in group], [c["sentence"] for c in group], language, save)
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
    return {"clips": len(clips), "speaking": speaking(job)}


def speaking(job: Job) -> dict:
    """本人の話し方（高さ、速さ、間、文末）を録音から測り、local_data/speaking.json に残す。最終テスト用の録音は使わない。"""
    from . import prosody

    target = job.store.root / "speaking.json"
    known = json.loads(target.read_text(encoding="utf-8")) if target.is_file() else {"clips": {}}
    clips = [c for c in job.store.clips(accepted_only=True) if c["split"] != "test" and (c["asr_error"] or 0) <= ASR_LIMIT]
    rows = {}
    for index, clip in enumerate(clips, 1):
        job.check_stop()
        rows[clip["id"]] = known["clips"].get(clip["id"]) or prosody.describe(prosody.track(prosody.load(job.audio(clip))), clip["sentence"], clip["language"])
        emit({"stage": "features", "step": index, "steps": len(clips)})
    summary = {lang: prosody.summarize([rows[c["id"]] for c in clips if c["language"] == lang and rows[c["id"]]]) for lang in ("ja", "en")}
    write_json(target, {"summary": summary, "clips": rows})
    return summary


def reuse(job: Job, stage: str, fingerprint: str, files: list[Path]) -> dict | None:
    """同じ録音・同じ設定で学習済みの重みがあれば使い回し、放置の時間を組み合わせの探索に回す。"""
    for past in (job.store.root / "jobs").iterdir():
        record = past / f"{stage}.json"
        if past == job.dir or not record.is_file() or not all((past / f.name).is_file() for f in files):
            continue
        result = json.loads(record.read_text(encoding="utf-8"))
        if result.get("fingerprint") == fingerprint:
            for file in files:
                file.unlink(missing_ok=True)
                try:
                    os.link(past / file.name, file)
                except OSError:
                    shutil.copy2(past / file.name, file)
            return {**result, "reused_from": past.name}
    return None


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
    fingerprint = job.fingerprint(stage, steps)
    checkpoint = training.Checkpoint(job.dir / f"{stage}.resume", fingerprint, should_stop=job.should_stop)
    # 学習しすぎると読み違いが増えるため、途中の重みも残して自動改善で比べる。
    snapshots = {steps // 2: target.with_name("half_" + target.name)}
    if stage == "gpt":
        snapshots[steps // 4] = target.with_name("quarter_" + target.name)
    done = reuse(job, stage, fingerprint, [target, *snapshots.values()])
    if done:
        return done
    result = fit(paths, target, steps, log=emit, checkpoint=checkpoint, snapshots=snapshots)
    checkpoint.clear()
    return {**result, "fingerprint": fingerprint}


def reader(job: Job) -> dict:
    """日本語の読み方を受け持つIrodoriに、本人の話し方を覚えさせる。"""
    from . import irodori
    from .irodori_training import fit_reader
    from .training import Checkpoint

    clips = [c for c in job.store.clips(accepted_only=True) if c["language"] == "ja" and c["split"] != "test" and (c["asr_error"] or 0) <= ASR_LIMIT]
    items = [{"wav": job.audio(c), "text": c["sentence"], "split": c["split"]} for c in clips]
    count = sum(i["split"] == "train" for i in items)
    if count < 20 or not irodori.available():
        return {"skipped": True, "clips": count}
    steps = job.params.get("reader_steps") or min(800, count * 17 // 4)
    fingerprint, target, half = job.fingerprint("reader", steps), job.dir / "reader.safetensors", job.dir / "half_reader.safetensors"
    done = reuse(job, "reader", fingerprint, [target, half])
    if done:
        return done
    checkpoint = Checkpoint(job.dir / "reader.resume", fingerprint, should_stop=job.should_stop)
    result = fit_reader(items, job.dir / "reader.data", target, steps, emit, checkpoint, job.check_stop, {steps // 2: half})
    checkpoint.clear()
    (job.dir / "reader.data").unlink(missing_ok=True)
    return {**result, "fingerprint": fingerprint}


def main() -> int:
    from .optimize import optimize
    from .training import Stopped

    job_id, stage = sys.argv[1:3]
    job = Job(job_id)
    if shutil.disk_usage(job.store.root).free < 4 * 1024**3:
        emit({"error": "空き容量が4GB未満です。不要なファイルを片付けてから再開してください。"})
        return FAILED
    if sys.platform == "win32":  # 放置中にPCがスリープして止まらないようにする（画面は消えてよい）
        import ctypes

        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
    try:
        result = {"check": check, "features": features, "gpt": lambda j: _fit(j, "gpt"), "sovits": lambda j: _fit(j, "sovits"), "reader": reader, "optimize": lambda j: optimize(j, emit, write_json)}[stage](job)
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
