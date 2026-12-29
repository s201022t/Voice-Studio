"""生成ワーカーと学習ジョブを1台のGPUで共存させる管理役。同時には動かさない。"""
from __future__ import annotations

import hashlib
import json
import os
import queue
import subprocess
import sys
import threading
import time
import uuid

from .paths import LOCAL_DATA, ROOT
from .store import Store
from .worker_train import STAGES, STOPPED

NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
ACTIVE = {"queued", "running", "stopping"}


class Busy(Exception):
    pass


def _env() -> dict:
    env = dict(os.environ, PYTHONUTF8="1", PYTHONPATH=str(ROOT / "backend"), VS_PARENT=str(os.getpid()))
    temporary = ROOT / ".cache" / "tmp"
    temporary.mkdir(parents=True, exist_ok=True)
    env["TEMP"] = env["TMP"] = str(temporary)
    env["VOICE_STUDIO_DATA"] = str(LOCAL_DATA)
    return env


def voice_request(store: Store, profile: dict, language: str) -> dict:
    """その言語の声を作るのに必要な設定。"""
    voice = profile["voices"][language]
    return {"ref": str(store.root / voice["reference"]), "ref_text": voice["reference_text"], "ref_language": voice["reference_language"],
            "options": voice["options"], "reader": store.reader(voice), **{key: str(store.root / voice[key]) if voice[key] else "" for key in ("s1", "s2")}}


class SynthService:
    """読み込みに1分以上かかるため、プロセスを常駐させて使い回す。"""

    def __init__(self, store: Store):
        self.store, self.lock = store, threading.Lock()
        self.process, self.replies, self.profile_id = None, None, None
        self.state, self.error, self.current = "stopped", None, None
        self._canceled: set[str] = set()

    def _spawn(self, profile: dict) -> None:
        self.stop()
        log = (self.store.root / "synth.log").open("w", encoding="utf-8")
        voices = json.dumps({language: voice_request(self.store, profile, language) for language in profile["voices"]}, ensure_ascii=False)
        process = subprocess.Popen([sys.executable, "-m", "voice_studio.worker_synth", voices], stdin=subprocess.PIPE,
                                   stdout=subprocess.PIPE, stderr=log, text=True, encoding="utf-8", cwd=ROOT, env=_env(), creationflags=NO_WINDOW)
        log.close()
        replies: queue.Queue = queue.Queue()

        def pump():
            for line in process.stdout:
                replies.put(json.loads(line))
            replies.put({"event": "exit"})

        threading.Thread(target=pump, daemon=True).start()
        self.process, self.replies, self.profile_id = process, replies, profile["id"]
        self.state, self.error = "loading", None

    def stop(self) -> None:
        process, self.process, self.state, self.profile_id = self.process, None, "stopped", None
        if process and process.poll() is None:
            process.kill()
            process.wait(15)

    def _wait(self, wanted: str, timeout: float, request_id: str | None = None, on_part=None) -> dict:
        replies, limit = self.replies, time.monotonic() + timeout
        while True:
            try:
                reply = replies.get(timeout=max(0.1, limit - time.monotonic()))
            except queue.Empty:
                self.stop()
                raise RuntimeError("時間内に応答がありませんでした。もう一度お試しください。") from None
            if reply["event"] == wanted and (request_id is None or reply.get("id") == request_id):
                return reply
            if reply["event"] == "part" and on_part and reply["id"] == request_id:
                on_part(reply)
            if reply["event"] in ("error", "fatal"):
                raise RuntimeError(reply["error"])
            if reply["event"] == "exit":
                self.state = "stopped"
                if request_id in self._canceled:
                    raise Busy("生成を取り消しました。")
                raise RuntimeError("音声エンジンが停止しました。もう一度お試しください。")

    def _ensure(self, profile: dict) -> None:
        if not self.process or self.process.poll() is not None or self.profile_id != profile["id"]:
            self._spawn(profile)
        if self.state == "loading":
            self._wait("ready", 900)
            self.state = "ready"

    def warm(self, profile: dict) -> None:
        """読み上げ画面を開いた時点で読み込んでおく。失敗は次の生成時に表示する。"""
        with self.lock:
            if self.state != "loading":  # 先に生成や学習が始まった
                return
            try:
                self._ensure(profile)
            except Exception:
                self.stop()

    def run(self, request: dict, profile: dict, on_part=None) -> dict:
        with self.lock:
            request_id = request["id"]
            if request_id in self._canceled:
                raise Busy("生成を取り消しました。")
            self.current = request_id
            try:
                self._ensure(profile)
                if request_id in self._canceled:
                    raise Busy("生成を取り消しました。")
                self.state = "generating"
                self.process.stdin.write(json.dumps(request, ensure_ascii=False) + "\n")
                self.process.stdin.flush()
                reply = self._wait("done", 1800, request_id, on_part)
                self.state = "ready"
                return reply
            except Exception:
                if self.process and self.process.poll() is None and self.state == "generating":
                    self.state = "ready"
                raise
            finally:
                self.current = None

    def cancel(self, request_id: str) -> None:
        """上流の生成処理は途中で安全に止められないため、プロセスごと止める。次回は読み込みからになる。"""
        self._canceled.add(request_id)
        if self.current == request_id and self.process and self.state == "generating":
            self.process.kill()


class Manager:
    def __init__(self, store: Store):
        self.store, self.synth = store, SynthService(store)
        self.requests: dict[str, dict] = {}
        self.guard = threading.Lock()
        self.training: subprocess.Popen | None = None
        for clip in store.clips():  # 採用されないまま画面を閉じた録音は1日で片付ける
            if not clip["accepted"] and time.time() - clip["created"] > 86400:
                store.delete_clip(clip["id"])
        job = store.job()
        if job and job["status"] in ACTIVE:  # 前回の異常終了。途中状態は残っているので再開できる
            store.update_job(job["id"], status="stopped", error="前回の終了時に中断されました。続きから再開できます。")

    # --- 生成 ---
    def warm(self) -> None:
        with self.guard:
            job, profile = self.store.job(), self.store.active_profile()
            if not profile or (job and job["status"] in ACTIVE) or self.synth.state != "stopped":
                return
            self.synth.state = "loading"
        threading.Thread(target=self.synth.warm, args=(profile,), daemon=True).start()

    def generate(self, text: str, language: str) -> dict:
        with self.guard:
            job = self.store.job()
            if job and job["status"] in ACTIVE:
                raise Busy("学習中は生成できません。学習を停止すると、続きから再開できる状態で中断します。")
            profile = self.store.active_profile()
            if not profile:
                raise Busy("まだ声の学習が終わっていません。")
            if any(r["status"] == "running" for r in self.requests.values()):
                raise Busy("別の文章を生成中です。")
            request_id = uuid.uuid4().hex
            entry = self.requests[request_id] = {"id": request_id, "status": "running", "text": text, "language": language, "started": time.time(), "error": None, "parts": []}
        payload = {"id": request_id, "text": text, "language": language, **voice_request(self.store, profile, language),
                   "out": str(self.store.root / "outputs" / f"{request_id}.wav")}

        def work():
            for old in (self.store.root / "outputs").glob("*_*.wav"):  # 前の文章の、できた順に再生するための控え
                old.unlink(missing_ok=True)
            try:
                reply = self.synth.run(payload, profile, lambda part: entry["parts"].append(round(part["seconds"], 3)))
                if entry["status"] == "running":
                    entry.update(status="done", seconds=round(reply["seconds"], 2), synth_seconds=reply["synth_seconds"], doubtful=reply["doubtful"])
            except Busy:
                entry.update(status="canceled")
                self.warm()  # 取り消しで止めたエンジンを次に備えて読み込み直す
            except Exception as exc:
                if entry["status"] == "running":
                    entry.update(status="failed", error=str(exc))

        threading.Thread(target=work, daemon=True).start()
        return entry

    def cancel(self, request_id: str) -> None:
        if self.requests[request_id]["status"] == "running":
            self.requests[request_id]["status"] = "canceled"
            self.synth.cancel(request_id)

    # --- 学習 ---
    def start_training(self, params: dict, resume: bool = False) -> dict:
        with self.guard:
            job = self.store.job()
            if job and job["status"] in ACTIVE:
                raise Busy("すでに学習中です。")
            if any(r["status"] == "running" for r in self.requests.values()):
                raise Busy("音声の生成中です。終わってから学習を始めてください。")
            if resume:
                if not job or job["status"] not in ("stopped", "failed"):
                    raise Busy("再開できる学習がありません。")
            else:
                job = self.store.create_job(params)
            for name in ("stop", "finish"):
                (self.store.root / "jobs" / job["id"] / name).unlink(missing_ok=True)
            self.store.update_job(job["id"], status="running", error=None, progress={})  # 前回の進捗を残さない
            self.synth.stop()
        threading.Thread(target=self._train, args=(job["id"],), daemon=True).start()
        return self.store.job(job["id"])

    def stop_training(self) -> None:
        job = self.store.job()
        if job and job["status"] in ACTIVE:
            (self.store.root / "jobs" / job["id"] / "stop").touch()
            self.store.update_job(job["id"], status="stopping")

    def finish_training(self) -> None:
        """自動改善を切り上げ、ここまでで一番良い声で仕上げる。"""
        job = self.store.job()
        if job and job["status"] == "running" and job["progress"].get("stage") == "optimize":
            (self.store.root / "jobs" / job["id"] / "finish").touch()

    # --- 聞き比べ ---
    def _trial(self, name: str) -> tuple[dict, dict, bool]:
        profile = self.store.active_profile()
        trial = (profile or {}).get("comparison", {}).get(name)
        if not trial:
            raise KeyError(name)
        # どちらがAかは文ごとに変え、画面には伝えない。
        names = [n for n in profile["comparison"] if n[:2] == name[:2]]
        names.sort(key=lambda n: hashlib.sha256(f"{profile['id']}{n}".encode()).digest())
        flipped = names.index(name) < len(names) // 2  # 半分ずつ入れ替え、位置の偏りをなくす
        return profile, trial, flipped

    def trial_audio(self, name: str, side: str):
        _, trial, flipped = self._trial(name)
        return self.store.root / trial["rival" if (side == "b") != flipped else "chosen"]

    def vote(self, name: str, choice: str) -> None:
        with self.guard:
            profile, _, flipped = self._trial(name)
            picked = "same" if choice == "same" else "rival" if (choice == "b") != flipped else "chosen"
            profile["votes"][name] = picked
            self.store.update_profile(profile.pop("id"), profile)

    def swap_voice(self, language: str) -> None:
        """聞き比べで好まれたほうを使う声にする。"""
        with self.guard:
            profile = self.store.active_profile()
            profile["voices"][language], profile["rivals"][language] = profile["rivals"][language], profile["voices"][language]
            for name, trial in profile["comparison"].items():
                if name.startswith(language):
                    for pair in (trial, trial.get("traits")):
                        if pair:
                            pair["chosen"], pair["rival"] = pair["rival"], pair["chosen"]
                    vote = profile["votes"].get(name)
                    profile["votes"][name] = {"chosen": "rival", "rival": "chosen"}.get(vote, vote)
            self.store.update_profile(profile.pop("id"), profile)

    def _train(self, job_id: str) -> None:
        folder = self.store.root / "jobs" / job_id
        for number, stage in enumerate(STAGES):
            if (folder / f"{stage}.json").is_file():
                continue
            base = {"stage": stage, "stage_index": number, "stage_count": len(STAGES), "stage_started": time.time()}
            self.store.update_job(job_id, progress=base)
            error = None
            with (folder / f"{stage}.log").open("a", encoding="utf-8") as log:
                process = subprocess.Popen([sys.executable, "-m", "voice_studio.worker_train", job_id, stage], stdout=subprocess.PIPE, stderr=log,
                                           text=True, encoding="utf-8", cwd=ROOT, env=_env(), creationflags=NO_WINDOW)
                self.training = process
                for line in process.stdout:
                    row = json.loads(line)
                    error = row.get("error", error)
                    if "stage" in row:
                        self.store.update_job(job_id, progress={**base, **row})
                code = process.wait()
            self.training = None
            if code == STOPPED:
                self.store.update_job(job_id, status="stopped", error=error)
                return
            if code != 0:
                self.store.update_job(job_id, status="failed", error=error or "学習処理が異常終了しました。続きから再開できます。")
                return
        self.store.update_job(job_id, status="done", profile=job_id)

    def shutdown(self) -> None:
        self.synth.stop()
        self.stop_training()
        if self.training:
            try:
                self.training.wait(60)
            except subprocess.TimeoutExpired:
                self.training.kill()
