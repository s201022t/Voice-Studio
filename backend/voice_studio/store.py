"""録音・ジョブ・プロファイルの永続管理（SQLite）。すべてlocal_data配下に置く。"""
from __future__ import annotations

import json
import sqlite3
import time
import uuid
from contextlib import contextmanager
from pathlib import Path

from .paths import LOCAL_DATA

SCHEMA = """
CREATE TABLE IF NOT EXISTS clips(
  id TEXT PRIMARY KEY, sentence TEXT NOT NULL, language TEXT NOT NULL, file TEXT NOT NULL,
  seconds REAL NOT NULL, stats TEXT NOT NULL, issues TEXT NOT NULL, accepted INTEGER NOT NULL DEFAULT 0,
  split TEXT, sha256 TEXT NOT NULL, asr TEXT, asr_error REAL, created REAL NOT NULL);
CREATE TABLE IF NOT EXISTS jobs(
  id TEXT PRIMARY KEY, status TEXT NOT NULL, params TEXT NOT NULL, progress TEXT NOT NULL DEFAULT '{}',
  error TEXT, profile TEXT, created REAL NOT NULL, updated REAL NOT NULL);
CREATE TABLE IF NOT EXISTS profiles(
  id TEXT PRIMARY KEY, data TEXT NOT NULL, active INTEGER NOT NULL DEFAULT 0, created REAL NOT NULL);
"""


class Store:
    def __init__(self, root: Path = LOCAL_DATA):
        self.root = Path(root)
        for name in ("clips", "features", "jobs", "profiles", "outputs"):
            (self.root / name).mkdir(parents=True, exist_ok=True)
        self.path = self.root / "studio.sqlite3"
        with self.db() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.executescript(SCHEMA)

    @contextmanager
    def db(self):
        connection = sqlite3.connect(self.path, timeout=15)
        connection.row_factory = sqlite3.Row
        try:
            with connection:
                yield connection
        finally:
            connection.close()

    # --- 録音 ---
    def add_clip(self, **values) -> dict:
        values.setdefault("id", uuid.uuid4().hex)
        values.update(stats=json.dumps(values["stats"]), issues=json.dumps(values["issues"], ensure_ascii=False), created=time.time())
        with self.db() as db:
            db.execute(f"INSERT INTO clips({','.join(values)}) VALUES({','.join('?' * len(values))})", list(values.values()))
        return self.clip(values["id"])

    @staticmethod
    def _clip(row) -> dict:
        clip = dict(row)
        clip.update(stats=json.loads(clip["stats"]), issues=json.loads(clip["issues"]), accepted=bool(clip["accepted"]))
        return clip

    def clip(self, clip_id: str) -> dict | None:
        with self.db() as db:
            row = db.execute("SELECT * FROM clips WHERE id=?", (clip_id,)).fetchone()
        return self._clip(row) if row else None

    def clips(self, accepted_only: bool = False) -> list[dict]:
        with self.db() as db:
            rows = db.execute(f"SELECT * FROM clips {'WHERE accepted=1' if accepted_only else ''} ORDER BY created").fetchall()
        return [self._clip(row) for row in rows]

    def accept_clip(self, clip_id: str) -> dict:
        """採用と同時に用途を固定する。言語ごとに10件に1件ずつを検証用と最終テスト用に回し、以後変えない。"""
        with self.db() as db:
            db.execute("BEGIN IMMEDIATE")
            clip = db.execute("SELECT * FROM clips WHERE id=?", (clip_id,)).fetchone()
            if not clip:
                raise KeyError(clip_id)
            previous = db.execute("SELECT id, file, split FROM clips WHERE accepted=1 AND sentence=? AND id<>?", (clip["sentence"], clip_id)).fetchall()
            split = previous[0]["split"] if previous else clip["split"]
            if not split:
                count = db.execute("SELECT COUNT(*) FROM clips WHERE split IS NOT NULL AND language=?", (clip["language"],)).fetchone()[0]
                split = {4: "validation", 9: "test"}.get(count % 10, "train")
            db.execute("UPDATE clips SET accepted=1, split=? WHERE id=?", (split, clip_id))
            for old in previous:  # 同じ文の録り直しは差し替え
                db.execute("DELETE FROM clips WHERE id=?", (old["id"],))
        for old in previous:
            (self.root / old["file"]).unlink(missing_ok=True)
        return self.clip(clip_id)

    def delete_clip(self, clip_id: str) -> None:
        clip = self.clip(clip_id)
        if clip:
            with self.db() as db:
                db.execute("DELETE FROM clips WHERE id=?", (clip_id,))
            (self.root / clip["file"]).unlink(missing_ok=True)
            for feature in (self.root / "features").glob(f"{clip_id}*"):
                feature.unlink()

    def set_asr(self, clip_id: str, text: str, error: float) -> None:
        with self.db() as db:
            db.execute("UPDATE clips SET asr=?, asr_error=? WHERE id=?", (text, error, clip_id))

    # --- ジョブ ---
    def create_job(self, params: dict) -> dict:
        now, job_id = time.time(), uuid.uuid4().hex
        with self.db() as db:
            db.execute("INSERT INTO jobs(id,status,params,created,updated) VALUES(?,?,?,?,?)", (job_id, "queued", json.dumps(params), now, now))
        (self.root / "jobs" / job_id).mkdir(parents=True, exist_ok=True)
        return self.job(job_id)

    def update_job(self, job_id: str, **values) -> None:
        if "progress" in values:
            values["progress"] = json.dumps(values["progress"], ensure_ascii=False)
        values["updated"] = time.time()
        with self.db() as db:
            db.execute(f"UPDATE jobs SET {','.join(f'{k}=?' for k in values)} WHERE id=?", [*values.values(), job_id])

    def job(self, job_id: str | None = None) -> dict | None:
        with self.db() as db:
            row = (db.execute("SELECT * FROM jobs WHERE id=?", (job_id,)) if job_id
                   else db.execute("SELECT * FROM jobs ORDER BY created DESC LIMIT 1")).fetchone()
        if not row:
            return None
        job = dict(row)
        job.update(params=json.loads(job["params"]), progress=json.loads(job["progress"]))
        return job

    # --- プロファイル ---
    def save_profile(self, profile_id: str, data: dict) -> None:
        """新しいプロファイルを有効にする。以前のものは消さずに残す。"""
        with self.db() as db:
            db.execute("BEGIN IMMEDIATE")
            db.execute("UPDATE profiles SET active=0")
            db.execute("INSERT OR REPLACE INTO profiles VALUES(?,?,1,?)", (profile_id, json.dumps(data, ensure_ascii=False), time.time()))

    def active_profile(self) -> dict | None:
        with self.db() as db:
            row = db.execute("SELECT * FROM profiles WHERE active=1").fetchone()
        if not row:
            return None
        data = json.loads(row["data"])
        shared = {k: data[k] for k in ("reference", "reference_text", "reference_language") if k in data}
        data["voices"] = {lang: {"options": {}, **shared, **voice} for lang, voice in data["voices"].items()}
        return {"id": row["id"], "created": row["created"], **data}

    def profiles(self) -> list[dict]:
        with self.db() as db:
            return [{"id": row["id"], **json.loads(row["data"])} for row in db.execute("SELECT id, data FROM profiles ORDER BY created")]

    def reader(self, voice: dict) -> dict | None:
        """読み方をIrodoriに任せる声なら、生成に渡す設定を、実際のファイルの場所にして返す。"""
        files = voice.get("reader_files")
        if not files:
            return None
        path = lambda name: str(self.root / name)  # noqa: E731
        return {"adapter": files["adapter"] and path(files["adapter"]), "pace": files["pace"], **{k: [path(p) for p in files[k]] for k in ("style", "timbre")}}

    def update_profile(self, profile_id: str, data: dict) -> None:
        with self.db() as db:
            db.execute("UPDATE profiles SET data=? WHERE id=?", (json.dumps(data, ensure_ascii=False), profile_id))
