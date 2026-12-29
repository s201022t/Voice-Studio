"""録音・ジョブ・プロファイルの永続管理（SQLite）。すべてlocal_data配下に置く。"""
from __future__ import annotations

import json
import os
import shutil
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


COPIES = 7  # 台帳の控えを残す数


class Store:
    def __init__(self, root: Path = LOCAL_DATA, guard: bool = False):
        """guardは、アプリ本体が起動するときだけ指定する。台帳の破損を調べ、壊れていれば控えから戻す。"""
        self.root = Path(root)
        self.notice: str | None = None
        for name in ("clips", "features", "jobs", "profiles", "outputs"):
            (self.root / name).mkdir(parents=True, exist_ok=True)
        self.path, self.copies = self.root / "studio.sqlite3", self.root / "backup" / "daily"
        if guard and self.path.is_file() and not self._healthy(self.path):
            self._restore()
        with self.db() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.executescript(SCHEMA)
        if guard:
            self.back_up()

    # --- 台帳の控え ---
    @staticmethod
    def _healthy(path: Path) -> bool:
        connection = None
        try:
            connection = sqlite3.connect(path, timeout=15)
            tables = {row[0] for row in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            return connection.execute("PRAGMA integrity_check").fetchone()[0] == "ok" and tables >= {"clips", "jobs", "profiles"}
        except sqlite3.OperationalError as exc:
            if "locked" in str(exc) or "busy" in str(exc):  # 使用中なだけで、壊れてはいない
                raise
            return False
        except sqlite3.DatabaseError:
            return False
        finally:
            if connection:
                connection.close()

    def back_up(self) -> None:
        """1日に1つ、その日の最新の状態を控える。録音と重みは大きいので含まない。"""
        self.copies.mkdir(parents=True, exist_ok=True)
        target = self.copies / time.strftime("studio-%Y%m%d.sqlite3")
        part = target.with_suffix(".part")
        part.unlink(missing_ok=True)
        with self.db() as db:
            copy = sqlite3.connect(part)
            try:
                db.backup(copy)
                copy.execute("PRAGMA journal_mode=DELETE")
            finally:
                copy.close()
        os.replace(part, target)
        for old in sorted(self.copies.glob("studio-*.sqlite3"))[:-COPIES]:
            old.unlink()

    def _restore(self) -> None:
        """壊れた台帳は消さずによけておき、壊れていない一番新しい控えに戻す。"""
        stamp = time.strftime("%Y%m%d-%H%M%S")
        good = next((c for c in sorted(self.copies.glob("studio-*.sqlite3"), reverse=True) if self._healthy(c)), None)
        for suffix in ("", "-wal", "-shm"):
            file = self.path.with_name(self.path.name + suffix)
            if file.exists():
                os.replace(file, self.path.with_name(f"studio.broken-{stamp}.sqlite3{suffix}"))
        if good:
            shutil.copyfile(good, self.path)
            day = good.stem.removeprefix("studio-")
            self.notice = f"録音と声の一覧が壊れていたため、{int(day[4:6])}月{int(day[6:])}日の控えに戻しました。その後に追加した録音は一覧にありません。"
        else:
            self.notice = "録音と声の一覧が壊れていて、控えもありませんでした。録音のファイルは保存先に残っています。"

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
        self.back_up()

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
