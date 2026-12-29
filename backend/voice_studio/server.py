"""ローカル専用のHTTPサーバー。127.0.0.1でのみ待ち受け、他サイトからの要求は拒否する。"""
from __future__ import annotations

import hashlib
import mimetypes
import os
import threading
import uuid
import webbrowser
from contextlib import asynccontextmanager
from pathlib import Path

import soundfile as sf
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from . import recording
from .manager import Busy, Manager
from .paths import ROOT
from .store import Store
from .worker_train import ASR_LIMIT

mimetypes.add_type("text/javascript", ".js")  # Windowsのレジストリ設定によってはtext/plainになり、画面が開かない
PORT = int(os.environ.get("VOICE_STUDIO_PORT", "8765"))
HOSTS = {f"127.0.0.1:{PORT}", f"localhost:{PORT}"}
MAX_TEXT = 3000
store = Store(guard=True)
manager: Manager


@asynccontextmanager
async def lifespan(_: FastAPI):
    global manager
    manager = Manager(store)
    if os.environ.pop("VOICE_STUDIO_OPEN", ""):
        threading.Timer(1.0, webbrowser.open, [f"http://127.0.0.1:{PORT}/"]).start()
    yield
    manager.shutdown()


app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)


@app.middleware("http")
async def local_only(request: Request, call_next):
    origin = request.headers.get("origin")
    if request.headers.get("host") not in HOSTS or (origin and origin.removeprefix("http://") not in HOSTS):
        return JSONResponse({"detail": "このPCのVoice Studio画面からのみ利用できます。"}, 403)
    response = await call_next(request)
    response.headers["Content-Security-Policy"] = "default-src 'self'; media-src 'self' blob:; style-src 'self' 'unsafe-inline'; worker-src 'self' blob:; frame-ancestors 'none'"
    response.headers["Cache-Control"] = "no-store" if request.url.path.startswith("/api") else "no-cache"
    return response


@app.exception_handler(Busy)
async def busy(_: Request, exc: Busy):
    return JSONResponse({"detail": str(exc)}, 409)


@app.exception_handler(KeyError)
async def missing(_: Request, exc: KeyError):
    return JSONResponse({"detail": "見つかりません。画面を読み込み直してください。"}, 404)


def script(language: str) -> list[str]:
    path = Path(__file__).parent / "data" / f"script_{language}.txt"
    return [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def view(clip: dict) -> dict:
    return {k: clip[k] for k in ("id", "sentence", "language", "seconds", "issues", "accepted", "asr")} | {"mismatch": (clip["asr_error"] or 0) > ASR_LIMIT}


def comparison(profile: dict) -> dict:
    """聞き比べの進み具合。どちらがどちらかは、その言語の全文に答えるまで返さない。"""
    result = {}
    for language in ("ja", "en"):
        names = [n for n in profile.get("comparison", {}) if n.startswith(language)]
        votes = [profile["votes"].get(n) for n in names]
        if names:
            done = all(votes)
            result[language] = {
                "trials": [{"id": n, "text": profile["comparison"][n]["text"], "answered": bool(v)} for n, v in zip(names, votes)],
                "result": {k: votes.count(k) for k in ("chosen", "rival", "same")} if done else None,
                # 同じ声を違う版のアプリで作った聞き比べでは、切り替える先がない
                "rival_variant": profile["rivals"][language]["variant"] if done and profile["rivals"][language] != profile["voices"][language] else None,
            }
    return result


@app.get("/api/state")
def state():
    job, profile = store.job(), store.active_profile()
    clips = store.clips()
    return {
        "clips": [view(c) for c in clips if c["accepted"]],
        "job": job and {k: job[k] for k in ("id", "status", "progress", "error", "created", "updated")},
        "profile": profile and {k: profile.get(k) for k in ("id", "created", "clips", "seconds")} | {
            "metrics": (profile["metrics"].get("test") if "test" in profile["metrics"] else None),
            "variants": {k: v["variant"] for k, v in profile["voices"].items()}, "comparison": comparison(profile)},
        "engine": manager.synth.state,
        "notice": store.notice,
    }


@app.get("/api/script/{language}")
def get_script(language: str):
    if language not in ("ja", "en"):
        raise HTTPException(404)
    return script(language)


@app.post("/api/clips")
async def add_clip(request: Request, sentence: str, language: str):
    if language not in ("ja", "en") or sentence not in script(language):
        raise HTTPException(400, "台本にない文です。")
    data = await request.body()
    if not data or len(data) > recording.MAX_BYTES:
        raise HTTPException(400, "録音データが空か、大きすぎます。")
    try:
        audio, rate = recording.decode(data)
    except Exception:
        raise HTTPException(400, "音声として読み込めませんでした。") from None
    audio, cut = recording.trim(audio, rate)
    stats, issues = recording.inspect(audio, rate)
    issues += cut
    clip_id = uuid.uuid4().hex
    target = store.root / "clips" / f"{clip_id}.wav"
    temporary = target.with_suffix(".part")
    sf.write(temporary, audio, rate, format="WAV", subtype="PCM_24")
    os.replace(temporary, target)
    return view(store.add_clip(id=clip_id, sentence=sentence, language=language, file=f"clips/{clip_id}.wav", seconds=stats["seconds"],
                               stats=stats, issues=issues, sha256=hashlib.sha256(target.read_bytes()).hexdigest()))


def _clip(clip_id: str) -> dict:
    clip = store.clip(clip_id)
    if not clip:
        raise HTTPException(404, "録音が見つかりません。")
    return clip


@app.get("/api/clips/{clip_id}/audio")
def clip_audio(clip_id: str):
    return FileResponse(store.root / _clip(clip_id)["file"], media_type="audio/wav")


@app.post("/api/clips/{clip_id}/accept")
def accept(clip_id: str):
    if any(i["level"] == "error" for i in _clip(clip_id)["issues"]):
        raise HTTPException(400, "この録音は学習に使えません。録り直してください。")
    return view(store.accept_clip(clip_id))


@app.delete("/api/clips/{clip_id}")
def delete(clip_id: str):
    _clip(clip_id)
    store.delete_clip(clip_id)
    return {"ok": True}


class TrainingRequest(BaseModel):
    minutes: int = 120


@app.post("/api/training/start")
def start(body: TrainingRequest):
    if body.minutes not in (30, 120, 360):
        raise HTTPException(400, "調整にかける時間を選んでください。")
    if len(store.clips(accepted_only=True)) < 12:
        raise HTTPException(400, "採用済みの録音が12文以上になると学習を始められます。")
    return manager.start_training({"optimize_minutes": body.minutes})


@app.post("/api/training/resume")
def resume():
    return manager.start_training({}, resume=True)


@app.post("/api/training/stop")
def stop():
    manager.stop_training()
    return {"ok": True}


@app.post("/api/training/finish")
def finish():
    manager.finish_training()
    return {"ok": True}


@app.get("/api/compare/{trial}/{side}")
def compare_audio(trial: str, side: str):
    if side not in ("a", "b"):
        raise HTTPException(404)
    return FileResponse(manager.trial_audio(trial, side), media_type="audio/wav")


class Vote(BaseModel):
    choice: str


@app.post("/api/compare/{trial}")
def compare_vote(trial: str, body: Vote):
    if body.choice not in ("a", "b", "same"):
        raise HTTPException(400, "A、B、同じのどれかを選んでください。")
    manager.vote(trial, body.choice)
    return {"ok": True}


@app.post("/api/voices/{language}/swap")
def swap(language: str):
    profile = store.active_profile()
    if not profile or not comparison(profile).get(language, {}).get("result"):
        raise HTTPException(400, "先に聞き比べを終えてください。")
    manager.swap_voice(language)
    return {"ok": True}


class SpeechRequest(BaseModel):
    text: str
    language: str


@app.post("/api/speech")
def speech(body: SpeechRequest):
    text = body.text.strip()
    if body.language not in ("ja", "en"):
        raise HTTPException(400, "言語を選んでください。")
    if not any(ch.isalnum() for ch in text):
        raise HTTPException(400, "読み上げる文章を入力してください。")
    if len(text) > MAX_TEXT:
        raise HTTPException(400, f"一度に生成できるのは{MAX_TEXT}文字までです。")
    return {**manager.generate(text, body.language), "engine": manager.synth.state}


@app.post("/api/engine/warm")
def warm():
    manager.warm()
    return {"ok": True}


def _request(request_id: str) -> dict:
    if request_id not in manager.requests:
        raise HTTPException(404, "生成結果が見つかりません。")
    return manager.requests[request_id]


@app.get("/api/speech/{request_id}")
def speech_status(request_id: str):
    return {**_request(request_id), "engine": manager.synth.state}


@app.post("/api/speech/{request_id}/cancel")
def speech_cancel(request_id: str):
    _request(request_id)
    manager.cancel(request_id)
    return {"ok": True}


@app.get("/api/speech/{request_id}/part/{index}")
def speech_part(request_id: str, index: int):
    """全体を待たずに再生するための、できた文の音声。"""
    if not 0 <= index < len(_request(request_id)["parts"]):
        raise HTTPException(404, "この部分はまだできていません。")
    return FileResponse(store.root / "outputs" / f"{request_id}_{index}.wav", media_type="audio/wav")


@app.get("/api/speech/{request_id}/audio")
def speech_audio(request_id: str):
    if _request(request_id)["status"] != "done":
        raise HTTPException(409, "まだ生成が終わっていません。")
    return FileResponse(store.root / "outputs" / f"{request_id}.wav", media_type="audio/wav")


DIST = ROOT / "frontend" / "dist"
if DIST.is_dir():
    app.mount("/", StaticFiles(directory=DIST, html=True))


def main() -> None:
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=PORT, log_level="warning")


if __name__ == "__main__":
    main()
