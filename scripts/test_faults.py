"""異常時のテスト（実モデル）。声のデータを一時フォルダへ複製して壊し、説明が出ることと、直せば元どおり使えることを確かめる。
使い方: python scripts/test_faults.py [kill|broken|missing|long ...]  （省略するとすべて。GPUを使うので、アプリを閉じて実行する）
"""
import os, shutil, sys, tempfile, threading, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = Path(os.environ.get("VOICE_STUDIO_DATA") or ROOT / "local_data")
(ROOT / ".cache").mkdir(exist_ok=True)
work = Path(tempfile.mkdtemp(prefix="faults-", dir=ROOT / ".cache"))
os.environ["VOICE_STUDIO_DATA"] = str(work)
sys.path.insert(0, str(ROOT / "backend")); sys.stdout.reconfigure(encoding="utf-8")
import sqlite3

from voice_studio.manager import Manager
from voice_studio.store import Store

with sqlite3.connect(SOURCE / "studio.sqlite3") as source, sqlite3.connect(work / "studio.sqlite3") as target:
    source.backup(target)
store = Store(work)
with store.db() as db:  # 録音は複製しない。使うのは声のファイルだけ
    db.execute("DELETE FROM clips"); db.execute("DELETE FROM jobs")
files = set()


def collect(value):
    if isinstance(value, dict):
        [collect(v) for v in value.values()]
    elif isinstance(value, list):
        [collect(v) for v in value]
    elif isinstance(value, str) and "/" in value.replace("\\", "/") and (SOURCE / value).is_file():
        files.add(value)


collect(store.active_profile()["voices"])
for name in files:
    (work / name).parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(SOURCE / name, work / name)
if (SOURCE / "cache").is_dir():
    shutil.copytree(SOURCE / "cache", work / "cache")
manager = Manager(store)


def speak(text="本日はよろしくお願いします。", language="ja", during=None) -> dict:
    entry = manager.generate(text, language)
    if during:
        threading.Thread(target=during, args=(entry,), daemon=True).start()
    while entry["status"] == "running":
        time.sleep(0.1)
    print("  ", entry["status"], entry.get("seconds"), entry.get("synth_seconds"), entry["error"] or "", flush=True)
    return entry


def works() -> None:
    entry = speak()
    assert entry["status"] == "done" and (work / "outputs" / f"{entry['id']}.wav").stat().st_size > 20000


def kill() -> None:
    def crash(entry):
        while not entry["parts"]:
            time.sleep(0.05)
        manager.synth.process.kill()
    entry = speak("一つ目の文を読みます。二つ目の文を読みます。三つ目の文を読みます。四つ目の文を読みます。", during=crash)
    assert entry["status"] == "failed" and "停止" in entry["error"]
    works()


def damage(change) -> None:
    file = work / store.active_profile()["voices"]["ja"]["reader_files"]["adapter"]
    good = file.read_bytes()
    manager.synth.stop()
    change(file)
    try:
        entry = speak()
    finally:
        file.write_bytes(good)
    assert entry["status"] == "failed" and any(w in entry["error"] for w in ("壊れて", "ありません")), entry["error"]


def broken() -> None:
    damage(lambda file: file.write_bytes(file.read_bytes()[: file.stat().st_size // 2]))


def missing() -> None:
    damage(lambda file: file.unlink())


def long() -> None:
    """画面の上限の3000文字まで読み切り、メモリが増え続けないこと。"""
    import psutil

    line = "朝は少し早く起きて、近くの公園を歩いています。空気が澄んでいて、とても気持ちがいいです。"
    works()
    usage = lambda: sum(p.memory_info().rss for p in [psutil.Process(manager.synth.process.pid), *psutil.Process(manager.synth.process.pid).children(True)]) / 1e6  # noqa: E731
    before = usage()
    entry = speak((line * 100)[:3000])
    after = usage()
    print("   メモリ", round(before), "→", round(after), "MB", len(entry["parts"]), "文", flush=True)
    assert entry["status"] == "done" and after < before + 700


failed = []
try:
    for name in sys.argv[1:] or ["missing", "broken", "kill", "long"]:
        print(name, flush=True)
        try:
            globals()[name]()
            print("  PASS", flush=True)
        except AssertionError as exc:
            failed.append(name); print("  FAIL", exc, flush=True)
finally:
    manager.synth.stop()
    for _ in range(20):  # このテストが作った複製だけを消す。止めた直後は、まだファイルが使用中のことがある
        shutil.rmtree(work, ignore_errors=True)
        if not work.exists():
            break
        time.sleep(1)
    else:
        print("複製を消せませんでした:", work.name)
print("FAIL" if failed else "PASS", *failed)
raise SystemExit(bool(failed))
