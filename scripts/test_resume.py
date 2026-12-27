"""実モデル統合テスト: 学習を途中で止め、別プロセスで再開し、続きのステップから完走するか。
アプリと同じく、停止前と再開後は別のプロセスで動かす（GPUメモリは終了時に解放される）。
事前に scripts/v1/probe_train.py --stage features を実行しておく。使い方: python scripts/test_resume.py gpt|sovits
"""
import json, subprocess, sys, tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend")); sys.stdout.reconfigure(encoding="utf-8")
from voice_studio import training as T


def run(stage: str, work: Path, stop: bool) -> None:
    paths = sorted((ROOT / "local_data/probe/train/features").glob("*.pt"))[:20]
    fit = {"gpt": T.fit_gpt, "sovits": T.fit_sovits}[stage]
    calls = 0

    def should_stop():
        nonlocal calls
        calls += 1
        return stop and calls == 4

    log = lambda row: print(json.dumps(row), flush=True)  # noqa: E731
    try:
        result = fit(paths, work / "out", 8, log=log, checkpoint=T.Checkpoint(work / "ck", "fp", should_stop=should_stop))
    except T.Stopped:
        raise SystemExit(3)
    result.pop("history")
    log({"result": result})


def child(stage: str, work: Path, mode: str) -> tuple[int, list[dict]]:
    done = subprocess.run([sys.executable, __file__, stage, str(work), mode], stdout=subprocess.PIPE, encoding="utf-8")
    rows = [json.loads(line) for line in done.stdout.splitlines() if line.startswith("{")]
    print(mode, done.returncode, *rows, sep="\n  ", flush=True)
    return done.returncode, rows


if len(sys.argv) == 4:
    run(sys.argv[1], Path(sys.argv[2]), sys.argv[3] == "stop")
    raise SystemExit(0)

stage = sys.argv[1]
with tempfile.TemporaryDirectory(dir=ROOT / "local_data/probe") as folder:
    work = Path(folder)
    code, _ = child(stage, work, "stop")
    assert code == 3 and (work / "ck").is_file() and not (work / "out").exists(), code
    code, rows = child(stage, work, "resume")
    assert code == 0, code
    assert [r["step"] for r in rows if r.get("resumed")] == [4], rows
    assert rows[-1]["result"]["steps"] == 8 and (work / "out").is_file(), rows[-1]
    assert rows[-1]["result"]["max_weight_change"] > 0, "重みが一度も更新されていない"
    assert T.Checkpoint(work / "ck", "other").load() is None, "設定が変わったのに古い状態を使った"
print("PASS", stage)
