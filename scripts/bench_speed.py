"""生成の待ち時間を、アプリと同じ経路（常駐プロセス）で測る。

使い方: python scripts/bench_speed.py 出力.json [--cold] [--rounds 3]
本人のデータを触らないよう、VOICE_STUDIO_DATA に複製した保存先を指定して実行する。
--cold はモデルと部品のファイルをメモリの控えから追い出し、PCを起動した直後に近い状態にする。
"""
import argparse, ctypes, json, os, statistics, subprocess, sys, threading, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend")); sys.stdout.reconfigure(encoding="utf-8")
SENTENCES = [
    ("ja", "短文", "少し休みます。"),
    ("ja", "短文", "駅に着きました。"),
    ("ja", "ふつう", "会議の資料は、明日の朝までに送ります。"),
    ("ja", "ふつう", "新しい駅ができて、通勤が少し楽になりました。"),
    ("ja", "長文", "昨日は朝から雨が降っていました。それでも市場は人でいっぱいでした。魚屋の前には長い列ができていて、店の人が忙しそうに働いていました。私は野菜と果物を買って、ゆっくり歩いて帰りました。夕方には空が明るくなり、遠くの山まで見えました。"),
    ("en", "短文", "I will be there soon."),
    ("en", "短文", "Thank you for waiting."),
    ("en", "ふつう", "The rain stopped, so we walked home along the river."),
    ("en", "ふつう", "She opened the window and listened to the birds outside."),
    ("en", "長文", "It was raining when I left the house this morning. The market was still full of people. A long line had formed in front of the bakery, and the staff looked very busy. I bought some vegetables and fruit, and then I walked home slowly. By evening the sky was clear again."),
]


def purge() -> int:
    """バッファなしで開くと、Windowsはそのファイルのキャッシュを捨てる。内容は変えない。"""
    kernel = ctypes.WinDLL("kernel32")
    kernel.CreateFileW.restype = ctypes.c_void_p
    kernel.CloseHandle.argtypes = [ctypes.c_void_p]
    count = 0
    for folder in (ROOT / "models", ROOT / "third_party", ROOT / ".venv", Path(os.environ["VOICE_STUDIO_DATA"]) / "profiles"):
        for path in folder.rglob("*"):
            if path.suffix in (".pyc", ".pyd", ".dll", ".pth", ".ckpt", ".bin", ".onnx", ".safetensors", ".json", ".wav", ".dic", ".pt"):
                handle = kernel.CreateFileW(str(path), 0x80000000, 7, None, 3, 0x20000000, None)
                kernel.CloseHandle(handle)
                count += 1
    return count


def watch(peak: dict, stop: threading.Event) -> None:
    import psutil

    while not stop.wait(2):
        children = [p for p in psutil.Process().children(recursive=True) if p.name().startswith("python")]
        try:
            peak["ram_mb"] = max(peak["ram_mb"], sum(p.memory_info().rss for p in children) / 2**20)
            peak["commit_mb"] = max(peak["commit_mb"], sum(p.memory_info().private for p in children) / 2**20)
        except psutil.Error:
            pass
        used = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
        peak["vram_mb"] = max(peak["vram_mb"], int(used or 0))


def summary(rows: list) -> dict:
    waits = sorted(r["wait"] for r in rows)
    return {"n": len(waits), "平均": round(statistics.mean(waits), 2), "中央値": round(statistics.median(waits), 2),
            "P95": round(waits[min(len(waits) - 1, int(len(waits) * 0.95))], 2), "最大": round(waits[-1], 2),
            "音声長": round(statistics.mean(r["seconds"] for r in rows), 2), "RTF": round(sum(waits) / sum(r["seconds"] for r in rows), 2),
            "再生まで": round(statistics.mean(r["first"] for r in rows), 2)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path); parser.add_argument("--cold", action="store_true"); parser.add_argument("--rounds", type=int, default=3)
    args = parser.parse_args()
    if not os.environ.get("VOICE_STUDIO_DATA"):
        raise SystemExit("VOICE_STUDIO_DATA に複製した保存先を指定してください。")
    from voice_studio.manager import Manager
    from voice_studio.paths import LOCAL_DATA
    from voice_studio.store import Store

    if args.cold:
        print("控えを消したファイル", purge(), flush=True)
    manager, rows = Manager(Store(LOCAL_DATA)), []
    peak, stop = {"ram_mb": 0, "commit_mb": 0, "vram_mb": 0}, threading.Event()
    threading.Thread(target=watch, args=(peak, stop), daemon=True).start()
    started = time.perf_counter()
    manager.warm()
    while manager.synth.state != "ready":
        time.sleep(0.05)
    ready = time.perf_counter() - started
    print("準備", round(ready, 1), manager.synth.state, flush=True)
    order = [SENTENCES[0], SENTENCES[5], *[s for i, s in enumerate(SENTENCES) if i not in (0, 5)]] + SENTENCES * (args.rounds - 1)
    for index, (language, group, text) in enumerate(order):
        begin, first = time.perf_counter(), None
        entry = manager.generate(text, language)
        while entry["status"] == "running":
            if first is None and entry["parts"]:
                first = time.perf_counter() - begin
            time.sleep(0.02)
        wait = time.perf_counter() - begin
        if entry["status"] != "done":
            raise SystemExit(f"生成に失敗: {entry}")
        rows.append({"language": language, "group": group, "first_use": index < 2, "wait": wait, "first": first or wait, "seconds": entry["seconds"], "stages": entry.get("stages")})
        print(language, group, "初回" if index < 2 else "", round(wait, 2), "再生まで", round(first or wait, 2), "音声", entry["seconds"], entry.get("stages") or "", flush=True)
    stop.set()
    result = {"cold": args.cold, "ready": round(ready, 1), "first": {r["language"]: round(r["wait"], 1) for r in rows if r["first_use"]}, "peak": {k: round(v) for k, v in peak.items()},
              "groups": {f"{l} {g}": summary([r for r in rows if r["language"] == l and r["group"] == g and not r["first_use"]]) for l in ("ja", "en") for g in ("短文", "ふつう", "長文")}, "rows": rows}
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    manager.shutdown()
    print(json.dumps({k: v for k, v in result.items() if k != "rows"}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
