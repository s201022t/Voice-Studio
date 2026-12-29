"""生成用の常駐プロセス。標準入力でJSONを1行受け取り、標準出力にJSONを1行返す。"""
from __future__ import annotations

import contextlib
import errno
import json
import os
import queue
import re
import shutil
import sys
import threading
import time
import traceback
from pathlib import Path

from .paths import LOCAL_DATA


def explain(exc: Exception) -> str:
    """画面に出す説明。原因の詳しい記録は synth.log に残る。"""
    text = str(exc)
    if "out of memory" in text.lower():
        return "GPUメモリが足りません。他のアプリを閉じるか、文章を短くしてください。"
    if isinstance(exc, MemoryError) or getattr(exc, "winerror", None) == 1455 or "not enough memory" in text:
        return "メモリが足りません。他のアプリを閉じてから、もう一度お試しください。"
    if getattr(exc, "errno", None) == errno.ENOSPC or getattr(exc, "winerror", None) == 112 or shutil.disk_usage(LOCAL_DATA).free < 20 * 1024**2:
        return "保存先の空き容量が足りません。不要なファイルを片付けてから、もう一度お試しください。"
    if isinstance(exc, FileNotFoundError):
        if re.search(r"[ぁ-ん]", text):
            return text
        name = Path(exc.filename or text.split(": ", 1)[-1]).name
        return f"必要なファイルがありません（{name}）。声の学習を続きからやり直すと、作り直せます。"
    if type(exc).__name__ in ("SafetensorError", "UnpicklingError", "EOFError") or "zip archive" in text or "PytorchStreamReader" in text:
        return "モデルか声のファイルが壊れています。setup.ps1 をもう一度実行してください。直らなければ、声の学習を続きからやり直してください。"
    return text if re.search(r"[ぁ-ん]", text) else f"音声を作れませんでした（{type(exc).__name__}）。もう一度お試しください。"


def main() -> None:
    channel = os.fdopen(os.dup(1), "w", encoding="utf-8", buffering=1)
    os.dup2(2, 1)  # 上流のprintがプロトコルに混ざらないようにする
    sys.stdin.reconfigure(encoding="utf-8")
    reply = lambda **row: channel.write(json.dumps(row, ensure_ascii=False) + "\n")  # noqa: E731
    started = time.perf_counter()
    note = lambda step: print(f"[準備] {step} {time.perf_counter() - started:.1f}秒", file=sys.stderr, flush=True)  # noqa: E731
    try:
        import soundfile as sf
        import torch

        from .gsv_runtime import Synthesizer

        note("基本の部品")
        device = "cuda" if torch.cuda.is_available() else "cpu"
        warm = json.loads(sys.argv[1])  # アプリで使う声の設定（言語ごと）
        reading = all(voice["reader"] for voice in warm.values())
        first = next(iter(warm.values()))
        synth = Synthesizer(device, s1=first["s1"] or None, s2=first["s2"] or None, reading=reading)
        note("声質のモデル")
        if reading:
            synth.load_reader()
            note("読み方のモデル")
        later = list(warm.items())
        prepare = lambda language, voice: (synth.warm(language, voice), note(f"{language}の試し読み"))  # noqa: E731
        prepare(*later.pop(0))  # 最初の1文を待たせないよう、特徴と辞書もここで用意する
    except Exception as exc:
        reply(event="fatal", error=explain(exc))
        raise
    reply(event="ready", device=device)
    jobs: queue.Queue = queue.Queue()
    threading.Thread(target=lambda: ([jobs.put(line) for line in sys.stdin], jobs.put(None)), daemon=True).start()
    while True:
        try:
            line = jobs.get(timeout=5 if later else None)
        except queue.Empty:  # 5秒間頼まれごとがなければ、もう1つの言語も用意する。失敗しても、使うときに改めて読み込む
            with contextlib.suppress(Exception):
                prepare(*later.pop(0))
            continue
        if line is None:
            break
        job = json.loads(line)
        try:
            synth.use(job["s1"] or None, job["s2"] or None)
            target, count = Path(job["out"]), 0

            def on_part(audio, rate):
                nonlocal count
                sf.write(target.with_name(f"{target.stem}_{count}.wav"), audio, rate, format="WAV", subtype="PCM_16")
                reply(event="part", id=job["id"], seconds=len(audio) / rate)
                count += 1

            rate, audio, seconds = synth.synthesize(job["text"], job["language"], Path(job["ref"]), job["ref_text"], job["ref_language"], reader=job.get("reader"), on_part=on_part, **job.get("options", {}))
            temporary = target.with_suffix(".part")
            sf.write(temporary, audio, rate, format="WAV", subtype="PCM_16")
            os.replace(temporary, target)
            reply(event="done", id=job["id"], seconds=len(audio) / rate, synth_seconds=round(seconds, 2), doubtful=synth.doubtful)
        except Exception as exc:
            traceback.print_exc()
            if isinstance(exc, torch.cuda.OutOfMemoryError):
                torch.cuda.empty_cache()
            reply(event="error", id=job["id"], error=explain(exc))


if __name__ == "__main__":
    main()
