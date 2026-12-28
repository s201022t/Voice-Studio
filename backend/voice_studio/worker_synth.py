"""生成用の常駐プロセス。標準入力でJSONを1行受け取り、標準出力にJSONを1行返す。"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path


def main() -> None:
    channel = os.fdopen(os.dup(1), "w", encoding="utf-8", buffering=1)
    os.dup2(2, 1)  # 上流のprintがプロトコルに混ざらないようにする
    sys.stdin.reconfigure(encoding="utf-8")
    reply = lambda **row: channel.write(json.dumps(row, ensure_ascii=False) + "\n")  # noqa: E731
    try:
        import soundfile as sf
        import torch

        from .gsv_runtime import S1_BASE, S2G_BASE, Synthesizer

        loaded = [Path(p) if p else base for p, base in zip(sys.argv[1:3], (S1_BASE, S2G_BASE))]
        device = "cuda" if torch.cuda.is_available() else "cpu"
        synth = Synthesizer(device, s1=loaded[0], s2=loaded[1])
        if "--reader" in sys.argv:  # 最初の生成を待たせないよう、準備のうちに読み込む
            synth.load_reader()
    except Exception as exc:
        reply(event="fatal", error=str(exc) if isinstance(exc, FileNotFoundError) else f"{type(exc).__name__}: {exc}")
        raise
    reply(event="ready", device=device)
    for line in sys.stdin:
        job = json.loads(line)
        try:
            wanted = [Path(job["s1"] or S1_BASE), Path(job["s2"] or S2G_BASE)]  # 言語ごとに使う重みが違うことがある
            for index, load in enumerate((synth.tts.init_t2s_weights, synth.tts.init_vits_weights)):
                if wanted[index] != loaded[index]:
                    loaded[index] = None
                    load(str(wanted[index]))
                    loaded[index] = wanted[index]
            rate, audio, seconds = synth.synthesize(job["text"], job["language"], Path(job["ref"]), job["ref_text"], job["ref_language"], reader=job.get("reader"), **job.get("options", {}))
            target = Path(job["out"])
            temporary = target.with_suffix(".part")
            sf.write(temporary, audio, rate, format="WAV", subtype="PCM_16")
            os.replace(temporary, target)
            reply(event="done", id=job["id"], seconds=len(audio) / rate, synth_seconds=round(seconds, 2), doubtful=synth.doubtful)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            reply(event="error", id=job["id"], error="GPUメモリが足りません。他のアプリを閉じるか、文章を短くしてください。")
        except Exception as exc:
            reply(event="error", id=job["id"], error=str(exc) or type(exc).__name__)


if __name__ == "__main__":
    main()
