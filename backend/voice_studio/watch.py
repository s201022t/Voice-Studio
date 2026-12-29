"""長い学習の間、空き容量、GPUの温度、メモリを見張る。放置中にPCへ無理をさせず、途中の結果も失わないため。"""
from __future__ import annotations

import shutil
import subprocess
import sys
import time
from pathlib import Path

DISK_FLOOR = 1024**3  # これを切る前に、途中状態を保存して止まる
HOT, COOLED = 88, 78  # GTX 970は91度で性能を落とし、96度で停止する
COOL_LIMIT = 600  # 冷えるのを待つ上限（秒）


def gpu_temperature() -> int | None:
    """測れない環境ではNone。"""
    try:
        done = subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10,
                              creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        return int(done.stdout.split()[0])
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return None


class Watch:
    def __init__(self, folder: Path, every: float = 60, temperature=gpu_temperature, sleep=time.sleep):
        self.folder, self.every, self.temperature, self.sleep = folder, every, temperature, sleep
        self.last, self.noted = float("-inf"), float("-inf")

    def problem(self) -> str | None:
        """止めるべき理由。なければNone。熱すぎるときは、冷えるまでここで待つ。"""
        now = time.monotonic()
        if now - self.last < self.every:
            return None
        self.last = now
        free, heat = shutil.disk_usage(self.folder).free, self.temperature()
        if now - self.noted > 300:
            self.noted = now
            import psutil

            memory = psutil.virtual_memory()
            print(f"[見張り] {time.strftime('%H:%M')} 空き容量 {free / 1e9:.1f}GB GPU {heat}度 空きメモリ {memory.available / 1e6:.0f}MB", file=sys.stderr, flush=True)
        if free < DISK_FLOOR:
            return "空き容量が1GBを切ったため、途中の状態を保存して止めました。不要なファイルを片付けると、続きから再開できます。"
        waited = 0
        while heat is not None and heat >= (COOLED if waited else HOT) and waited < COOL_LIMIT:
            print(f"[見張り] GPUが{heat}度のため、冷えるまで休みます。", file=sys.stderr, flush=True)
            self.sleep(20)
            waited += 20
            heat = self.temperature()
        return None
