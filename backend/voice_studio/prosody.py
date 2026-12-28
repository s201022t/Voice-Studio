"""話し方（高さ、間、速さ、強弱、文末）の分析と比較。すべてローカルで完結する。

違う文の高さの曲線どうしは比べない。使い分けは次のとおり。
- 同じ文の本人の録音があるとき: 時間をそろえて曲線を比べる（compare）
- ないとき: 文によらない量（変動幅、間、速さなど）を、本人のふだんの値と見比べる（describe、summarize）
"""
from __future__ import annotations

import re

import numpy as np

RATE, HOP = 16000, 160  # 10ミリ秒ごと
PAUSE_SEC = 0.15  # 促音や破裂音の閉鎖より長い無音だけを間とみなす


def load(path) -> np.ndarray:
    import librosa

    return librosa.load(str(path), sr=RATE, mono=True)[0]


def track(audio: np.ndarray) -> dict:
    """10ミリ秒ごとの高さ（半音、無声はnan）と大きさ（dB、最大付近を0とする）。"""
    import librosa

    f0, _, _ = librosa.pyin(audio, fmin=60, fmax=450, sr=RATE, frame_length=1024, hop_length=HOP, resolution=0.2)
    rms = librosa.feature.rms(y=audio, frame_length=400, hop_length=HOP)[0]
    size = min(len(f0), len(rms))
    level = 20 * np.log10(rms[:size] + 1e-6)
    level -= np.percentile(level, 95)
    pitch = 12 * np.log2(f0[:size] / 100)
    pitch[level < -30] = np.nan
    middle = np.nanmedian(pitch) if np.isfinite(pitch).any() else 0.0
    pitch[np.abs(pitch - middle) > 14] = np.nan  # 倍音や雑音の取り違え
    return {"pitch": pitch, "level": level}


def _runs(flags: np.ndarray) -> list[tuple[int, int]]:
    edges = np.flatnonzero(np.diff(np.concatenate(([0], flags.astype(int), [0]))))
    return list(zip(edges[::2], edges[1::2]))


def describe(curve: dict, text: str, language: str) -> dict:
    """1文ぶんの、文の中身によらない特徴。"""
    from .speech_check import amount

    pitch, level = curve["pitch"], curve["level"]
    # 録音にも、録音から学んだ声にも、間に周囲の音が残る。声の大きさから見て十分に小さければ間とみなす。
    quiet = float(np.clip(np.percentile(level, 5) + 6, -24, -18))
    loud = np.flatnonzero(level > quiet)
    if len(loud) < 20 or np.isfinite(pitch).sum() < 20:
        return {}
    start, end = loud[0], loud[-1] + 1
    pauses = [(b - a) * HOP / RATE for a, b in _runs(level[start:end] <= quiet) if (b - a) * HOP / RATE >= PAUSE_SEC]
    span = (end - start) * HOP / RATE
    voiced = pitch[np.isfinite(pitch)]
    middle = np.median(voiced)
    steps = np.abs(np.diff(pitch))
    steps = steps[np.isfinite(steps) & (steps < 2)]
    last = np.flatnonzero(np.isfinite(pitch))[-1] + 1
    tail = pitch[max(0, last - 40): last]  # 声が終わる前の0.4秒
    tail = tail[np.isfinite(tail)]
    half = len(tail) // 2
    return {
        "hz": float(100 * 2 ** (middle / 12)),
        "spread": float(voiced.std()),
        "range": float(np.percentile(voiced, 95) - np.percentile(voiced, 5)),
        "movement": float(steps.sum() / (len(voiced) * HOP / RATE)),  # 1秒あたりに動く半音
        "speed": amount(text, language) / max(0.1, span - sum(pauses)),
        "energy": float(level[level > -25].std()),
        "pause": float(sum(pauses) / span),
        "pause_each": float(np.mean(pauses)) if pauses else 0.0,
        "pauses": len(pauses),
        "marks": len(re.findall(r"[、,;:]|[。．.！!？?](?=.)", text.strip())),
        "final": float(np.median(tail) - middle) if len(tail) >= 5 else 0.0,
        "final_rise": float(np.median(tail[half:]) - np.median(tail[:half])) if len(tail) >= 10 else 0.0,
        "question": text.strip().endswith(("？", "?")),
        "seconds": span,
    }


def summarize(rows: list[dict]) -> dict:
    """本人のふだんの範囲（中央値と、外れ値に強い標準偏差）。"""
    result = {"count": len(rows)}
    for name in ("hz", "spread", "range", "movement", "speed", "energy", "pause", "pause_each", "final", "final_rise"):
        values = np.array([r[name] for r in rows if name != "pause_each" or r["pauses"]])
        if len(values):
            middle = float(np.median(values))
            result[name] = {"median": round(middle, 3), "sd": round(float(1.4826 * np.median(np.abs(values - middle))), 3),
                            "p10": round(float(np.percentile(values, 10)), 3), "p90": round(float(np.percentile(values, 90)), 3)}
    marks = sum(r["marks"] for r in rows)
    result["pause_per_mark"] = round(sum(min(r["pauses"], r["marks"]) for r in rows) / marks, 3) if marks else None
    return result


def _shape(audio: np.ndarray, size: int) -> np.ndarray:
    import librosa

    coefficients = librosa.feature.mfcc(y=audio, sr=RATE, n_mfcc=20, n_fft=512, win_length=400, hop_length=HOP, n_mels=40)[1:, :size]
    return (coefficients - coefficients.mean(axis=1, keepdims=True)) / (coefficients.std(axis=1, keepdims=True) + 1e-6)


def compare(audio: np.ndarray, curve: dict, real: np.ndarray, real_curve: dict) -> dict:
    """同じ文の本人の録音と、時間をそろえて比べる。"""
    import librosa

    a, b = _shape(audio, len(curve["pitch"])), _shape(real, len(real_curve["pitch"]))
    _, path = librosa.sequence.dtw(a, b, metric="cosine", global_constraints=True, band_rad=0.3)
    i, j = path[::-1].T
    p, q = curve["pitch"][i], real_curve["pitch"][j]
    both = np.isfinite(p) & np.isfinite(q)
    if both.sum() < 20:
        return {}
    p, q = p[both] - np.median(p[both]), q[both] - np.median(q[both])
    x, y = curve["level"][i].clip(-40), real_curve["level"][j].clip(-40)
    p, q = p - p.mean(), q - q.mean()
    # 一致相関係数。形だけの相関と違い、抑揚が平坦すぎても大げさすぎても下がる（本人の録音と同じなら1）。
    return {"pitch_fit": float(2 * (p * q).mean() / ((p ** 2).mean() + (q ** 2).mean() + 1e-9)), "pitch_corr": float(np.corrcoef(p, q)[0, 1]), "pitch_rmse": float(np.sqrt(((p - q) ** 2).mean())),
            "energy_corr": float(np.corrcoef(x, y)[0, 1]),
            "timing": float(np.abs((i - i[0]) / max(1, i[-1] - i[0]) - (j - j[0]) / max(1, j[-1] - j[0])).mean())}
