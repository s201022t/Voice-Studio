"""取り込んだ音声の検査。悪い録音はその場で録り直せるように理由を返す。"""
from __future__ import annotations

import io

import numpy as np
import soundfile as sf

from .metrics import signal_stats

MAX_BYTES = 40 * 1024 * 1024


def decode(data: bytes) -> tuple[np.ndarray, int]:
    audio, rate = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
    return audio.mean(axis=1), rate


def clean(audio: np.ndarray, rate: int) -> np.ndarray:
    """声より低い電源のハム音や振動を落とす（位相は変えない）。原本には適用せず、学習と検査だけに使う。"""
    from scipy.signal import butter, sosfiltfilt

    if len(audio) < rate // 4:
        return audio
    return sosfiltfilt(butter(4, 70, "highpass", fs=rate, output="sos"), audio.astype(np.float64)).astype(np.float32)


def _levels(audio: np.ndarray, rate: int) -> np.ndarray:
    frame = max(1, int(rate * 0.02))
    return np.sqrt((audio[: len(audio) // frame * frame].reshape(-1, frame) ** 2).mean(axis=1) + 1e-12)


def _speech_span(rms: np.ndarray) -> tuple[int, int] | None:
    """声のある範囲（20ms単位）。80ms未満の音はキーやマウスの操作音とみなして数えない。"""
    speech, noise = np.percentile(rms, 90), np.percentile(rms, 10)
    active = rms > max(speech * 0.06, min(noise * 2.5, speech * 0.3))
    edges = np.flatnonzero(np.diff(np.concatenate(([0], active.astype(int), [0]))))
    runs = [(a, b) for a, b in zip(edges[::2], edges[1::2]) if b - a >= 4]
    return (runs[0][0], runs[-1][1]) if runs else None


def trim(audio: np.ndarray, rate: int, margin: float = 0.25) -> tuple[np.ndarray, list[dict]]:
    """前後の無音と操作音を落とす。端まで声が続いていれば、欠けている可能性を返す。"""
    rms = _levels(clean(audio, rate), rate)
    span = _speech_span(rms) if len(rms) >= 10 else None
    if span is None or np.abs(audio).max() < 0.02:
        return audio, []
    issues = []
    if span[0] < 5:  # 100ms未満
        issues.append({"level": "warning", "text": "文の始まりが切れているかもしれません。録音を始めて一呼吸おいてから読んでください。"})
    if span[1] > len(rms) - 5:
        issues.append({"level": "warning", "text": "文の終わりが切れているかもしれません。読み終えて一呼吸おいてから止めてください。"})
    start = max(0, int((span[0] * 0.02 - margin) * rate))
    return audio[start : int((span[1] * 0.02 + margin) * rate)], issues


def inspect(audio: np.ndarray, rate: int) -> tuple[dict, list[dict]]:
    """statsと、level(error=採用不可, warning=採用は可能)付きの指摘を返す。"""
    stats = signal_stats(audio, rate)
    issues = []
    add = lambda level, text: issues.append({"level": level, "text": text})  # noqa: E731
    rms = _levels(clean(audio, rate), rate)
    if len(rms):
        noise, speech = np.percentile(rms, 10), np.percentile(rms, 90)
        stats["noise_db"] = round(float(20 * np.log10(noise)), 1)
        stats["snr_db"] = round(float(20 * np.log10(speech / noise)), 1)
    if rate < 16000:
        add("error", "音質が低すぎます（16kHz未満）。")
    if stats["seconds"] < 1:
        add("error", "短すぎます。1秒以上で録音してください。")
    elif stats["seconds"] > 30:
        add("error", "長すぎます。30秒以内に区切ってください。")
    if stats["peak"] < 0.02:
        add("error", "音が入っていません。マイクの選択と接続を確認してください。")
    elif stats["peak"] < 0.08:
        add("warning", "声が小さめです。マイクに近づくか、入力音量を上げてください。")
    if stats["clipped_ratio"] > 0.0002:
        add("error", "音が割れています。入力音量を下げてください。")
    if stats["peak"] >= 0.02 and stats.get("snr_db", 99) < 20:
        add("warning", "周囲の音が大きめです。静かな環境での録り直しをおすすめします。")
    if stats["longest_silence_sec"] > 2.5:
        add("warning", "長い無音が入っています。")
    return stats, issues
