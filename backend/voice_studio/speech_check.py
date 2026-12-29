"""1文ごとの生成結果を音の長さだけで調べ、途切れや長い無音を見つける。音声認識は重いので使わない。"""
from __future__ import annotations

import re

import numpy as np

from .metrics import _english_words, _kana

FRAME = 0.02
# 声が出ている1秒あたりの量。日本語は拍、英語は文字。値の根拠は TEST_RESULTS.md。
FASTEST = {"ja": 14.0, "en": 32.0}
LONGEST_PAUSE = 1.3
LONGEST_TAIL = 1.4
LONGEST_TEXT = {"ja": 100, "en": 250}
LOUDNESS, PEAK = 10 ** (-20 / 20), 10 ** (-1.5 / 20)
_CLOSERS = "」』）)\"'”’"
# 点が文の終わりではない略語と、名前の頭文字。
_ABBREVIATED = re.compile(r"\b(?:Dr|Mr|Mrs|Ms|Prof|St|Mt|No|vs|Jr|Sr|Inc|Ltd|Co|Fig|Vol|approx|e\.g|i\.e|[A-Z])\.$")


def split_sentences(text: str, language: str) -> list[str]:
    """文の終わりで区切る。短すぎる文は前後とまとめ、1回の生成を安定させる。"""
    end = rf"(?<=[。！？!?])(?![。！？!?{_CLOSERS}])|(?<=[。！？!?][{_CLOSERS}])|\n+" if language == "ja" else rf"(?<=[.!?])\s+(?![a-z])|(?<=[.!?][{_CLOSERS}])\s+(?![a-z])|\n+"
    pieces = [p.strip() for p in re.split(end, text) if p and re.search(r"\w", p)]
    shortest, joint = (8, "") if language == "ja" else (15, " ")
    result: list[str] = []
    for piece in pieces:
        if result and (len(result[-1]) < shortest or len(piece) < shortest or (language == "en" and _ABBREVIATED.search(result[-1]))):
            result[-1] += joint + piece
        else:
            result.append(piece)
    return [part for piece in result for part in _shorten(piece, language)]


def _shorten(piece: str, language: str) -> list[str]:
    """長すぎる1文は、中央に近い読点で分ける。"""
    if len(piece) <= LONGEST_TEXT[language]:
        return [piece]
    commas = [m.end() for m in re.finditer(r"、" if language == "ja" else r"[,;:]\s", piece) if 10 < m.end() < len(piece) - 10]
    if not commas:
        return [piece]
    cut = min(commas, key=lambda i: abs(i - len(piece) / 2))
    return [*_shorten(piece[:cut].strip(), language), *_shorten(piece[cut:].strip(), language)]


def amount(text: str, language: str) -> int:
    if language == "ja":
        return len(re.sub("[ァィゥェォャュョヮ]", "", _kana(text)))
    return sum(len(word.replace("'", "")) for word in _english_words(text))


def measure(audio: np.ndarray, rate: int, text: str, language: str) -> dict:
    size = int(rate * FRAME)
    if len(audio) < size:
        return {"speed": float("inf"), "pause": 0.0, "tail": 0.0, "end": 0}
    level = np.sqrt((audio[: len(audio) // size * size].reshape(-1, size) ** 2).mean(axis=1) + 1e-12)
    voiced = level > max(np.percentile(level, 95) * 10 ** (-20 / 20), 1e-3)
    where = np.flatnonzero(voiced)
    if not len(where):
        return {"speed": float("inf"), "pause": 0.0, "tail": 0.0, "end": 0}
    pause = int(np.diff(where).max(initial=1)) - 1
    return {
        "speed": amount(text, language) / (len(where) * FRAME),
        "pause": pause * FRAME,
        "tail": (len(voiced) - 1 - int(where[-1])) * FRAME,
        "end": (int(where[-1]) + 1) * size,
    }


def loudness(audio: np.ndarray, rate: int) -> float:
    """声が出ている部分の大きさ（実効値）。"""
    size = int(rate * FRAME)
    if len(audio) < size:
        return 0.0
    power = (audio[: len(audio) // size * size].reshape(-1, size) ** 2).mean(axis=1)
    return float(np.sqrt(power[power >= power.max() * 10 ** (-24 / 10)].mean()))


def level(audio: np.ndarray, rate: int) -> np.ndarray:
    """声の大きさを聞きやすい一定の値にそろえる。録音の音量が小さくても、読み上げは小さくならない。"""
    now, peak = loudness(audio, rate), float(np.abs(audio).max(initial=0.0))
    return audio if peak < 1e-3 or not now else audio * min(LOUDNESS / now, PEAK / peak)


def match_loudness(paths: list) -> None:
    """聞き比べる音声の大きさを、小さいほうに合わせる。大きい音は良く聞こえ、公平に比べられないため。"""
    import soundfile as sf

    clips = [sf.read(path) for path in paths]
    levels = [loudness(audio, rate) for audio, rate in clips]
    if min(levels) <= 0:
        return
    for path, (audio, rate), now in zip(paths, clips, levels):
        sf.write(path, audio * (min(levels) / now), rate, format="WAV", subtype="PCM_16")


def badness(result: dict, language: str) -> float:
    """0なら問題なし。大きいほど悪い。"""
    return (max(0.0, result["speed"] / FASTEST[language] - 1)
            + max(0.0, result["pause"] / LONGEST_PAUSE - 1)
            + max(0.0, result["tail"] / LONGEST_TAIL - 1))
