"""ローカルだけで完結する自動指標。自然さの保証ではなく、比較の目安として使う。"""
from __future__ import annotations

import re
import unicodedata

import numpy as np

from .paths import MODELS

ASR_DIR = MODELS / "faster-whisper-large-v3-turbo"


def signal_stats(audio: np.ndarray, rate: int) -> dict:
    audio = np.asarray(audio, dtype=np.float32)
    frame = max(1, int(rate * 0.02))
    usable = audio[: len(audio) // frame * frame].reshape(-1, frame)
    rms = np.sqrt((usable**2).mean(axis=1) + 1e-12)
    silent = rms < 10 ** (-45 / 20)
    longest = run = 0
    for flag in silent:
        run = run + 1 if flag else 0
        longest = max(longest, run)
    return {
        "seconds": round(len(audio) / rate, 3),
        "peak": round(float(np.abs(audio).max(initial=0.0)), 4),
        "clipped_ratio": float((np.abs(audio) >= 0.999).mean()) if len(audio) else 0.0,
        "silence_ratio": round(float(silent.mean()), 4) if len(silent) else 1.0,
        "longest_silence_sec": round(longest * 0.02, 2),
    }


def _edit_distance(a, b) -> int:
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        previous, row[0] = row[0], i
        for j, y in enumerate(b, 1):
            previous, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, previous + (x != y))
    return row[-1]


def _kana(text: str) -> str:
    """表記ゆれ（漢字/かな）を誤りに数えないよう、読みに変換して比較する。"""
    import pyopenjtalk

    text = unicodedata.normalize("NFKC", text).replace("%", "パーセント")
    text = re.sub(r"(?<=\d)\.(?=\d)", "点", text)
    text = re.sub(r"[^\w]", "", text)
    return re.sub(r"[^ァ-ヶー]", "", pyopenjtalk.g2p(text, kana=True)) if text else ""


def _english_words(text: str) -> list[str]:
    """ASRが数を「3.30」「1,200」のように書いても、読みが同じなら誤りに数えない。"""
    import inflect

    text = unicodedata.normalize("NFKC", text).lower().replace("%", " percent ")
    text = re.sub(r"(?<=\d),(?=\d{3})", "", text)
    words = inflect.engine().number_to_words
    text = re.sub(r"\d+", lambda m: f" {words(m.group(), andword='')} ", text)
    return re.sub(r"[^a-z' ]", " ", text).split()


def error_rate(reference: str, hypothesis: str, language: str) -> float:
    """日本語は読みのCER、英語はWER。"""
    if language == "ja":
        ref, hyp = _kana(reference), _kana(hypothesis)
    else:
        ref, hyp = _english_words(reference), _english_words(hypothesis)
    return _edit_distance(ref, hyp) / max(1, len(ref))


class Recognizer:
    """GTX 900系はCTranslate2のint8/float16に非対応のため、既定はCPUのint8。"""

    def __init__(self, device: str = "cpu", compute_type: str = "int8"):
        from faster_whisper import WhisperModel

        self.model = WhisperModel(str(ASR_DIR), device=device, compute_type=compute_type, local_files_only=True)

    def transcribe(self, wav_path, language: str) -> str:
        import librosa

        audio, _ = librosa.load(str(wav_path), sr=16000, mono=True)
        segments, _ = self.model.transcribe(
            audio, language=language, beam_size=5, condition_on_previous_text=False
        )
        return "".join(segment.text for segment in segments).strip()

    def transcribe_many(self, paths: list, language: str, on_item=lambda index, text: None) -> None:
        """短い音声を約28秒分ずつまとめて認識する（1文ずつの約4倍速い）。単語の時刻で各音声に振り分ける。"""
        import librosa

        rate, gap, limit = 16000, 1.0, 28.5
        clips = [librosa.load(str(path), sr=rate, mono=True)[0] for path in paths]
        start = 0
        while start < len(clips):
            parts, spans, position, end = [], [], 0.0, start
            while end < len(clips) and (end == start or position + len(clips[end]) / rate < limit):
                seconds = len(clips[end]) / rate
                spans.append((position, position + seconds))
                parts += [clips[end], np.zeros(int(gap * rate), dtype=np.float32)]
                position, end = position + seconds + gap, end + 1
            if end - start == 1:
                texts = [self.transcribe(paths[start], language)]
            else:
                texts = [""] * len(spans)
                segments, _ = self.model.transcribe(np.concatenate(parts), language=language, beam_size=5,
                                                    condition_on_previous_text=False, word_timestamps=True)
                for word in (word for segment in segments for word in segment.words):
                    middle = (word.start + word.end) / 2
                    nearest = min(range(len(spans)), key=lambda k: max(spans[k][0] - middle, middle - spans[k][1], 0))
                    texts[nearest] += word.word
            for offset, text in enumerate(texts):
                on_item(start + offset, text.strip())
            start = end

    def score_many(self, paths: list, references: list[str], language: str, on_item) -> None:
        """まとめて認識し、食い違った音声だけ1つずつ聞き直して、良いほうを採る。"""

        def finish(index: int, text: str) -> None:
            error = error_rate(references[index], text, language)
            if error > 0:
                again = self.transcribe(paths[index], language)
                again_error = error_rate(references[index], again, language)
                if again_error < error:
                    text, error = again, again_error
            on_item(index, text, round(error, 4))

        self.transcribe_many(paths, language, finish)


class SpeakerSimilarity:
    """合成モデル内部の話者埋め込みとは別系統（WeSpeaker ResNet34、VoxCeleb学習）で類似度を測る。"""

    def __init__(self):
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        path = MODELS / "wespeaker-resnet34-lm" / "voxceleb_resnet34_LM.onnx"
        self.session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])

    def embed(self, wav_path) -> np.ndarray:
        import librosa
        import torch
        import torchaudio.compliance.kaldi as kaldi

        audio, _ = librosa.load(str(wav_path), sr=16000, mono=True)
        feats = kaldi.fbank(torch.from_numpy(audio)[None] * 32768, num_mel_bins=80, frame_length=25, frame_shift=10,
                            sample_frequency=16000, window_type="hamming", dither=0.0)
        feats = (feats - feats.mean(0)).numpy()[None]
        vector = self.session.run(None, {self.session.get_inputs()[0].name: feats})[0][0]
        return vector / np.linalg.norm(vector)
