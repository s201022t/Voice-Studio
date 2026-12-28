"""DACVAE（Irodori-TTSの音声変換部品）が読み込むdescript-audiotoolsの最小限の代わり。

本物は録音・描画・配布用の依存を多数連れてくるが、使うのは重みの読み込みと、手本の音量をそろえる処理だけ。
"""
import torchaudio

from . import ml  # noqa: F401


class AudioSignal:
    def __init__(self, audio_data, sample_rate: int):
        self.audio_data, self.sample_rate = audio_data, sample_rate

    def normalize(self, db: float):
        """ITU-R BS.1770-4の大きさ（LUFS）を指定の値にそろえる。"""
        now = torchaudio.functional.loudness(self.audio_data.float().cpu(), self.sample_rate).clamp(min=-70)
        self.audio_data = self.audio_data * (10 ** ((db - now) / 20)).to(self.audio_data.device)[:, None, None]
        return self

    def ensure_max_of_audio(self, limit: float = 1.0):
        peak = float(self.audio_data.abs().max())
        self.audio_data = self.audio_data * (limit / peak) if peak > limit else self.audio_data
        return self


class STFTParams:
    def __init__(self, *args, **kwargs):
        raise NotImplementedError("このアプリでは使わない機能です。")
