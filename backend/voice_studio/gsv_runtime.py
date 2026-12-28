"""GPT-SoVITS v2ProPlus を日本語・英語だけに絞って読み込む薄いラッパー。

RAM 8GB / VRAM 4GB の実機で動かすため、中国語でしか使われない
chinese-roberta（約650MB）は読み込まない。日本語と英語のBERT特徴は
上流の実装でもゼロベクトルなので、音質への影響はない。
"""
from __future__ import annotations

import contextlib
import os
import sys
import time
from pathlib import Path

import numpy as np

from . import speech_check
from .paths import CACHE, ENGINE_SRC, GSV_MODELS
from .reading import fix_reading

VERSION = "v2ProPlus"
S1_BASE = GSV_MODELS / "s1v3.ckpt"
S2G_BASE = GSV_MODELS / "v2Pro" / "s2Gv2ProPlus.pth"
S2D_BASE = GSV_MODELS / "v2Pro" / "s2Dv2ProPlus.pth"
SV_BASE = GSV_MODELS / "sv" / "pretrained_eres2netv2w24s4ep4.ckpt"
HUBERT = GSV_MODELS / "chinese-hubert-base"
LANGUAGES = {"ja": "ja", "en": "en"}

# 声が出ないまま終わることが約7%ある。検査で見つけたら種を変えて作り直す。
SEEDS = (1234, 7, 21, 42)
PAUSE_SEC = 0.25

_ready = False


def prepare() -> None:
    """上流コードのimportに必要な環境を整える。プロセスのcwdが変わる点に注意。"""
    global _ready
    if _ready:
        return
    if not ENGINE_SRC.is_dir():
        raise FileNotFoundError("GPT-SoVITS本体がありません。setup.ps1 をもう一度実行してください。")
    for path in (S1_BASE, S2G_BASE, SV_BASE, HUBERT / "pytorch_model.bin"):
        if not path.is_file():
            raise FileNotFoundError(f"モデルのファイルがありません（{path.name}）。setup.ps1 をもう一度実行してください。")
    os.environ["version"] = VERSION
    os.environ["language"] = "en_US"
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["CUDAGraph"] = "0"
    os.environ.setdefault("NLTK_DATA", str(CACHE.parent / "models" / "nltk_data"))
    os.chdir(ENGINE_SRC)
    shims = Path(__file__).parent / "shims"
    for path in (ENGINE_SRC / "GPT_SoVITS" / "eres2net", ENGINE_SRC / "GPT_SoVITS", ENGINE_SRC, shims):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))
    from . import lang_segmenter

    sys.modules["text.LangSegmenter"] = lang_segmenter
    _ready = True


def speaker_module():
    """話者埋め込みモジュール。GTX 900系(SM_52)は半精度FFTに非対応なので、特徴抽出だけ単精度で行う。"""
    prepare()
    import kaldi
    import sv
    import torch

    def compute_embedding3(self, wav):
        with torch.no_grad():
            feats = torch.stack(
                [kaldi.fbank(w.float()[None], num_mel_bins=80, sample_frequency=16000, dither=0) for w in wav]
            )
            return self.embedding_model.forward3(feats.half() if self.is_half else feats)

    sv.sv_path = str(SV_BASE)
    sv.SV.compute_embedding3 = compute_embedding3
    return sv


class Synthesizer:
    def __init__(self, device: str = "cuda", half: bool = True, s1: Path | None = None, s2: Path | None = None):
        prepare()
        from TTS_infer_pack import TTS as tts_module

        speaker_module()
        tts_module.TTS_Config.save_configs = lambda self, path=None: None
        tts_module.TTS.init_bert_weights = lambda self, base_path: None
        # 上流は既定値の存在確認にも相対パスを使うので、実際に使うものを明示する。
        config = tts_module.TTS_Config(
            {
                "custom": {
                    "device": device,
                    "is_half": half and device != "cpu",
                    "version": VERSION,
                    "t2s_weights_path": str(s1 or S1_BASE),
                    "vits_weights_path": str(s2 or S2G_BASE),
                    "cnhuhbert_base_path": str(HUBERT),
                    "bert_base_path": str(HUBERT),
                }
            }
        )
        self.tts = tts_module.TTS(config)
        self._references: dict = {}
        self.reader = None

    def synthesize(self, text: str, language: str, ref_wav: Path, ref_text: str, ref_language: str, check: bool = True, reader: dict | None = None, **options):
        """readerを渡すと、読み方と抑揚をIrodori-TTSに任せ、声質だけをこのモデルで作る。"""
        if language not in LANGUAGES or ref_language not in LANGUAGES:
            raise ValueError("対応言語は日本語(ja)と英語(en)のみです。")
        if not text.strip():
            raise ValueError("読み上げる文を入力してください。")
        request = {
            "text_lang": LANGUAGES[language],
            "ref_audio_path": str(ref_wav),
            "prompt_text": ref_text,
            "prompt_lang": LANGUAGES[ref_language],
            "text_split_method": "cut0",
            "batch_size": 1,
            **options,
        }
        seeds = [options["seed"]] if "seed" in options else list(SEEDS)
        if check and "seed" in options:
            seeds += [seed for seed in SEEDS if seed != options["seed"]]
        started, parts, self.doubtful = time.perf_counter(), [], []
        sentences = speech_check.split_sentences(text, language) or [text]
        for index, sentence in enumerate(sentences):
            best = None
            for seed in seeds if check else seeds[:1]:
                if reader:
                    rate, audio = self._read(sentence, language, seed, ref_wav, reader)
                else:
                    rate, audio = self._run({**request, "text": fix_reading(sentence, language), "seed": seed})
                result = speech_check.measure(audio, rate, sentence, language)
                score = speech_check.badness(result, language)
                if best is None or score < best[0]:
                    best = (score, audio, result["end"])
                if score == 0:
                    break
            score, audio, end = best
            if score:
                self.doubtful.append(sentence)
            if index < len(sentences) - 1 and end:
                audio = audio[: end + int(rate * 0.2)].copy()  # 文末の余韻を残し、間を一定にする
                fade = min(len(audio), int(rate * 0.02))
                audio[-fade:] *= np.linspace(1, 0, fade, dtype=np.float32)
                audio = np.concatenate([audio, np.zeros(int(rate * PAUSE_SEC), dtype=np.float32)])
            parts.append(audio)
        return rate, speech_check.level(np.concatenate(parts), rate), time.perf_counter() - started

    def load_reader(self) -> None:
        if self.reader is None:
            from .irodori import Reader

            self.reader = Reader("cuda" if self.tts.configs.is_half else "cpu")

    def _read(self, sentence: str, language: str, seed: int, ref_wav, reader: dict) -> tuple[int, np.ndarray]:
        self.load_reader()
        rate, audio = self.reader.read(fix_reading(sentence, language), reader["style"], seed, pace=reader["pace"], adapter=reader["adapter"])
        return self.revoice(audio, rate, sentence, language, [ref_wav, *reader["timbre"]])

    def revoice(self, audio: np.ndarray, rate: int, text: str, language: str, references: list) -> tuple[int, np.ndarray]:
        """別のモデルが読んだ音声を、読み方はそのままに、いま読み込んでいる声質の重みで話し直す。"""
        import librosa
        import torch

        wave = librosa.resample(audio, orig_sr=rate, target_sr=16000)
        wave = wave / max(1e-6, float(np.abs(wave).max())) * 0.6
        wave = np.concatenate([wave, np.zeros(4800, np.float32)]).astype(np.float32)
        tts = self.tts
        specs = [self._reference(path) for path in references]
        with torch.no_grad(), contextlib.redirect_stdout(sys.stderr):
            wave = torch.from_numpy(wave)[None].to(tts.configs.device)
            hidden = tts.cnhuhbert_model.model(wave.half() if tts.configs.is_half else wave)["last_hidden_state"].transpose(1, 2)
            codes = tts.vits_model.extract_latent(hidden)[:, :1]
            phones = tts.text_preprocessor.segment_and_extract_feature_for_text(fix_reading(text, language), LANGUAGES[language], "v2")[0]
            voiced = tts.vits_model.decode(codes, torch.LongTensor(phones).to(tts.configs.device)[None], [s for s, _ in specs],
                                           noise_scale=0.5, sv_emb=[v for _, v in specs])[0, 0].float().cpu().numpy()
        return tts.configs.sampling_rate, voiced / max(1.0, float(np.abs(voiced).max()))

    def _reference(self, path) -> tuple:
        key = str(path)
        if key not in self._references:
            spec, wave = self.tts._get_ref_spec(key)
            self._references[key] = (spec, self.tts.sv_model.compute_embedding3(wave))
        return self._references[key]

    def _run(self, request: dict) -> tuple[int, np.ndarray]:
        with contextlib.redirect_stdout(sys.stderr):
            chunks = list(self.tts.run(request))
        rate = chunks[0][0]
        audio = np.concatenate([chunk for _, chunk in chunks])
        if audio.dtype != np.float32:
            audio = audio.astype(np.float32) / 32768.0
        return rate, audio
