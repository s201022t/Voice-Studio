"""別のモデルが読んだ音声を、本人の声質（GPT-SoVITSのSoVITS）で話し直す部分だけを取り出したもの。

GPT-SoVITS全体を読み込むと、使わないモデルと部品で起動に2分前後かかる。計算の中身は上流と同じ。
録音から取り出す声の特徴は保存しておき、次の起動では作り直さない。
"""
from __future__ import annotations

import contextlib
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from .irodori import feature_file, fold_weight_norm, light_compiler, light_transformers, save_feature, stand_in, tune_gpu


def _light_imports() -> None:
    """SoVITSとHuBERTが実際には使わない重い部品を読み込ませない。"""
    if "TTS_infer_pack.TTS" in sys.modules:
        return
    if "f5_tts.model" not in sys.modules:  # v3以降の声質モデルだけが使う
        package, model = types.ModuleType("f5_tts"), types.ModuleType("f5_tts.model")
        model.DiT, package.model = None, model
        sys.modules.update({"f5_tts": package, "f5_tts.model": model})
    light_transformers()
    with stand_in({"torch._dynamo": light_compiler()}):
        import einops._torch_specific  # noqa: F401


def _load_hubert(folder: Path):
    """from_pretrainedと同じモデル。仮の入れ物を経由しないので、torchのコンパイラを読み込まずに済む。"""
    import torch
    from transformers import HubertConfig, HubertModel
    from transformers.modeling_utils import no_init_weights
    from transformers.models.hubert import modeling_hubert

    modeling_hubert.is_fsdp_managed_module = lambda module: False  # 複数GPUでの学習用の確認。確認だけで数秒かかる

    with no_init_weights():
        model = HubertModel(HubertConfig.from_pretrained(str(folder), local_files_only=True))
    state = torch.load(folder / "pytorch_model.bin", map_location="cpu", weights_only=True, mmap=True)
    renamed = {name.replace("conv.weight_g", "conv.parametrizations.weight.original0").replace("conv.weight_v", "conv.parametrizations.weight.original1"): value
               for name, value in state.items()}
    missing = [name for name in model.load_state_dict(renamed, strict=False).missing_keys if name != "masked_spec_embed"]  # 学習時だけ使う値
    if missing:
        raise RuntimeError(f"音声の特徴を取り出すモデルの重みが足りません: {missing[:3]}")
    return model


class Voicer:
    def __init__(self, s2: Path, device: str = "cuda", half: bool = True):
        from . import gsv_runtime

        gsv_runtime.prepare()
        _light_imports()
        import torch
        tune_gpu(device)
        self.device, self.half = device, half and device != "cpu"
        hubert = _load_hubert(gsv_runtime.HUBERT).eval().to(device)
        self.hubert = hubert.half() if self.half else hubert
        self.load(s2)
        self._torch = torch

    @classmethod
    def around(cls, tts) -> "Voicer":
        """読み込み済みのGPT-SoVITSの重みを共用する（学習と自動改善で使う）。"""
        import torch

        self = cls.__new__(cls)
        self.device, self.half, self._torch = tts.configs.device, tts.configs.is_half, torch
        self.hubert, self.model, self.rate = tts.cnhuhbert_model.model, tts.vits_model, tts.configs.sampling_rate
        self.s2, self.data, self._voices = Path(tts.configs.vits_weights_path), tts.configs, {}
        return self

    def load(self, s2: Path) -> None:
        from module.models import SynthesizerTrn
        from process_ckpt import load_sovits_new

        saved = load_sovits_new(str(s2))
        config = saved["config"]
        settings = dict(config["model"], semantic_frame_rate="25hz", version="v2ProPlus")
        data = config["data"]
        model = SynthesizerTrn(data["filter_length"] // 2 + 1, config["train"]["segment_size"] // data["hop_length"], n_speakers=data["n_speakers"], **settings)
        del model.enc_q  # 学習だけで使う
        missing = [name for name in model.load_state_dict(saved["weight"], strict=False).missing_keys]
        if missing:
            raise RuntimeError(f"声質の重みが足りません: {missing[:3]}")
        model = model.eval().to(self.device)
        fold_weight_norm(model)
        self.model, self.rate = model.half() if self.half else model, data["sampling_rate"]
        self.s2, self._voices = Path(s2), {}
        self.data = SimpleNamespace(device=self.device, is_half=self.half, sampling_rate=data["sampling_rate"], filter_length=data["filter_length"],
                                    hop_length=data["hop_length"], win_length=data["win_length"])

    def voice(self, references: list):
        """手本の録音から取り出した声の特徴（録音ごとの特徴の平均）。"""
        key = tuple(str(path) for path in references)
        if key not in self._voices:
            file = feature_file("voice", [*references, self.s2], self.half)
            value = None
            if file.is_file():
                with contextlib.suppress(Exception):  # 壊れていたら作り直す
                    value = self._torch.load(file, weights_only=True, map_location=self.device)
            if value is None:
                value = self._extract(references)
                save_feature(value.cpu().clone(), file)
            self._voices[key] = value.to(self.device)
        return self._voices[key]

    def _extract(self, references: list):
        from . import gsv_runtime

        torch, model = self._torch, self.model
        gsv_runtime.speaker_module()
        from module import commons
        from sv import SV
        from TTS_infer_pack.TTS import TTS

        tool, speaker, values = SimpleNamespace(configs=self.data, is_v2pro=True, prompt_cache={}), SV(self.device, self.half), []
        with torch.no_grad():
            for path in references:
                spec, wave = TTS._get_ref_spec(tool, str(path))
                mask = commons.sequence_mask(torch.LongTensor([spec.size(2)]).to(self.device), spec.size(2)).unsqueeze(1).to(spec.dtype)
                values.append(model.prelu(model.ref_enc(spec[:, :704] * mask, mask) + model.sv_emb(speaker.compute_embedding3(wave)).unsqueeze(-1)))
            return torch.stack(values, 0).mean(0)

    def speak(self, audio: np.ndarray, rate: int, phones: list, references: list) -> tuple[int, np.ndarray]:
        """上流は乱数で揺らぎを足すが、値によって声の似方が変わる。足さないほうが、似方と自然さの推定が日英とも高く安定した。"""
        import soxr
        import torch.nn.functional as F

        torch, model = self._torch, self.model
        wave = soxr.resample(audio, rate, 16000, quality="soxr_hq")
        wave = wave / max(1e-6, float(np.abs(wave).max())) * 0.6
        wave = np.concatenate([wave, np.zeros(4800, np.float32)]).astype(np.float32)
        voice = self.voice(references)
        with torch.no_grad():
            wave = torch.from_numpy(wave)[None].to(self.device)
            hidden = self.hubert(wave.half() if self.half else wave)["last_hidden_state"].transpose(1, 2)
            codes = model.extract_latent(hidden)[:, :1]
            text = torch.LongTensor(phones).to(self.device)[None]
            lengths = torch.LongTensor([codes.size(2) * 2]).to(self.device)
            quantized = F.interpolate(model.quantizer.decode(codes), size=codes.size(2) * 2, mode="nearest")
            _, mean, _, mask, _, _ = model.enc_p(quantized, lengths, text, torch.LongTensor([text.size(-1)]).to(self.device),
                                                         model.ge_to512(voice.transpose(2, 1)).transpose(2, 1), 1)
            latent = model.flow(mean, mask, g=voice, reverse=True)
            voiced = model.dec(latent * mask, g=voice)[0, 0].float().cpu().numpy()
        return self.rate, voiced / max(1.0, float(np.abs(voiced).max()))


def phonemes(text: str, language: str) -> list[int]:
    """上流のTextPreprocessorと同じ区切り方で、文を音素の番号にする。"""
    import re

    if language == "en" or re.search("[A-Za-z]", text):  # nltkが、使わない統計の機能のためにscipyなどを読み込むのを避ける
        with stand_in({"scipy": None, "sklearn": None, "matplotlib": None}):
            import nltk  # noqa: F401
    from text import cleaned_text_to_sequence
    from text.cleaner import clean_text

    from .lang_segmenter import LangSegmenter

    text = re.sub(r" {2,}", " ", text)
    if language == "en":
        parts = [["en", text]]
    else:
        parts = []
        for piece in LangSegmenter.getTexts(text):
            if parts and parts[-1][0] == piece["lang"]:
                parts[-1][1] += piece["text"]
            else:
                parts.append([piece["lang"], piece["text"]])
    phones = [i for lang, part in parts for i in cleaned_text_to_sequence(clean_text(part, lang, "v2")[0], "v2")]
    return phones if len(phones) >= 6 or text.startswith(".") else phonemes("." + text, language)
