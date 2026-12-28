"""Irodori-TTS v5 Small（MIT）。日本語の読み方と抑揚だけを受け持つ。

出力の声質は音声変換部品（DACVAE）の限界で本人から離れるため、そのままは使わない。
gsv_runtime.Synthesizer.revoice で、本人の録音から学習したGPT-SoVITSの声に置き換える。
"""
from __future__ import annotations

import contextlib
import os
import sys
import types
from pathlib import Path

import numpy as np

from .paths import MODELS, THIRD_PARTY

SOURCE, CODEC_SOURCE = THIRD_PARTY / "Irodori-TTS", THIRD_PARTY / "dacvae"
WEIGHTS = MODELS / "irodori" / "model.safetensors"
CODEC = MODELS / "dacvae" / "weights.pth"
STEPS = 20  # 40回と比べて差がなく、時間は半分
_ready = False


def available() -> bool:
    return SOURCE.is_dir() and CODEC_SOURCE.is_dir() and WEIGHTS.is_file() and CODEC.is_file()


def halve(source: Path, target: Path) -> None:
    """配布元の単精度の重みを半精度で保存し直す（4.7GB→2.4GB。RAM 8GBで読み込めるようにするため）。"""
    from safetensors import safe_open
    from safetensors.torch import save_file

    with safe_open(str(source), "pt") as file:
        tensors = {}
        for key in file.keys():
            tensor = file.get_tensor(key)
            tensors[key] = tensor.half() if tensor.is_floating_point() else tensor.clone()
        metadata = file.metadata()
    part = target.with_suffix(".part")
    save_file(tensors, str(part), metadata)
    os.replace(part, target)


def prepare() -> None:
    """上流はtransformers 5を前提とする。本体と同じ4系で動くよう、名前の違う3か所だけを橋渡しする。"""
    global _ready
    if _ready:
        return
    if not available():
        raise FileNotFoundError("Irodori-TTSのファイルがありません。setup.ps1 をもう一度実行してください。")
    os.environ["HF_HUB_OFFLINE"] = "1"
    for path in (Path(__file__).parent / "shims", CODEC_SOURCE, SOURCE):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))
    import transformers
    from transformers.modeling_utils import no_init_weights

    if int(transformers.__version__.split(".")[0]) < 5:
        module = types.ModuleType("transformers.initialization")
        module.no_init_weights = no_init_weights
        sys.modules["transformers.initialization"] = module
    _ready = True


@contextlib.contextmanager
def _tokenizer():
    """読み込みの間だけ、transformers 5の書式の辞書を4系で読めるようにする。"""
    import transformers

    if int(transformers.__version__.split(".")[0]) >= 5:
        yield
        return

    class Tokenizer(transformers.PreTrainedTokenizerFast):
        def add_special_tokens(self, tokens, replace_extra_special_tokens=True, **options):
            tokens = {{"extra_special_tokens": "additional_special_tokens"}.get(k, k): v for k, v in tokens.items()}
            options.setdefault("replace_additional_special_tokens", replace_extra_special_tokens)
            return super().add_special_tokens(tokens, **options)

    auto = transformers.AutoTokenizer
    original = auto.__dict__["from_pretrained"]
    auto.from_pretrained = staticmethod(lambda path, **_: Tokenizer.from_pretrained(path, extra_special_tokens={}))
    try:
        yield
    finally:
        auto.from_pretrained = original


class Reader:
    def __init__(self, device: str = "cuda"):
        prepare()
        from irodori_tts.inference_runtime import InferenceRuntime, RuntimeKey

        gpu = device != "cpu"
        key = RuntimeKey(checkpoint=str(WEIGHTS), model_device=device, codec_device=device, codec_repo=str(CODEC),
                         model_precision="fp16" if gpu else "fp32", low_vram=gpu, pin_memory=False)
        with _tokenizer():
            self.runtime = InferenceRuntime.from_key(key)
        self.adapter, self._originals = None, {}

    def adapt(self, path: Path | None) -> None:
        """本人の話し方を覚えた差分を重みに足す。Noneなら配布元のままに戻す。"""
        if path == self.adapter:
            return
        import torch
        from safetensors.torch import load_file

        parameters = dict(self.runtime.model.named_parameters())
        with torch.no_grad():
            for name, original in self._originals.items():
                parameters[name].data.copy_(original)
            self._originals, self.adapter = {}, None
            if path is None:
                return
            state = load_file(str(path))
            for key, value in state.items():
                if key.endswith(".down"):
                    name = key[: -len(".down")] + ".weight"
                    change = (state[key[: -len("down")] + "up"].float() @ value.float()) * float(state["scale"])
                    target = parameters[name].float() + change.to(parameters[name].device)
                elif key in parameters:
                    name, target = key, value
                else:
                    continue
                self._originals[name] = parameters[name].detach().clone()
                parameters[name].data.copy_(target)
        self.adapter = path

    def read(self, text: str, references: list, seed: int = 1, pace: float = 1.0, adapter: Path | None = None) -> tuple[int, np.ndarray]:
        """paceは長さの倍率（小さいほど速い）。"""
        from irodori_tts.request import SamplingRequest

        self.adapt(adapter)
        result = self.runtime.synthesize(SamplingRequest(
            text=text, ref_wavs=[str(p) for p in references], seed=seed, num_steps=STEPS, duration_scale=pace), log_fn=None)
        return result.sample_rate, result.audio.float().cpu().numpy().reshape(-1)
