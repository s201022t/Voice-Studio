"""Irodori-TTS v5 Small（MIT）。日本語の読み方と抑揚だけを受け持つ。

出力の声質は音声変換部品（DACVAE）の限界で本人から離れるため、そのままは使わない。
gsv_runtime.Synthesizer.revoice で、本人の録音から学習したGPT-SoVITSの声に置き換える。
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
import sys
import types
from pathlib import Path

import numpy as np

from .paths import LOCAL_DATA, MODELS, THIRD_PARTY

SOURCE, CODEC_SOURCE = THIRD_PARTY / "Irodori-TTS", THIRD_PARTY / "dacvae"
WEIGHTS = MODELS / "irodori" / "model.safetensors"
CODEC = MODELS / "dacvae" / "weights.pth"
STEPS = 20  # 40回と比べて差がなく、時間は半分
DECODE_FRAMES, DECODE_MARGIN = 40, 8  # 1コマは約40ミリ秒。前後8コマで一括の結果と差がなくなる
_ready = False


def available() -> bool:
    return SOURCE.is_dir() and CODEC_SOURCE.is_dir() and WEIGHTS.is_file() and CODEC.is_file()


def feature_file(kind: str, sources: list, options) -> Path:
    """録音から作った特徴の保存先。元のファイルの場所、大きさ、更新時刻、設定のどれかが変われば変わる。"""
    marks = [(Path(p).name, Path(p).stat().st_size, Path(p).stat().st_mtime_ns) for p in sources]
    return LOCAL_DATA / "cache" / f"{kind}_{hashlib.sha256(repr((marks, options)).encode()).hexdigest()[:24]}.pt"


def save_feature(value, file: Path) -> None:
    import torch

    file.parent.mkdir(parents=True, exist_ok=True)
    part = file.with_suffix(f".{os.getpid()}.part")
    torch.save(value, part)
    os.replace(part, file)


@contextlib.contextmanager
def stand_in(modules: dict):
    """読み込みの間だけ、重い部品を代わりのもの（Noneなら「無い」扱い）に置き換える。読み込み済みなら何もしない。"""
    modules = {name: module for name, module in modules.items() if name not in sys.modules}
    owners = {}
    for name, module in modules.items():
        sys.modules[name] = module
        parent, _, child = name.rpartition(".")
        if module is not None and parent in sys.modules and not hasattr(sys.modules[parent], child):
            setattr(sys.modules[parent], child, module)
            owners[name] = sys.modules[parent], child
    try:
        yield
    finally:
        for name in modules:
            sys.modules.pop(name, None)
        for owner, child in owners.values():
            if hasattr(owner, child):
                delattr(owner, child)


def light_compiler():
    """torchのコンパイラ（torch._dynamo）の代わり。使わないのに、登録の宣言のためだけに読み込まれて数秒から数十秒かかる。"""
    import types

    def same(function=None, *_, **__):
        return function if function is not None else same

    module = types.ModuleType("torch._dynamo")
    module.allow_in_graph = module.disable = module.disallow_in_graph = same
    return module


def _light_checkpoint():
    """torch.utils.checkpointの代わり。学習で使われたときだけ本物を読み込む。"""
    import types

    import torch.utils

    def checkpoint(*args, **options):
        from torch.utils.checkpoint import checkpoint as real

        return real(*args, **options)

    module = types.ModuleType("torch.utils.checkpoint")
    module.checkpoint = checkpoint
    return module


def light_transformers() -> None:
    """読み上げでは使わない機能のために、transformersが重い部品（sklearn、torchのコンパイラ）を読み込むのを避ける。"""
    if "transformers.modeling_layers" in sys.modules:
        return
    from transformers import utils
    from transformers.utils import import_utils

    for name in ("_librosa_available", "_sklearn_available", "_scipy_available"):
        setattr(import_utils, name, False)
    flex, newer = import_utils.is_torch_flex_attn_available, import_utils.is_torch_greater_or_equal
    import_utils.is_torch_flex_attn_available = utils.is_torch_flex_attn_available = lambda: False
    # マスクの作り方が、結果の同じ旧版用の関数になる。
    import_utils.is_torch_greater_or_equal = lambda version, **options: version != "2.6" and newer(version, **options)
    try:
        with stand_in({"torch._dynamo": light_compiler(), "torch.utils.checkpoint": _light_checkpoint()}):
            import transformers.masking_utils
            import transformers.modeling_layers  # noqa: F401
    finally:
        import_utils.is_torch_flex_attn_available = utils.is_torch_flex_attn_available = flex
        import_utils.is_torch_greater_or_equal = newer


def tune_gpu(device: str) -> None:
    """GTX 900系では、省メモリ版の注意機構の計算が半精度で極端に遅い（読み方の生成全体で約1.9倍）。通常版にする。"""
    import torch

    if device == "cpu":
        return
    if torch.cuda.get_device_capability()[0] < 7:
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        torch.backends.cuda.enable_flash_sdp(False)
    # 確保しすぎた領域が通常のメモリへあふれると遅くなる。上限に達したら、先に使い終えた領域を返させる。
    torch.cuda.set_per_process_memory_fraction(0.88)


def fold_weight_norm(module) -> None:
    """学習用に大きさと向きへ分けてある重みを、計算後の1つにまとめる。結果は同じで、VRAMの二重の消費がなくなる。"""
    import torch

    for part in module.modules():
        if hasattr(part, "weight_g"):
            torch.nn.utils.remove_weight_norm(part)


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


# 声の説明文と、続きの音声を受け取る部品。どちらも使わないので読み込まない（全体の約3割、750MB）。
UNUSED = ("pretrained_caption_backbone", "caption_encoder", "caption_norm", "style_encoder", "style_norm", "prefix_encoder", "prefix_norm")
_DTYPES = {"F16": "float16", "F32": "float32", "BF16": "bfloat16", "I64": "int64", "I32": "int32", "BOOL": "bool", "I8": "int8", "U8": "uint8"}


def _header(file) -> tuple[dict, int]:
    size = int.from_bytes(file.read(8), "little")
    return json.loads(file.read(size)), 8 + size


def read_weights(path: Path, wanted, device: str = "cpu") -> dict:
    """必要な重みだけを、ファイルの並び順に読んでdeviceへ置く。HDDでの読み直しと、RAMの二重の消費を避ける。"""
    import torch

    tensors = {}
    with path.open("rb", buffering=0) as file:
        header, start = _header(file)
        for name, entry in sorted(((n, e) for n, e in header.items() if n != "__metadata__" and wanted(n)), key=lambda item: item[1]["data_offsets"][0]):
            begin, end = entry["data_offsets"]
            raw = torch.empty(end - begin, dtype=torch.uint8)
            view, done = memoryview(raw.numpy()), 0
            file.seek(start + begin)
            while done < end - begin:
                count = file.readinto(view[done:])
                if not count:
                    raise OSError(f"モデルのファイルが途中で切れています（{path.name}）。setup.ps1 をもう一度実行してください。")
                done += count
            tensors[name] = raw.view(getattr(torch, _DTYPES[entry["dtype"]])).reshape(entry["shape"]).to(device)
    return tensors


@contextlib.contextmanager
def _light_build():
    """重みの入れ物に実メモリを割り当てず、起動が遅いだけのtorch.compileも使わずに、モデルを組み立てる。"""
    import torch
    from transformers.modeling_utils import TORCH_INIT_FUNCTIONS

    register, compile_ = torch.nn.Module.register_parameter, torch.compile
    fills = {name: value for name, value in vars(torch.nn.init).items() if name.endswith("_") and not name.startswith("_") and callable(value)}

    def on_meta(module, name, parameter):
        register(module, name, parameter)
        if parameter is not None:
            module._parameters[name] = torch.nn.Parameter(parameter.to("meta"), requires_grad=False)

    def plain(model=None, **_):
        return model if model is not None else (lambda function: function)

    torch.nn.Module.register_parameter, torch.compile = on_meta, plain
    kept = dict(TORCH_INIT_FUNCTIONS)  # transformersは組み立ての途中で、ここにある関数へ戻す
    for name in fills:  # すぐに重みを入れるので、乱数で埋めない
        setattr(torch.nn.init, name, lambda tensor, *_, **__: tensor)
    TORCH_INIT_FUNCTIONS.update({name: getattr(torch.nn.init, name) for name in kept if name in fills})
    try:
        yield
    finally:
        TORCH_INIT_FUNCTIONS.update(kept)
        for name, value in fills.items():
            setattr(torch.nn.init, name, value)
        torch.nn.Module.register_parameter, torch.compile = register, compile_


def _wanted(name: str) -> bool:
    return name.split(".")[0] not in UNUSED


@contextlib.contextmanager
def _light_loading(device: str):
    """上流の組み立て手順はそのまま使い、重みの読み込みとモデルの入れ物づくりだけを差し替える。"""
    import torch
    from irodori_tts import checkpoint, inference_runtime

    def build(loaded):
        with _light_build():
            model = checkpoint.TextToLatentRFDiT(checkpoint.read_v5_model_config(loaded.model_config),
                                                 pretrained_backbone_config=loaded.text_encoder_config, load_pretrained_backbone_weights=False)
            for name in UNUSED:
                setattr(model, name, torch.nn.Identity())
        model.load_state_dict(loaded.state, assign=True)
        return model

    originals = checkpoint.load_safetensors_state, inference_runtime.build_model
    checkpoint.load_safetensors_state, inference_runtime.build_model = lambda path: read_weights(Path(path), _wanted, device), build
    try:
        yield
    finally:
        checkpoint.load_safetensors_state, inference_runtime.build_model = originals


class Reader:
    def __init__(self, device: str = "cuda"):
        prepare()
        light_transformers()
        with stand_in({"torch.utils.checkpoint": _light_checkpoint()}):
            from irodori_tts.inference_runtime import InferenceRuntime, RuntimeKey

        gpu = device != "cpu"
        tune_gpu(device)
        # 使わない部品を外すとVRAMに収まるので、1文ごとにモデルを出し入れしない（low_vramを使わない）。
        key = RuntimeKey(checkpoint=str(WEIGHTS), model_device=device, codec_device=device, codec_repo=str(CODEC),
                         model_precision="fp16" if gpu else "fp32", low_vram=False, pin_memory=False)
        with _tokenizer(), _light_loading(device):
            self.runtime = InferenceRuntime.from_key(key)
        self.adapter, self._changed = None, []
        self._encode, self._decode = self.runtime._reference_wavs.encode, self.runtime.codec.decode_latent
        self.runtime.codec.decode_latent = self._decode_in_parts
        fold_weight_norm(self.runtime.codec.model)
        self.runtime._reference_wavs.encode = self._references

    def _decode_in_parts(self, latent):
        """長い音を一度に波形へ戻すとVRAMを1GB以上余分に使う。前後を重ねて分ければ、結果は同じで速い。"""
        import torch

        hop, count = self.runtime.codec.decode_hop_length, latent.shape[1]
        if count <= DECODE_FRAMES + DECODE_MARGIN:
            return self._decode(latent)
        parts = []
        for begin in range(0, count, DECODE_FRAMES):
            left, end = max(0, begin - DECODE_MARGIN), min(count, begin + DECODE_FRAMES)
            wave = self._decode(latent[:, left : min(count, end + DECODE_MARGIN)])
            parts.append(wave[..., (begin - left) * hop : (end - left) * hop])
        return torch.cat(parts, -1)

    def _references(self, codec, wav_paths: list, *, before_encode=None, **options):
        """手本の録音を変換した結果を保存し、次の起動で作り直さない。録音か設定が変われば別の名前になる。"""
        import torch

        file = feature_file("style", [*wav_paths, CODEC], options)
        if file.is_file():
            with contextlib.suppress(Exception):  # 壊れていたら作り直す
                return torch.load(file, weights_only=True), []
        latent, notes = self._encode(codec, wav_paths, before_encode=before_encode, **options)
        save_feature(latent.cpu().clone(), file)
        return latent, notes

    def adapt(self, path: Path | None) -> None:
        """本人の話し方を覚えた差分を重みに足す。Noneなら配布元のままに戻す。"""
        if path == self.adapter:
            return
        import torch
        from safetensors.torch import load_file

        parameters = dict(self.runtime.model.named_parameters())
        with torch.no_grad():
            changed = set(self._changed)
            if changed:  # 元の重みは控えを持たず、必要なときだけ読み直す
                for name, original in read_weights(WEIGHTS, changed.__contains__).items():
                    parameters[name].data.copy_(original)
            self._changed, self.adapter = [], None
            if path is None:
                return
            state = load_file(str(path))
            for key, value in state.items():
                if key.endswith(".down"):
                    name = key[: -len(".down")] + ".weight"
                    target = parameters[name]
                    change = (state[key[: -len("down")] + "up"].float() @ value.float()) * float(state["scale"])
                    target.data.copy_(target.float() + change.to(target.device))
                elif key in parameters:
                    name = key
                    parameters[name].data.copy_(value)
                else:
                    continue
                self._changed.append(name)
        self.adapter = path

    def read(self, text: str, references: list, seed: int = 1, pace: float = 1.0, adapter: Path | None = None) -> tuple[int, np.ndarray]:
        """paceは長さの倍率（小さいほど速い）。"""
        from irodori_tts.request import SamplingRequest

        self.adapt(adapter)
        result = self.runtime.synthesize(SamplingRequest(
            text=text, ref_wavs=[str(p) for p in references], seed=seed, num_steps=STEPS, duration_scale=pace), log_fn=None)
        return result.sample_rate, result.audio.float().cpu().numpy().reshape(-1)
