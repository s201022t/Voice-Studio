"""GPT-SoVITS v2ProPlus の重みを実際に更新する学習（学習種別C）。

4GB VRAM 向けに、上流の学習式を保ったまま次を変えている。
- 特徴量抽出、SoVITS学習、GPT学習を順番に行い、同時にGPUへ載せない
- DataLoaderワーカー（1つ数百MB）を使わず、同一プロセスで読む
- エポックではなくステップ数と時間の上限で止める
"""
from __future__ import annotations

import gc
import json
import os
import random
import time
from pathlib import Path

import numpy as np

from .gsv_runtime import HUBERT, S1_BASE, S2D_BASE, S2G_BASE, VERSION, prepare, speaker_module
from .paths import ENGINE_SRC

SR = 32000


def _atomic_save(obj, path: Path) -> None:
    import torch

    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


class Stopped(Exception):
    """利用者の停止要求。直前の状態はチェックポイントに保存済み。"""


class Checkpoint:
    """学習の途中状態を1ファイルに原子的に保存する。設定やデータが変わったら使わない。"""

    def __init__(self, path: Path | None, fingerprint: str = "", every_seconds: float = 180, should_stop=lambda: False):
        self.path, self.fingerprint, self.every, self.should_stop = path, fingerprint, every_seconds, should_stop
        self.saved_at = time.monotonic()

    def load(self):
        import torch

        if not self.path or not self.path.is_file():
            return None
        try:
            state = torch.load(self.path, map_location="cpu", weights_only=False)
        except Exception:  # 壊れた途中状態は捨てて最初から学習する
            return None
        return state if state.get("fingerprint") == self.fingerprint else None

    def tick(self, make_state) -> None:
        stopping = self.should_stop()
        if self.path and (stopping or time.monotonic() - self.saved_at > self.every):
            self.path.parent.mkdir(parents=True, exist_ok=True)
            _atomic_save({"fingerprint": self.fingerprint, **make_state()}, self.path)
            self.saved_at = time.monotonic()
        if stopping:
            raise Stopped()

    def clear(self) -> None:
        if self.path:
            self.path.unlink(missing_ok=True)


def read_list(list_file: Path) -> list[dict]:
    items = []
    for line in Path(list_file).read_text(encoding="utf-8-sig").splitlines():
        if line.strip():
            name, _, language, text = line.split("|", 3)
            items.append({"wav": Path(list_file).parent / name, "language": language, "text": text})
    return items


def _hps() -> dict:
    hps = json.loads((ENGINE_SRC / "GPT_SoVITS/configs/s2v2ProPlus.json").read_text(encoding="utf-8"))
    hps["model"]["version"] = VERSION
    return hps


def _generator(hps: dict):
    from module.models import SynthesizerTrn

    return SynthesizerTrn(
        hps["data"]["filter_length"] // 2 + 1,
        hps["train"]["segment_size"] // hps["data"]["hop_length"],
        n_speakers=hps["data"]["n_speakers"],
        **hps["model"],
    )


def extract_features(items: list[dict], out_dir: Path, log=print, check_stop=lambda: None) -> list[Path]:
    """音声と台本から、音素・HuBERT・話者埋め込み・意味トークンを作る。"""
    prepare()
    import librosa
    import soundfile as sf
    import torch
    from feature_extractor.cnhubert import CNHubert
    from process_ckpt import load_sovits_new
    from text import cleaned_text_to_sequence
    from text.cleaner import clean_text

    out_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    half = device == "cuda"
    speaker = speaker_module().SV(device, half)
    hubert = CNHubert(str(HUBERT)).eval().to(device)
    hubert = hubert.half() if half else hubert
    vq = _generator(_hps())
    vq.load_state_dict(load_sovits_new(str(S2G_BASE))["weight"], strict=False)
    del vq.enc_p, vq.dec, vq.enc_q, vq.flow  # トークン化に不要な部分は載せない
    vq = vq.eval().to(device)

    outputs = []
    for index, item in enumerate(items, 1):
        check_stop()
        log({"stage": "features", "step": index, "steps": len(items)})
        target = out_dir / (item["wav"].stem + ".pt")
        outputs.append(target)
        if target.is_file():
            continue
        audio, rate = sf.read(item["wav"], dtype="float32", always_2d=True)
        audio = librosa.resample(audio.mean(axis=1), orig_sr=rate, target_sr=SR)
        peak = np.abs(audio).max()
        if peak < 1e-3:
            raise ValueError(f"無音の録音です: {item['wav'].name}")
        wav32 = audio / peak * 0.95 * 0.5 + audio * 0.5
        wav16 = librosa.resample(wav32 * 1145.14, orig_sr=SR, target_sr=16000)
        with torch.no_grad():
            tensor = torch.from_numpy(wav16)[None].to(device)
            ssl = hubert.model(tensor.half() if half else tensor)["last_hidden_state"].transpose(1, 2).float()
            if not torch.isfinite(ssl).all():
                raise FloatingPointError(f"特徴量が異常値になりました: {item['wav'].name}")
            codes = vq.extract_latent(ssl)[0, 0].cpu()
            wav16_unit = torch.from_numpy(librosa.resample(wav32, orig_sr=SR, target_sr=16000))[None].to(device)
            embedding = speaker.compute_embedding3(wav16_unit).float().cpu()
        phones, _, norm = clean_text(item["text"], item["language"], VERSION)
        _atomic_save(
            {
                "wav": torch.from_numpy((wav32 * 32767).clip(-32768, 32767).astype(np.int16)),
                "ssl": ssl.half().cpu(),
                "sv": embedding,
                "codes": codes,
                "phones": cleaned_text_to_sequence(phones, VERSION),
                "text": norm,
            },
            target,
        )
    del hubert, vq, speaker
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()
    return outputs


class _Batches:
    def __init__(self, features: list[Path], batch_size: int, seed: int = 1234):
        self.features, self.batch_size, self.random = list(features), batch_size, random.Random(seed)
        self.queue: list[Path] = []

    def next(self) -> list[dict]:
        import torch

        while len(self.queue) < self.batch_size:
            shuffled = self.features[:]
            self.random.shuffle(shuffled)
            self.queue += shuffled
        picked, self.queue = self.queue[: self.batch_size], self.queue[self.batch_size :]
        return [torch.load(path, map_location="cpu", weights_only=True) for path in picked]

    def state(self) -> dict:
        return {"queue": [p.name for p in self.queue], "random": self.random.getstate()}

    def restore(self, state: dict) -> None:
        by_name = {p.name: p for p in self.features}
        self.queue = [by_name[n] for n in state["queue"] if n in by_name]
        self.random.setstate(state["random"])


def fit_sovits(features: list[Path], out_path: Path, steps: int, batch_size: int = 1, max_seconds: float = 1e9,
               lr: float = 1e-4, log=print, checkpoint: Checkpoint | None = None, snapshots: dict[int, Path] | None = None) -> dict:
    prepare()
    import torch
    import torch.nn.functional as F
    from module import commons
    from module.losses import discriminator_loss, feature_loss, generator_loss, kl_loss
    from module.mel_processing import mel_spectrogram_torch, spec_to_mel_torch, spectrogram_torch
    from module.models import MultiPeriodDiscriminator
    from process_ckpt import load_sovits_new, my_save2

    torch.manual_seed(1234)
    hps = _hps()
    d, t = hps["data"], hps["train"]
    net_g = _generator(hps)
    net_g.load_state_dict(load_sovits_new(str(S2G_BASE))["weight"], strict=False)
    net_d = MultiPeriodDiscriminator(hps["model"]["use_spectral_norm"], version=VERSION)
    net_d.load_state_dict(torch.load(S2D_BASE, map_location="cpu", weights_only=False)["weight"], strict=False)
    net_g, net_d = net_g.cuda().train(), net_d.cuda().train()
    # 学習データは一人分なので、2100万パラメータの話者射影は事前学習値のまま固定する（VRAM約250MB節約）。
    net_g.sv_emb.requires_grad_(False)
    before = {k: v.detach().float().cpu().clone() for k, v in net_g.state_dict().items() if k.startswith("dec.conv_pre")}

    slow = [*net_g.enc_p.text_embedding.parameters(), *net_g.enc_p.encoder_text.parameters(), *net_g.enc_p.mrte.parameters()]
    slow_ids = {id(p) for p in slow}
    base = [p for p in net_g.parameters() if p.requires_grad and id(p) not in slow_ids]
    options = {"betas": tuple(t["betas"]), "eps": t["eps"], "fused": True}
    optim_g = torch.optim.AdamW([{"params": base, "lr": lr}, {"params": slow, "lr": lr * t["text_low_lr_rate"]}], **options)
    optim_d = torch.optim.AdamW(net_d.parameters(), lr=lr, **options)
    scaler = torch.amp.GradScaler("cuda", init_scale=128)  # 既定の65536では最初の約9ステップの更新が飛ばされる（実測）
    # 専用VRAMを超えると共有メモリへあふれて数倍遅くなる。上限を設け、超えそうならキャッシュを解放させる。
    free, whole = torch.cuda.mem_get_info()
    torch.cuda.set_per_process_memory_fraction(min(1.0, (free + torch.cuda.memory_reserved()) * 0.97 / whole))
    batches = _Batches(features, batch_size)
    hop, segment = d["hop_length"], t["segment_size"]
    checkpoint = checkpoint or Checkpoint(None)
    history, first = [], 1
    resumed = checkpoint.load()
    if resumed:
        net_g.load_state_dict(resumed["g"])
        net_d.load_state_dict(resumed["d"])
        optim_g.load_state_dict(resumed["optim_g"])
        optim_d.load_state_dict(resumed["optim_d"])
        scaler.load_state_dict(resumed["scaler"])
        batches.restore(resumed["batches"])
        history, first = resumed["history"], resumed["step"] + 1
        log({"stage": "sovits", "step": first - 1, "steps": steps, "resumed": True})
        del resumed
        gc.collect()

    def export(path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        weight = {k: v.half().cpu() for k, v in net_g.state_dict().items() if "enc_q" not in k}
        my_save2({"weight": weight, "config": hps, "info": f"{len(history)}steps"}, str(tmp), VERSION)
        os.replace(tmp, path)

    started = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()

    for step in range(first, steps + 1):
        rows = []
        for item in batches.next():
            wav = item["wav"].float()[None] / 32768.0
            spec = spectrogram_torch(wav, d["filter_length"], d["sampling_rate"], hop, d["win_length"], center=False)[0]
            ssl = item["ssl"].float()[0]
            if ssl.shape[-1] != spec.shape[-1]:
                ssl = F.pad(ssl[None], (0, max(0, spec.shape[-1] - ssl.shape[-1])), mode="replicate")[0][:, : spec.shape[-1]]
            rows.append((ssl, spec, wav, torch.tensor(item["phones"]), item["sv"]))
        frames = 2 * (max(r[1].shape[1] for r in rows) // 2 + 1)
        text_max = max(len(r[3]) for r in rows)
        pad = lambda x, n: F.pad(x, (0, n - x.shape[-1]))  # noqa: E731
        ssl = torch.stack([pad(r[0], frames) for r in rows]).cuda()
        spec = torch.stack([pad(r[1], frames) for r in rows]).cuda()
        wav = torch.stack([pad(r[2], frames * hop) if r[2].shape[-1] < frames * hop else r[2][:, : frames * hop] for r in rows]).cuda()
        text = torch.stack([pad(r[3], text_max) for r in rows]).cuda()
        spec_len = torch.tensor([r[1].shape[1] for r in rows]).cuda()
        text_len = torch.tensor([len(r[3]) for r in rows]).cuda()
        sv_emb = torch.cat([r[4] for r in rows]).cuda()

        with torch.autocast("cuda", dtype=torch.float16):
            y_hat, kl_ssl, ids, _, z_mask, (z, z_p, m_p, logs_p, m_q, logs_q), _ = net_g(ssl, spec, spec_len, text, text_len, sv_emb)
            # GTX 900系は半精度のcuFFTに非対応なので、メル計算だけ単精度で行う。
            with torch.autocast("cuda", enabled=False):
                y_hat_mel = mel_spectrogram_torch(y_hat.squeeze(1).float(), d["filter_length"], d["n_mel_channels"],
                                                  d["sampling_rate"], hop, d["win_length"], d["mel_fmin"], d["mel_fmax"])
            mel = spec_to_mel_torch(spec, d["filter_length"], d["n_mel_channels"], d["sampling_rate"], d["mel_fmin"], d["mel_fmax"])
            y_mel = commons.slice_segments(mel, ids, segment // hop)
            real = commons.slice_segments(wav, ids * hop, segment)
            real_out, fake_out, _, _ = net_d(real, y_hat.detach())
        loss_d, _, _ = discriminator_loss([x.float() for x in real_out], [x.float() for x in fake_out])
        loss_d_value = loss_d.item()
        loss_d_scaled = scaler.scale(loss_d)
        del loss_d
        loss_d_scaled.backward()
        scaler.step(optim_d)
        optim_d.zero_grad(set_to_none=True)
        del real_out, fake_out, loss_d_scaled

        # 生成器の更新では識別器の勾配を使わないので、計算も保持もしない。
        net_d.requires_grad_(False)
        with torch.autocast("cuda", dtype=torch.float16):
            _, fake_out, fmap_r, fmap_g = net_d(real, y_hat)
        loss_mel = F.l1_loss(y_mel.float(), y_hat_mel.float()) * t["c_mel"]
        loss_kl = kl_loss(z_p.float(), logs_q.float(), m_p.float(), logs_p.float(), z_mask.float()) * t["c_kl"]
        loss_gen, _ = generator_loss([x.float() for x in fake_out])
        loss_g = loss_gen + feature_loss(fmap_r, fmap_g) + loss_mel + kl_ssl + loss_kl
        scaler.scale(loss_g).backward()
        scaler.step(optim_g)
        scale = scaler.get_scale()
        scaler.update()
        skipped = scaler.get_scale() < scale  # 勾配があふれた回は更新が飛ばされる
        optim_g.zero_grad(set_to_none=True)
        net_d.requires_grad_(True)

        if not torch.isfinite(loss_mel):
            raise FloatingPointError("SoVITS学習が発散しました。")
        history.append({"mel": loss_mel.item(), "kl": loss_kl.item(), "g": loss_g.item(), "d": loss_d_value, "skipped": skipped})
        if step % 20 == 0 or step == 1:
            log({"stage": "sovits", "step": step, "steps": steps, "ran": step - first + 1, "sec": round(time.perf_counter() - started, 1), **{k: round(v, 3) for k, v in history[-1].items() if k != "skipped"}})
        checkpoint.tick(lambda: {"g": net_g.state_dict(), "d": net_d.state_dict(), "optim_g": optim_g.state_dict(),
                                 "optim_d": optim_d.state_dict(), "scaler": scaler.state_dict(), "batches": batches.state(),
                                 "history": history, "step": step})
        if step in (snapshots or {}):
            export(snapshots[step])
        if time.perf_counter() - started > max_seconds:
            break

    seconds = time.perf_counter() - started
    state = net_g.state_dict()
    changed = max(float((state[k].float().cpu() - v).abs().max()) for k, v in before.items())
    export(out_path)
    result = {"steps": len(history), "seconds": round(seconds, 1), "sec_per_step": round(seconds / max(1, len(history) - first + 1), 3),
              "peak_vram_mb": round(torch.cuda.max_memory_allocated() / 1e6),
              "peak_vram_reserved_mb": round(torch.cuda.max_memory_reserved() / 1e6),
              "max_weight_change": changed, "skipped_updates": sum(h["skipped"] for h in history), "history": history}
    del net_g, net_d, optim_g, optim_d
    gc.collect()
    torch.cuda.empty_cache()
    return result


def fit_gpt(features: list[Path], out_path: Path, steps: int, accumulate: int = 4, max_seconds: float = 1e9, log=print,
            checkpoint: Checkpoint | None = None, snapshots: dict[int, Path] | None = None) -> dict:
    """1ステップ = accumulate文ぶんの勾配をためて1回更新。"""
    prepare()
    import torch
    from AR.models.t2s_lightning_module import Text2SemanticLightningModule
    from AR.modules.optim import ScaledAdam

    torch.manual_seed(1234)
    base = torch.load(S1_BASE, map_location="cpu", weights_only=False)
    module = Text2SemanticLightningModule(base["config"], "", is_train=False)
    module.load_state_dict(base["weight"])
    model = module.model.cuda().train()
    before = model.ar_predict_layer.weight.detach().float().cpu().clone()
    names = [[name for name, _ in model.named_parameters()]]
    optim = ScaledAdam(model.parameters(), lr=0.002, betas=(0.9, 0.95), clipping_scale=2.0, parameters_names=names,
                       show_dominant_parameters=False, clipping_update_period=1000)
    scaler = torch.amp.GradScaler("cuda", init_scale=64)  # 既定値では最初の10ステップの更新が飛ばされる（実測）
    batches = _Batches(features, 1)
    checkpoint = checkpoint or Checkpoint(None)
    history, first = [], 1
    resumed = checkpoint.load()
    if resumed:
        model.load_state_dict(resumed["model"])
        optim.load_state_dict(resumed["optim"])
        scaler.load_state_dict(resumed["scaler"])
        batches.restore(resumed["batches"])
        history, first = resumed["history"], resumed["step"] + 1
        log({"stage": "gpt", "step": first - 1, "steps": steps, "resumed": True})
        del resumed
        gc.collect()
    started = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()

    def export(path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        weight = {f"model.{k}": v.half().cpu() for k, v in model.state_dict().items()}
        _atomic_save({"weight": weight, "config": base["config"], "info": f"{len(history)}steps"}, path)

    skipped = 0
    for step in range(first, steps + 1):
        total = tokens = 0.0
        for _ in range(accumulate):
            item = batches.next()[0]
            phones = torch.tensor(item["phones"])[None].cuda()
            codes = item["codes"].long()[None].cuda()
            bert = torch.zeros(1, 1024, phones.shape[1], device="cuda")
            with torch.autocast("cuda", dtype=torch.float16):
                loss, _ = model.forward_old(phones, torch.tensor([phones.shape[1]]).cuda(), codes, torch.tensor([codes.shape[1]]).cuda(), bert)
            scaler.scale(loss).backward()
            total += loss.item()
            tokens += codes.shape[1] + 1
        if not np.isfinite(total):
            raise FloatingPointError("GPT学習が発散しました。")
        scaler.step(optim)
        scale = scaler.get_scale()
        scaler.update()
        skipped += scaler.get_scale() < scale
        optim.zero_grad(set_to_none=True)
        history.append(total / tokens)
        if step % 10 == 0 or step == 1:
            log({"stage": "gpt", "step": step, "steps": steps, "ran": step - first + 1, "sec": round(time.perf_counter() - started, 1), "loss_per_token": round(history[-1], 4)})
        checkpoint.tick(lambda: {"model": model.state_dict(), "optim": optim.state_dict(), "scaler": scaler.state_dict(),
                                 "batches": batches.state(), "history": history, "step": step})
        if step in (snapshots or {}):
            export(snapshots[step])
        if time.perf_counter() - started > max_seconds:
            break
    seconds = time.perf_counter() - started
    changed = float((model.ar_predict_layer.weight.detach().float().cpu() - before).abs().max())
    export(out_path)
    result = {"steps": len(history), "seconds": round(seconds, 1), "sec_per_step": round(seconds / max(1, len(history) - first + 1), 3),
              "peak_vram_mb": round(torch.cuda.max_memory_allocated() / 1e6),
              "peak_vram_reserved_mb": round(torch.cuda.max_memory_reserved() / 1e6),
              "max_weight_change": changed, "skipped_updates": skipped, "last_scale": scaler.get_scale(), "history": history}
    del model, module, optim
    gc.collect()
    torch.cuda.empty_cache()
    return result
