"""Irodori-TTSに本人の話し方（間、速さ、抑揚）を覚えさせる追加学習。重みの差分（LoRA）だけを更新する。

上流の学習式を保ったまま、GTX 970（4GB、bf16なし）で動くように次を変えている。
- 文字と音声の特徴を先に計算して保存し、学習中は使わない部品をGPUに載せない
- 元の重みは半精度のまま固定し、差分だけを単精度で学習する。2文ずつ4回ためて1回更新する
"""
from __future__ import annotations

import gc
import os
import random
import time
from pathlib import Path

from .irodori import CODEC, WEIGHTS, _tokenizer, prepare
from .training import Checkpoint, _atomic_save

RANK, SCALE, RATE = 16, 2.0, 1e-4
BATCH, ACCUMULATE = 2, 4
REFERENCE_SECONDS = (4, 90)


def _extract(items: list[dict], model, target: Path, log, check_stop) -> list[dict]:
    import soundfile as sf
    import torch
    from irodori_tts.checkpoint import load_tokenizer
    from irodori_tts.codec import DACVAECodec
    from irodori_tts.text_normalization import normalize_text
    from irodori_tts.tokenizer import encode_text_conditions

    codec = DACVAECodec.load(repo_id=str(CODEC), device="cuda", dtype=torch.float32)
    rows = []
    for index, item in enumerate(items, 1):
        check_stop()
        log({"stage": "reader", "preparing": True, "step": index, "steps": len(items)})
        wave, rate = sf.read(item["wav"], dtype="float32", always_2d=True)
        with torch.inference_mode():
            latent = codec.encode_waveform(torch.from_numpy(wave.T.copy()), sample_rate=rate, normalize_db=-16.0)[0].float().cpu().clone()
        rows.append({"id": item["wav"].stem, "split": item["split"], "text": normalize_text(item["text"], preserve_tags=True), "latent": latent})
    del codec
    gc.collect()
    torch.cuda.empty_cache()
    with _tokenizer():
        tokenizer = load_tokenizer(WEIGHTS, model.cfg)
    parts = (model.pretrained_text_backbone, model.text_encoder, model.text_norm)
    for part in parts:
        part.cuda()
    model.eval()
    with torch.no_grad():
        for row in rows:
            encoded = encode_text_conditions(tokenizer, [row["text"]], [""], [""], max_text_len=1024, max_voice_len=256, max_style_len=256)
            row["ids"] = encoded["text_ids"][0]
            row["state"] = model.encode_text(encoded["text_ids"].cuda(), encoded["text_mask"].cuda())[0].float().cpu()
    _atomic_save(rows, target)
    return rows


def fit_reader(items: list[dict], cache: Path, out_path: Path, steps: int, log=print, checkpoint: Checkpoint | None = None, check_stop=lambda: None,
               snapshots: dict[int, Path] | None = None) -> dict:
    """itemsは日本語の録音（wav, text, split）。splitがtrainの録音だけで学習し、validationは誤差の確認だけに使う。"""
    prepare()
    import torch
    from irodori_tts.checkpoint import build_model, load_checkpoint
    from irodori_tts.conditions import Conditions
    from irodori_tts.dataset import pad_latents
    from irodori_tts.lora import build_lora_config_kwargs
    from irodori_tts.rf import rf_interpolate, rf_velocity_target, sample_stratified_logit_normal_t
    from peft import LoraConfig, get_peft_model

    model = build_model(load_checkpoint(WEIGHTS)).half()
    gc.collect()
    rows = torch.load(cache, weights_only=False) if cache.is_file() else None
    if rows is None or [r["id"] for r in rows] != [i["wav"].stem for i in items]:
        rows = _extract(items, model, cache, log, check_stop)
    train, held = ([r for r in rows if r["split"] == kind] for kind in ("train", "validation"))
    model.pretrained_text_backbone = model.pretrained_caption_backbone = model.prefix_encoder = None
    gc.collect()
    torch.cuda.empty_cache()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    options = build_lora_config_kwargs({"lora_enabled": True, "lora_r": RANK, "lora_alpha": int(RANK * SCALE), "lora_target_modules": "diffusion_attn"},
                                       use_duration_predictor=True)
    wrapped = get_peft_model(model, LoraConfig(task_type=None, **options)).cuda()
    names = {n: p for n, p in wrapped.named_parameters() if p.requires_grad}
    for parameter in names.values():
        parameter.data = parameter.data.float()
    trained = list(names.values())
    torch.manual_seed(1234)
    chance = random.Random(1234)
    torch.cuda.empty_cache()
    torch.cuda.set_per_process_memory_fraction(0.85)  # 共有メモリへあふれると10倍以上遅くなる
    torch.cuda.reset_peak_memory_stats()
    optim = torch.optim.AdamW(trained, lr=RATE, weight_decay=0.01)
    warm = min(50, max(1, steps // 5))
    schedule = torch.optim.lr_scheduler.LambdaLR(optim, lambda s: min(1.0, (s + 1) / warm) * (1 if s < steps / 2 else max(0.05, 2 - 2 * s / steps)))
    scaler = torch.amp.GradScaler("cuda", init_scale=1024)

    def references(row: dict, chance: random.Random):
        limit, picked, size = chance.uniform(*REFERENCE_SECONDS) * 25, [], 0
        for other in chance.sample(train, len(train)):
            if other["id"] == row["id"]:
                continue
            picked.append(other["latent"])
            size += len(other["latent"])
            if size >= limit:
                break
        return torch.cat(picked)

    def losses(batch: list[dict], chance: random.Random, training: bool, t=None, noise=None):
        states, mask = pad_latents([r["state"] for r in batch])
        ids = torch.nn.utils.rnn.pad_sequence([r["ids"] for r in batch], batch_first=True).cuda()
        reference, reference_mask = pad_latents([references(r, chance) for r in batch])
        target, frames = pad_latents([r["latent"] for r in batch])
        states, mask, target, frames, n = states.cuda().half(), mask.cuda(), target.cuda(), frames.cuda(), len(batch)
        with torch.no_grad(), torch.autocast("cuda", torch.float16):
            speaker, speaker_mask = model._encode_speaker({"ref_latent": reference.cuda().half(), "ref_mask": reference_mask.cuda()}, states, has_reference=True)
        empty = lambda size: torch.zeros(n, 1, size, device="cuda", dtype=torch.float16)  # noqa: E731
        nothing = torch.zeros(n, 1, dtype=torch.bool, device="cuda")
        full = Conditions(states, mask, speaker, speaker_mask, empty(model.cfg.caption_dim), nothing, empty(model.cfg.caption_dim), nothing,
                          empty(model.cfg.prefix_dim), nothing, torch.zeros(n, 1, dtype=torch.long, device="cuda"), torch.zeros(n, dtype=torch.long, device="cuda"))
        length = sound = full
        if training:  # 手本や文字を1割の確率で隠す（上流の学習と同じ）
            hide = lambda: torch.rand(n, device="cuda") < 0.1  # noqa: E731
            length, sound = full.drop("speaker", hide()), full.drop("speaker", hide()).drop("text", hide())
            t, noise = sample_stratified_logit_normal_t(n, torch.device("cuda")), torch.randn_like(target)
        with torch.autocast("cuda", torch.float16):
            velocity = model.velocity(rf_interpolate(target, noise, t), t, sound, frames)
            duration = model.duration_log_frames(length, ids)
        error = ((velocity.float() - rf_velocity_target(target, noise)) ** 2).mean(-1)
        wanted = torch.log1p(frames.sum(1).float())
        return ((error * frames).sum(1) / frames.sum(1)).mean(), torch.nn.functional.huber_loss(duration.float(), wanted, delta=0.1)

    def held_loss() -> float:
        """毎回同じ雑音で測り、学習が進んだかだけを比べる。"""
        wrapped.eval()
        values = []
        with torch.no_grad():
            for index in range(0, len(held), 3):
                batch = held[index: index + 3]
                for moment in (0.15, 0.4, 0.65, 0.9):
                    generator = torch.Generator("cuda").manual_seed(index * 10 + int(moment * 100))
                    noise = torch.randn(len(batch), max(len(r["latent"]) for r in batch), batch[0]["latent"].shape[1], device="cuda", generator=generator)
                    values.append(float(losses(batch, random.Random(index), False, torch.full((len(batch),), moment, device="cuda"), noise)[0]))
        wrapped.train()
        return round(sum(values) / len(values), 4) if values else 0.0

    checkpoint = checkpoint or Checkpoint(None)
    history, first, before, pool = [], 1, None, []
    resumed = checkpoint.load()
    if resumed:
        for name, value in resumed["model"].items():
            names[name].data.copy_(value)
        optim.load_state_dict(resumed["optim"])
        schedule.load_state_dict(resumed["schedule"])
        scaler.load_state_dict(resumed["scaler"])
        chance.setstate(resumed["chance"])
        torch.set_rng_state(resumed["rng"][0])
        torch.cuda.set_rng_state(resumed["rng"][1])
        history, first, before, pool = resumed["history"], resumed["step"] + 1, resumed["before"], [train[i] for i in resumed["pool"]]
        log({"stage": "reader", "step": first - 1, "steps": steps, "resumed": True})
    before = held_loss() if before is None else before
    wrapped.train()
    order = {r["id"]: i for i, r in enumerate(train)}
    started = time.perf_counter()
    for step in range(first, steps + 1):
        total = 0.0
        for _ in range(ACCUMULATE):
            if len(pool) < BATCH:
                pool = chance.sample(train, len(train))
            batch, pool = pool[:BATCH], pool[BATCH:]
            sound, duration = losses(batch, chance, True)
            scaler.scale((sound + duration) / ACCUMULATE).backward()
            total += float(sound) / ACCUMULATE
        if total != total:
            raise FloatingPointError("話し方の学習が発散しました。")
        scaler.unscale_(optim)
        torch.nn.utils.clip_grad_norm_(trained, 1.0)
        scaler.step(optim)
        scaler.update()
        optim.zero_grad(set_to_none=True)
        schedule.step()
        history.append(round(total, 4))
        if step in (snapshots or {}):
            _export(names, snapshots[step])
        if step % 5 == 0 or step == 1:
            log({"stage": "reader", "step": step, "steps": steps, "ran": step - first + 1, "sec": round(time.perf_counter() - started, 1)})
        checkpoint.tick(lambda: {"model": {n: p.data for n, p in names.items()}, "optim": optim.state_dict(), "schedule": schedule.state_dict(),
                                 "scaler": scaler.state_dict(), "chance": chance.getstate(), "rng": (torch.get_rng_state(), torch.cuda.get_rng_state()),
                                 "history": history, "before": before, "pool": [order[r["id"]] for r in pool], "step": step})
    after = held_loss()
    _export(names, out_path)
    return {"steps": steps, "seconds": round(time.perf_counter() - started, 1), "held_out_loss": [before, after],
            "peak_vram_reserved_mb": round(torch.cuda.max_memory_reserved() / 1e6), "clips": len(train), "history": history}


def _export(names: dict, path: Path) -> None:
    """irodori.Reader.adapt が読む形（層の名前.down / .up と、長さの予測器）で保存する。"""
    import torch
    from safetensors.torch import save_file

    state = {"scale": torch.tensor(SCALE)}
    for name, parameter in names.items():
        name = name.replace("base_model.model.", "").replace(".modules_to_save.default.", ".")
        name = name.replace(".lora_A.default.weight", ".down").replace(".lora_B.default.weight", ".up")
        state[name] = parameter.detach().half().cpu().contiguous()
    part = path.with_suffix(".part")
    save_file(state, str(part))
    os.replace(part, path)
