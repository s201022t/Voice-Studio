"""学習後の自動改善。時間の上限内で候補を比べ、良くなった場合だけ採用する。

候補は「読み方の重み × 声質の重み × 手本の録音 × 生成設定」。重みの更新（学習）は前の段で終わっており、
ここで行うのは選択と設定の探索だけ。選択には固定の検証文と検証用の録音を使う。
最終テスト文とテスト用の録音は、選び終えたあとに一度だけ測って記録する。
"""
from __future__ import annotations

import gc
import hashlib
import json
import random
import shutil
import time
from pathlib import Path

import numpy as np

ERROR_TOLERANCE = 0.005  # 学習前より聞き取り誤りがこれを超えて増えた候補は採らない
MARGIN = 0.005  # 類似度の改善がこれ以下なら誤差とみなす
PATIENCE = 2  # 続けてこの回数だけ改善がなければ打ち切る
DEFAULT_MINUTES = 120
LANGUAGES = ("ja", "en")


def _key(candidate: dict) -> str:
    return hashlib.sha256(json.dumps(candidate, sort_keys=True).encode()).hexdigest()[:12]


class Search:
    def __init__(self, job, emit, write_json):
        from .metrics import SpeakerSimilarity

        self.job, self.emit, self.write_json = job, emit, write_json
        self.root, self.out = job.store.root, job.dir / "eval"
        self.state_file = job.dir / "optimize.state.json"
        self.state = {"wavs": {}, "elapsed": 0.0}
        if self.state_file.is_file():
            self.state = json.loads(self.state_file.read_text(encoding="utf-8"))
        self.budget = 60 * float(job.params.get("optimize_minutes") or DEFAULT_MINUTES)
        self.clock = time.monotonic()
        self.speaker = SpeakerSimilarity()
        self.synth, self.loaded = None, None
        self.weights: dict[str, Path] = {}
        self.references: dict[str, dict] = {}
        self.targets: dict[str, np.ndarray] = {}
        self.sentences = json.loads((Path(__file__).parent / "data/eval.json").read_text(encoding="utf-8"))
        self.best: dict[str, dict] = {}

    # --- 途中経過 ---
    def save(self) -> None:
        now = time.monotonic()
        self.state["elapsed"] += now - self.clock
        self.clock = now
        self.write_json(self.state_file, self.state)

    def progress(self) -> None:
        tried = len({name.split("/")[0] for name in self.state["wavs"]})
        self.emit({"stage": "optimize", "tried": tried, "elapsed": round(self.state["elapsed"]), "budget": round(self.budget),
                   "best": {lang: round(self.mean(c, lang, "similarity"), 3) for lang, c in self.best.items()}})

    def expired(self) -> bool:
        return self.state["elapsed"] >= self.budget or (self.job.dir / "finish").exists()

    # --- 測定 ---
    def names(self, candidate: dict, language: str, kind: str) -> list[str]:
        return [f"{_key(candidate)}/{kind}_{language}_{i}.wav" for i in range(len(self.sentences[kind][language]))]

    def complete(self, candidate: dict, language: str, kind: str = "validation") -> bool:
        return all(name in self.state["wavs"] for name in self.names(candidate, language, kind))

    def mean(self, candidate: dict, language: str, field: str, kind: str = "validation") -> float:
        return float(np.mean([self.state["wavs"][name][field] for name in self.names(candidate, language, kind)]))

    def generate(self, candidate: dict, language: str, kind: str = "validation") -> None:
        import soundfile as sf
        import torch

        from .gsv_runtime import Synthesizer
        from .metrics import signal_stats

        wanted = (self.weights[candidate["s1"]], self.weights[candidate["s2"]])
        reference = self.references[candidate["ref"]]
        for name, text in zip(self.names(candidate, language, kind), self.sentences[kind][language]):
            self.job.check_stop()
            if name in self.state["wavs"]:
                continue
            if self.synth is None:
                self.synth = Synthesizer("cuda" if torch.cuda.is_available() else "cpu", s1=wanted[0], s2=wanted[1])
                self.loaded = wanted
            if self.loaded[0] != wanted[0]:
                self.synth.tts.init_t2s_weights(str(wanted[0]))
            if self.loaded[1] != wanted[1]:
                self.synth.tts.init_vits_weights(str(wanted[1]))
            self.loaded = wanted
            rate, audio, seconds = self.synth.synthesize(text, language, reference["path"], reference["text"], reference["language"], **candidate["options"])
            path = self.out / name
            path.parent.mkdir(parents=True, exist_ok=True)
            sf.write(path, audio, rate)
            similarity = float(self.speaker.embed(path) @ self.targets[kind])
            self.state["wavs"][name] = {"similarity": round(similarity, 4), "synth_seconds": round(seconds, 2), **signal_stats(audio, rate)}
            self.save()
        self.progress()

    def release(self) -> None:
        """生成と音声認識を同時にメモリへ載せない（RAM 8GB、VRAM 4GB）。"""
        import torch

        self.synth = self.loaded = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def recognise(self, candidate: dict, language: str, recognizer, kind: str = "validation") -> None:
        names = [n for n in self.names(candidate, language, kind) if "error" not in self.state["wavs"][n]]
        texts = dict(zip(self.names(candidate, language, kind), self.sentences[kind][language]))

        def done(index: int, text: str, error: float) -> None:
            self.state["wavs"][names[index]].update(asr=text, error=error)
            self.save()
            self.job.check_stop()

        if names:
            recognizer.score_many([self.out / n for n in names], [texts[n] for n in names], language, done)

    # --- 探索 ---
    def sound(self, candidate: dict, language: str, baseline: dict) -> bool:
        """音割れ、長い無音、極端な長さは、類似度が高くても落とす。"""
        for name, base in zip(self.names(candidate, language, "validation"), self.names(baseline, language, "validation")):
            row, usual = self.state["wavs"][name], self.state["wavs"][base]
            if row["clipped_ratio"] > 0.0005 or row["longest_silence_sec"] > 2.5 or not 0.5 < row["seconds"] / usual["seconds"] < 1.8:
                return False
        return True

    def round(self, candidates: dict[str, list[dict]], baseline: dict, required: tuple = ()) -> bool:
        """候補を生成し、類似度が高い順に聞き取り誤りを確かめ、最初に条件を満たしたものを採る。requiredは時間切れでも必ず測る。"""
        from .metrics import Recognizer

        order = sorted(((c, lang) for lang in candidates for c in candidates[lang]), key=lambda x: (x[0] not in required, x[0]["s1"], x[0]["s2"], x[0]["ref"]))
        for candidate, language in order:
            if self.expired() and self.complete(baseline, language) and candidate not in required:
                continue
            self.generate(candidate, language)
        self.release()
        recognizer, improved = None, False
        for language, items in candidates.items():
            if not self.complete(baseline, language):
                continue
            recognizer = recognizer or Recognizer()
            self.recognise(baseline, language, recognizer)
            self.best.setdefault(language, baseline)
            limit = self.mean(baseline, language, "error") + ERROR_TOLERANCE
            current = self.mean(self.best[language], language, "similarity")
            ready = [c for c in items if self.complete(c, language) and self.sound(c, language, baseline)]
            for candidate in sorted(ready, key=lambda c: -self.mean(c, language, "similarity")):
                if self.mean(candidate, language, "similarity") <= current + MARGIN:
                    break
                self.recognise(candidate, language, recognizer)
                if self.mean(candidate, language, "error") <= limit:
                    self.best[language], improved = candidate, True
                    break
        recognizer = None
        gc.collect()
        self.progress()
        return improved


def optimize(job, emit, write_json) -> dict:
    from .gsv_runtime import S1_BASE, S2G_BASE, VERSION
    from .speech_check import match_loudness
    from .worker_train import ASR_LIMIT

    search = Search(job, emit, write_json)
    root = job.store.root
    train = job.train_clips()
    unit = lambda vectors: (lambda m: m / np.linalg.norm(m))(np.mean(vectors, axis=0))  # noqa: E731
    embedded = {}
    for clip in train:
        job.check_stop()
        embedded[clip["id"]] = search.speaker.embed(job.audio(clip))
    center = unit(list(embedded.values()))
    accepted = [c for c in job.store.clips(accepted_only=True) if (c["asr_error"] or 0) <= ASR_LIMIT]
    held_out = {}
    for kind in ("validation", "test"):
        held = [search.speaker.embed(job.audio(c)) for c in accepted if c["split"] == kind]
        held_out[kind] = len(held)
        search.targets[kind] = unit(held) if held else center

    # 手本の候補: 本人らしさが中心に近い録音から、長さの違うものを選ぶ。
    usable = [c for c in train if 3.2 <= c["seconds"] <= 9.8]
    usable = [c for c in usable if c["language"] == "ja"] or usable
    usable.sort(key=lambda c: -float(embedded[c["id"]] @ center))
    long = sorted(usable[: max(6, len(usable) // 2)], key=lambda c: -c["seconds"])
    picked = {c["id"]: c for c in usable[:4] + long[:3]}
    refs = list(picked)
    search.references = {i: {"path": job.audio(c), "text": c["sentence"], "language": c["language"]} for i, c in picked.items()}

    search.weights = {"base1": S1_BASE, "base2": S2G_BASE, "quarter1": job.dir / "quarter_s1.ckpt", "half1": job.dir / "half_s1.ckpt", "half2": job.dir / "half_s2.pth",
                      "full1": job.dir / "s1.ckpt", "full2": job.dir / "s2.pth"}
    make = lambda s1, s2, ref=refs[0], **options: {"s1": s1 + "1", "s2": s2 + "2", "ref": ref, "options": options}  # noqa: E731
    baseline = make("base", "base")
    pairs = [("base", "full"), ("quarter", "full"), ("half", "full"), ("full", "full"), ("base", "half"), ("half", "half")]
    pairs = [(a, b) for a, b in pairs if search.weights[a + "1"].is_file() and search.weights[b + "2"].is_file()]
    first = {lang: [baseline] + [make(*pair) for pair in pairs] for lang in LANGUAGES}

    # いま使っている声も同じ土俵で比べ、超えられなければそのまま残す。
    previous, required = job.store.active_profile(), [baseline]
    for lang, voice in (previous["voices"].items() if previous else ()):
        paths = {"s1": voice["s1"], "s2": voice["s2"]}
        if voice["reference"] and all(p is None or (root / p).is_file() for p in [voice["reference"], *paths.values()]):
            names = {}
            for number, (slot, path) in enumerate(paths.items(), 1):
                names[slot] = f"previous_{lang}{number}" if path else f"base{number}"
                if path:
                    search.weights[names[slot]] = root / path
            search.references[f"previous_{lang}"] = {"path": root / voice["reference"], "text": voice["reference_text"], "language": voice["reference_language"]}
            required.append({**names, "ref": f"previous_{lang}", "options": voice["options"]})
            first[lang].append(required[-1])

    search.round(first, baseline, tuple(required))
    vary = lambda change: {lang: change(search.best[lang]) for lang in LANGUAGES}  # noqa: E731
    if not search.expired():
        search.round(vary(lambda b: [{**b, "ref": r} for r in refs if r != b["ref"]]), baseline)
    settings = [{"temperature": 0.8}, {"top_k": 5}, {"temperature": 0.8, "top_k": 5}, {"top_k": 30}]
    if not search.expired():
        search.round(vary(lambda b: [{**b, "options": o} for o in settings]), baseline)
    chance, still, rounds = random.Random(1234), 0, 0
    while still < PATIENCE and not search.expired():
        rounds += 1

        def shuffle(best: dict) -> list[dict]:
            picks = []
            for _ in range(4):
                s1, s2 = chance.choice(pairs)
                options = {"temperature": round(chance.uniform(0.7, 1.1), 2), "top_k": chance.choice([5, 10, 15, 25])}
                picks.append(chance.choice([{**best, "options": options}, make(s1, s2, chance.choice(refs), **options)]))
            return picks

        still = 0 if search.round(vary(shuffle), baseline) else still + 1

    # 選び終えたので、最終テスト文を一度だけ測る。聞き比べの相手もここで作る。
    from .metrics import Recognizer

    rivals = {}
    for lang in LANGUAGES:
        # 抑揚の好みは自動では測れない。読み方の重みが違う中で最も似ている声を相手にする。
        others = [c for c in first[lang] if c["s1"] != search.best[lang]["s1"] and c != baseline and search.complete(c, lang)]
        rivals[lang] = max(others, key=lambda c: search.mean(c, lang, "similarity")) if others else baseline
    trio = {lang: list({_key(c): c for c in (baseline, search.best[lang], rivals[lang])}.values()) for lang in LANGUAGES}
    for candidate, lang in sorted(((c, lang) for lang in LANGUAGES for c in trio[lang]), key=lambda x: (x[0]["s1"], x[0]["s2"])):
        search.generate(candidate, lang, "test")
    search.release()
    recognizer = Recognizer()
    for lang in LANGUAGES:
        for candidate in trio[lang]:
            search.recognise(candidate, lang, recognizer, "test")

    folder = root / "profiles" / job.id
    folder.mkdir(parents=True, exist_ok=True)
    keep = lambda source, name: (shutil.copy2(source, folder / name), f"profiles/{job.id}/{name}")[1]  # noqa: E731

    def voice(candidate: dict) -> dict:
        reference = search.references[candidate["ref"]]
        tuned = {slot: None if candidate[slot].startswith("base") else keep(search.weights[candidate[slot]], candidate[slot] + (".ckpt" if slot == "s1" else ".pth"))
                 for slot in ("s1", "s2")}
        return {"variant": "tuned" if any(tuned.values()) else "base", **tuned, "reference": keep(reference["path"], f"reference_{candidate['ref'][:12]}.wav"),
                "reference_text": reference["text"], "reference_language": reference["language"], "options": candidate["options"], "candidate": candidate}

    score = lambda c, lang, kind: {k: round(search.mean(c, lang, k, kind), 4) for k in ("error", "similarity")}  # noqa: E731
    metrics = {kind: {"base": {lang: score(baseline, lang, kind) for lang in LANGUAGES},
                      "chosen": {lang: score(search.best[lang], lang, kind) for lang in LANGUAGES}} for kind in ("validation", "test")}
    comparison = {}
    for lang in LANGUAGES:
        if _key(rivals[lang]) == _key(search.best[lang]):
            continue
        for index, text in enumerate(search.sentences["test"][lang]):
            files = [keep(search.out / search.names(c, lang, "test")[index], f"compare_{lang}_{index}_{who}.wav")
                     for who, c in (("chosen", search.best[lang]), ("rival", rivals[lang]))]
            match_loudness([root / name for name in files])
            comparison[f"{lang}-{index}"] = {"text": text, "chosen": files[0], "rival": files[1]}
    data_hash = hashlib.sha256(json.dumps(sorted(c["sha256"] for c in train)).encode()).hexdigest()
    profile = {"voices": {lang: voice(search.best[lang]) for lang in LANGUAGES}, "rivals": {lang: voice(rivals[lang]) for lang in LANGUAGES},
               "metrics": metrics, "comparison": comparison, "votes": {}, "clips": len(train), "seconds": round(sum(c["seconds"] for c in train), 1),
               "held_out": held_out, "engine": VERSION, "data_sha256": data_hash}
    profile["files_sha256"] = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in folder.iterdir() if p.suffix in (".ckpt", ".pth")}
    job.store.save_profile(job.id, profile)
    tried = len({name.split("/")[0] for name in search.state["wavs"]})
    return {"tried": tried, "random_rounds": rounds, "elapsed": round(search.state["elapsed"]), "metrics": metrics,
            "chosen": search.best, "wavs": search.state["wavs"]}
