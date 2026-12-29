"""学習後の自動改善。時間の上限内で候補を比べ、良くなった場合だけ採用する。

候補は「読み方 × 声質の重み × 手本の録音 × 生成設定」。重みの更新（学習）は前の段で終わっており、
ここで行うのは選択と設定の探索だけ。

選び方:
- 学習に使っていない本人の録音と同じ文を読ませ、高さの動きがどれだけ本人に近いかで選ぶ。
  そうした録音が少ない言語（PROSODY_PAIRS未満）では、学習用の録音の文で補う。その文を覚えた読み方の
  重みは有利になるので候補から外し、手本からも同じ文を除く。それでも足りなければ声の類似度で選ぶ。
- いま使っている声より、声質・聞き取り・自然さの推定のどれかが大きく悪い候補は採らない。
- 本人が聞き比べではっきり好まなかった読み方には戻さない。
- 最終テスト用の文と録音は、選び終えたあとに一度だけ測る。そこで悪化していれば、いまの声を残す。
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
PROSODY_MARGIN = 0.01  # 高さの動きの近さ（一致相関係数）の改善がこれ以下か、文ごとのばらつきの範囲内なら誤差とみなす
PROSODY_PAIRS, MAX_PAIRS = 8, 12
WORST = {"similarity": 0.03, "natural": 0.25}  # いまの声からこれを超えて下がった候補は採らない
VOTES, MAJORITY = 5, 0.8  # 本人の好みとみなす回答数と割合。少ない回答では何も変えない
CONFIRM_SEEDS = (7, 99)  # 上位の候補を測り直すときの乱数の種
FINALISTS = 5  # 測り直す読み方の種類の数
SEARCH_SHARE = 0.75  # 探索に使う時間の割合。残りは測り直しと最終テストに使う
# 見込みの薄い候補を途中で落とす段階（本人の録音と同じ文を何文まで比べて、上位どれだけを残すか）。
# 68条件の実測を使った再現で、選ばれる候補の質をほぼ保ったまま、生成時間が約45%になった（TEST_RESULTS.md）。
RUNGS = ((4, 0.5), (8, 0.5))
PATIENCE = 2  # 続けてこの回数だけ改善がなければ打ち切る
DEFAULT_MINUTES = 120
LANGUAGES = ("ja", "en")
STYLE_SECONDS = 90
COMPARED = 6  # 聞き比べに出す文の数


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
        self.real: dict[str, dict[int, Path]] = {}  # 「検証用の何番目の文か → 同じ文の本人の録音」
        self.confirmed: dict[str, dict[str, float]] = {}
        self.seen: dict[str, dict[str, dict]] = {}
        self.borrowed: set[str] = set()  # 学習用の録音の文で補った言語
        self.adapters: dict[str, Path | None] = {"base": None}
        self.pace: dict[str, float] = self.state.setdefault("pace", {})
        self.style: dict[str, list[Path]] = {}
        self.timbre: list[Path] = []
        self.sets: dict[str, tuple] = {}
        self.disliked: list[tuple[str, dict]] = []
        self.overall, self.curves = None, {}

    def add_recordings(self, clips: list[dict]) -> None:
        """検証用・テスト用の本人の録音と同じ文を、比べる文に加える。"""
        for kind in ("validation", "test"):
            for language in LANGUAGES:
                texts, table = self.sentences[kind][language], {}
                chosen = [c for c in clips if c["split"] == kind and c["language"] == language][:MAX_PAIRS]
                spare = [c for c in clips if c["split"] == "train" and c["language"] == language and c["seconds"] >= 2]
                if kind == "validation" and len(chosen) < PROSODY_PAIRS <= len(chosen) + len(spare):
                    self.borrowed.add(language)
                    chosen += spare[: MAX_PAIRS - len(chosen)]
                for clip in chosen:
                    table[len(texts)] = self.job.audio(clip)
                    texts.append(clip["sentence"])
                self.real[f"{kind}_{language}"] = table
        texts = {kind: self.sentences[kind] for kind in ("validation", "test")}
        if self.state.setdefault("texts", texts) != texts:  # 停止中に録音が変わった。違う文の結果と混ぜない。
            self.state.update(wavs={}, texts=texts)

    def by_prosody(self, language: str) -> bool:
        return len(self.real[f"validation_{language}"]) >= PROSODY_PAIRS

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

    def expired(self, share: float = 1.0) -> bool:
        return self.state["elapsed"] >= self.budget * share or (self.job.dir / "finish").exists()

    # --- 測定 ---
    def names(self, candidate: dict, language: str, kind: str) -> list[str]:
        return [f"{_key(candidate)}/{kind}_{language}_{i}.wav" for i in range(len(self.sentences[kind][language]))]

    def complete(self, candidate: dict, language: str, kind: str = "validation") -> bool:
        return all(name in self.state["wavs"] for name in self.names(candidate, language, kind))

    def mean(self, candidate: dict, language: str, field: str, kind: str = "validation") -> float:
        return float(np.mean([self.state["wavs"][name][field] for name in self.names(candidate, language, kind)]))

    def generate(self, candidate: dict, language: str, kind: str = "validation", only=None) -> None:
        import soundfile as sf
        import torch

        from .gsv_runtime import Synthesizer
        from .metrics import signal_stats

        wanted = (self.weights[candidate["s1"]], self.weights[candidate["s2"]])
        reader = self.reader(candidate, language)
        reference = self.references[candidate["ref"]]
        for index, (name, text) in enumerate(zip(self.names(candidate, language, kind), self.sentences[kind][language])):
            self.job.check_stop()
            if name in self.state["wavs"] or (only is not None and index not in only):
                continue
            if self.synth is None:
                self.synth = Synthesizer("cuda" if torch.cuda.is_available() else "cpu", s1=wanted[0], s2=wanted[1])
            self.synth.use(*wanted)
            same = self.real[f"{kind}_{language}"].get(index)
            used = reader
            if reader and same:  # 同じ文の録音を手本に聞かせると、答えを見せることになる
                used = {**reader, "style": [p for p in reader["style"] if p.stem.removeprefix("style_") != same.stem]}
            rate, audio, seconds = self.synth.synthesize(text, language, reference["path"], reference["text"], reference["language"], reader=used, **candidate["options"])
            path = self.out / name
            path.parent.mkdir(parents=True, exist_ok=True)
            sf.write(path, audio, rate)
            similarity = float(self.speaker.embed(path) @ self.targets[kind])
            self.state["wavs"][name] = {"similarity": round(similarity, 4), "synth_seconds": round(seconds, 2), **signal_stats(audio, rate)}
            self.save()
        self.progress()

    def reader(self, candidate: dict, language: str) -> dict | None:
        if not candidate.get("reader"):
            return None
        name = candidate["reader"]
        style, timbre = self.sets.get(name) or (self.style[language], self.timbre)
        return {"adapter": self.adapters[name], "style": style, "timbre": timbre, "pace": self.pace[f"{name}_{language}"] * candidate.get("pace", 1.0)}

    def set_pace(self, name: str, language: str, clips: list[dict], reference: Path) -> None:
        """読む速さを本人に合わせる。学習用の録音と同じ文を読ませ、速さの比の中央値を長さの倍率にする。"""
        import soundfile as sf

        from .gsv_runtime import S1_BASE, Synthesizer
        from .speech_check import measure

        if f"{name}_{language}" in self.pace:
            return
        ratios = []
        for clip in clips:
            self.job.check_stop()
            if self.synth is None:
                self.synth = Synthesizer("cuda", s1=S1_BASE, s2=self.weights["full2"])
            self.synth.use(S1_BASE, self.weights["full2"])
            wave, rate = sf.read(self.job.audio(clip), dtype="float32", always_2d=True)
            own = measure(wave.mean(axis=1), rate, clip["sentence"], clip["language"])["speed"]
            settings = {"adapter": self.adapters[name], "style": [p for p in self.style[language] if p.stem != clip["id"]], "timbre": [], "pace": 1.0}
            rate, audio, _ = self.synth.synthesize(clip["sentence"], clip["language"], reference, "", clip["language"], reader=settings)
            ratios.append(measure(audio, rate, clip["sentence"], clip["language"])["speed"] / own)
        self.pace[f"{name}_{language}"] = round(float(np.clip(np.median(ratios), 0.7, 1.5)), 3)
        self.save()

    def release(self) -> None:
        """生成と音声認識を同時にメモリへ載せない（RAM 8GB、VRAM 4GB）。"""
        import torch

        self.synth = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def recognise(self, candidate: dict, language: str, recognizer, kind: str = "validation") -> None:
        names = [n for n in self.names(candidate, language, kind) if "error" not in self.state["wavs"].get(n, {"error": 0})]
        texts = dict(zip(self.names(candidate, language, kind), self.sentences[kind][language]))

        def done(index: int, text: str, error: float) -> None:
            self.state["wavs"][names[index]].update(asr=text, error=error)
            self.save()
            self.job.check_stop()

        if names:
            recognizer.score_many([self.out / n for n in names], [texts[n] for n in names], language, done)

    def listen(self, candidate: dict, language: str, kind: str = "validation") -> None:
        """自然さの推定と、同じ文の本人の録音との抑揚の比較。"""
        from . import prosody
        from .naturalness import Overall

        real = self.real[f"{kind}_{language}"]
        for index, name in enumerate(self.names(candidate, language, kind)):
            row = self.state["wavs"].get(name)
            if row is None or "natural" in row:
                continue
            self.job.check_stop()
            self.overall = self.overall or Overall()
            audio = prosody.load(self.out / name)
            row["natural"] = round(self.overall.score(audio), 3)
            if index in real and "prosody" not in row:
                row["prosody"] = self.intonation(audio, real[index], self.sentences[kind][language][index], language)
            self.save()

    def intonation(self, audio, real: Path, text: str, language: str) -> dict:
        """同じ文の本人の録音との、抑揚の比較。"""
        from . import prosody

        if real not in self.curves:
            wave = prosody.load(real)
            self.curves[real] = (wave, prosody.track(wave))
        curve = prosody.track(audio)
        return {k: round(v, 3) for k, v in {**prosody.describe(curve, text, language), **prosody.compare(audio, curve, *self.curves[real])}.items()}

    def screen(self, candidates: list[dict], language: str) -> list[dict]:
        """少ない文だけで比べて、見込みの薄い候補を落とす。残った候補だけを全部の文で測る。"""
        from . import prosody

        real, live = self.real[f"validation_{language}"], candidates
        order = random.Random(1234).sample(sorted(real), len(real))
        for count, share in RUNGS:
            if len(live) <= 2 or count >= len(order):
                break
            scores = {}
            for candidate in live:
                if self.expired():
                    return []
                self.generate(candidate, language, only=order[:count])
                names, fits = self.names(candidate, language, "validation"), []
                for index in order[:count]:
                    row = self.state["wavs"][names[index]]
                    if "prosody" not in row:
                        row["prosody"] = self.intonation(prosody.load(self.out / names[index]), real[index], self.sentences["validation"][language][index], language)
                    fits.append(row["prosody"].get("pitch_fit", 0.0))
                scores[_key(candidate)] = float(np.mean(fits))
            self.save()
            keep = set(sorted(scores, key=lambda key: -scores[key])[: max(2, round(len(live) * share))])
            live = [c for c in live if _key(c) in keep]
        return live

    def pitch(self, candidate: dict, language: str, kind: str = "validation") -> np.ndarray:
        """文ごとの、高さの動きの本人との近さ（一致相関係数）。声が検出できない文は最低点とする。"""
        names = self.names(candidate, language, kind)
        return np.array([self.state["wavs"][names[i]].get("prosody", {}).get("pitch_fit", 0.0) for i in self.real[f"{kind}_{language}"]])

    # --- 探索 ---
    def acceptable(self, candidate: dict, language: str, anchor: dict, kind: str = "validation") -> bool:
        """いまの声（anchor）と比べて、声質か自然さの推定が大きく悪化していないか。"""
        return all(self.mean(candidate, language, field, kind) >= self.mean(anchor, language, field, kind) - drop for field, drop in WORST.items())

    def unwanted(self, candidate: dict, language: str) -> bool:
        """本人が聞き比べで、はっきり好まなかった読み方か。"""
        if language in self.borrowed and not candidate.get("reader") and candidate["s1"] != "base1":
            return True
        return any(lang == language and habit(candidate) == bad for lang, bad in self.disliked)

    def gain(self, candidate: dict, language: str) -> tuple[float, float]:
        """今の最良との差と、改善とみなすのに必要な差。"""
        best = self.best[language]
        if not self.by_prosody(language):
            return self.mean(candidate, language, "similarity") - self.mean(best, language, "similarity"), MARGIN
        change = self.pitch(candidate, language) - self.pitch(best, language)
        return float(change.mean()), max(PROSODY_MARGIN, float(change.std(ddof=1) / len(change) ** 0.5))

    def sound(self, candidate: dict, language: str, baseline: dict) -> bool:
        """音割れ、長い無音、極端な長さは、類似度が高くても落とす。長さは、同じ文の本人の録音があればそれと比べる。"""
        import soundfile as sf

        real = self.real[f"validation_{language}"]
        for index, (name, base) in enumerate(zip(self.names(candidate, language, "validation"), self.names(baseline, language, "validation"))):
            row = self.state["wavs"][name]
            usual = sf.info(str(real[index])).duration if index in real else self.state["wavs"][base]["seconds"]
            if row["clipped_ratio"] > 0.0005 or row["longest_silence_sec"] > 2.5 or not 0.4 < row["seconds"] / usual < 2.2:
                return False
        return True

    def round(self, candidates: dict[str, list[dict]], anchors: dict[str, dict], required: tuple = ()) -> bool:
        """候補を生成して測り、良い順に見て、最初に条件を満たしたものを採る。requiredは時間切れでも必ず測る。"""
        from .metrics import Recognizer

        candidates = {lang: [c for c in items if c in required or not self.unwanted(c, lang)] for lang, items in candidates.items()}
        for lang, items in candidates.items():
            self.seen.setdefault(lang, {}).update({_key(c): c for c in items})
        order = sorted(((c, lang) for lang in candidates for c in candidates[lang]), key=lambda x: (x[0] not in required, x[0].get("reader") or "", x[0]["s1"], x[0]["s2"], x[0]["ref"]))
        for language in candidates:
            if self.by_prosody(language):
                rest = [c for c, lang in order if lang == language and c not in required and not self.complete(c, language)]
                kept = self.screen(rest, language)
                dropped = [c for c in rest if c not in kept]
                order = [(c, lang) for c, lang in order if lang != language or c not in dropped]
        for candidate, language in order:
            if self.expired() and candidate not in required:
                continue
            self.generate(candidate, language)
        self.release()
        for candidate, language in order:
            if self.complete(candidate, language):
                self.listen(candidate, language)
        self.overall = None
        recognizer, improved = Recognizer(), False
        for language, items in candidates.items():
            anchor = anchors[language]
            for candidate in [anchor, *(c for c in items if c in required)]:
                self.recognise(candidate, language, recognizer)
            self.best.setdefault(language, anchor)
            limit = self.mean(anchor, language, "error") + ERROR_TOLERANCE
            ready = [c for c in items if self.complete(c, language) and self.sound(c, language, anchor) and self.acceptable(c, language, anchor)]
            for candidate in sorted(ready, key=lambda c: -self.gain(c, language)[0]):
                change, needed = self.gain(candidate, language)
                if change <= needed:
                    continue
                self.recognise(candidate, language, recognizer)
                if self.mean(candidate, language, "error") <= limit:
                    self.best[language], improved = candidate, True
                    break
        recognizer = None
        gc.collect()
        self.progress()
        return improved

    def confirm(self, anchors: dict[str, dict]) -> None:
        """上位の候補といまの声を、乱数の種を変えて測り直す。1つの種だけで比べると、運のよかった候補が選ばれる。"""
        from .metrics import Recognizer

        languages = [lang for lang in self.best if self.by_prosody(lang)]
        reseeded = lambda c: [{**c, "options": {**c["options"], "seed": seed}} for seed in CONFIRM_SEEDS]  # noqa: E731
        finalists = {}
        for lang in languages:
            ready = [c for c in self.seen[lang].values() if self.complete(c, lang) and not self.unwanted(c, lang) and self.sound(c, lang, anchors[lang]) and self.acceptable(c, lang, anchors[lang])]
            ready.sort(key=lambda c: -self.pitch(c, lang).mean())
            kinds: dict[str, dict] = {}  # 読み方の種類ごとに一番良かったもの
            for candidate in ready:
                kinds.setdefault(json.dumps(habit(candidate)), candidate)
            picks = [anchors[lang], self.best[lang], *list(kinds.values())[:FINALISTS]]
            finalists[lang] = list({_key(c): c for c in picks}.values())
        order = [(c, lang) for lang in languages for c in finalists[lang]]
        for candidate, lang in sorted(order, key=lambda x: (x[0] != anchors[x[1]], x[0].get("reader") or "", x[0]["s1"], x[0]["s2"])):
            for again in reseeded(candidate):
                if not self.expired():
                    self.generate(again, lang, only=self.real[f"validation_{lang}"])
        self.release()
        whole = lambda c, lang: all(self.names(again, lang, "validation")[i] in self.state["wavs"] for again in reseeded(c) for i in self.real[f"validation_{lang}"])  # noqa: E731
        order = [(c, lang) for c, lang in order if whole(c, lang)]
        for candidate, lang in order:
            for again in reseeded(candidate):
                self.listen(again, lang)
        self.overall = None
        recognizer = Recognizer()
        for lang in languages:
            pitch = {_key(c): np.mean([self.pitch(x, lang) for x in (c, *reseeded(c))], axis=0) for c, language in order if language == lang}
            anchor = anchors[lang]
            if _key(anchor) not in pitch:
                continue  # 時間切れ。測り直せなかったので、1つの種での結果を使う
            self.confirmed[lang] = {key: round(float(values.mean()), 4) for key, values in pitch.items()}

            def error(candidate: dict) -> float:
                rows = []
                for again in (candidate, *reseeded(candidate)):
                    self.recognise(again, lang, recognizer)
                    rows += [self.state["wavs"][self.names(again, lang, "validation")[i]]["error"] for i in self.real[f"validation_{lang}"]]
                return float(np.mean(rows))

            limit, self.best[lang] = error(anchor) + ERROR_TOLERANCE, anchor
            for candidate in sorted((c for c in finalists[lang] if _key(c) in pitch and c != anchor), key=lambda c: -pitch[_key(c)].mean()):
                change = pitch[_key(candidate)] - pitch[_key(anchor)]
                if change.mean() > max(PROSODY_MARGIN, float(change.std(ddof=1) / len(change) ** 0.5)) and error(candidate) <= limit:
                    self.best[lang] = candidate
                    break
        recognizer = None
        gc.collect()
        self.progress()


def habit(voice: dict) -> dict:
    """聞き比べの結果を次に生かすための、読み方の種類（どのモデルが、どの重みで読んだか）。"""
    if voice.get("habit"):
        return voice["habit"]
    if voice.get("reader"):
        return {"reader": voice["reader"]}
    return {"s1": (voice["s1"] or "base").rstrip("1")}


def preferences(profiles: list[dict]) -> list[tuple[str, dict]]:
    """これまでの聞き比べ全体から、本人がはっきり好まなかった読み方を言語ごとに返す。"""
    tally: dict[tuple, list[int]] = {}
    for profile in profiles:
        for name, choice in profile.get("votes", {}).items():
            lang = name[:2]
            sides = {side: profile[key][lang].get("candidate") for side, key in (("chosen", "voices"), ("rival", "rivals"))}
            if choice not in sides or not all(sides.values()):
                continue
            liked, other = habit(sides[choice]), habit(sides["rival" if choice == "chosen" else "chosen"])
            if liked == other or any(str(h.get("s1", "")).startswith("previous") for h in (liked, other)):
                continue
            pair = tuple(sorted((json.dumps(liked), json.dumps(other))))
            counts = tally.setdefault((lang, *pair), [0, 0])
            counts[pair.index(json.dumps(liked))] += 1
    result = []
    for (lang, first, second), counts in tally.items():
        if sum(counts) >= VOTES and max(counts) / sum(counts) >= MAJORITY:
            result.append((lang, json.loads(second if counts[0] > counts[1] else first)))
    return result


def optimize(job, emit, write_json) -> dict:
    from . import irodori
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
    search.add_recordings(sorted(accepted, key=lambda c: c["id"]))
    search.disliked = preferences(job.store.profiles())

    # 手本の候補: 本人らしさが中心に近い録音から、長さの違うものを選ぶ。
    usable = [c for c in train if 3.2 <= c["seconds"] <= 9.8]
    usable = [c for c in usable if c["language"] == "ja"] or usable
    usable.sort(key=lambda c: -float(embedded[c["id"]] @ center))
    long = sorted(usable[: max(6, len(usable) // 2)], key=lambda c: -c["seconds"])
    picked = {c["id"]: c for c in usable[:4] + long[:3]}
    refs = list(picked)
    # Irodoriに聞かせる手本は、読む言語の、本人らしい録音から90秒ぶん。声質の置き換えには手本に加えて6つ使う。
    for lang in LANGUAGES:
        search.style[lang], total = [], 0.0
        for clip in sorted((c for c in train if c["language"] == lang), key=lambda c: -float(embedded[c["id"]] @ center)):
            if total < STYLE_SECONDS and clip["seconds"] >= 2:
                search.style[lang].append(job.audio(clip))
                total += clip["seconds"]
    search.timbre = [job.audio(c) for c in usable[1:7]]
    search.references = {i: {"path": job.audio(c), "text": c["sentence"], "language": c["language"]} for i, c in picked.items()}

    search.weights = {"base1": S1_BASE, "base2": S2G_BASE, "quarter1": job.dir / "quarter_s1.ckpt", "half1": job.dir / "half_s1.ckpt", "half2": job.dir / "half_s2.pth",
                      "full1": job.dir / "s1.ckpt", "full2": job.dir / "s2.pth"}
    make = lambda s1, s2, ref=refs[0], **options: {"s1": s1 + "1", "s2": s2 + "2", "ref": ref, "options": options}  # noqa: E731
    baseline = make("base", "base")
    pairs = [("base", "full"), ("quarter", "full"), ("half", "full"), ("full", "full"), ("base", "half"), ("half", "half")]
    pairs = [(a, b) for a, b in pairs if search.weights[a + "1"].is_file() and search.weights[b + "2"].is_file()]
    first = {lang: [baseline] + [make(*pair) for pair in pairs] for lang in LANGUAGES}

    # いま使っている声も同じ土俵で比べ、超えられなければそのまま残す。
    previous, required, anchors = job.store.active_profile(), [baseline], {lang: baseline for lang in LANGUAGES}
    for lang, voice in (previous["voices"].items() if previous else ()):
        used = voice.get("reader_files") or {}
        paths = {"s1": voice["s1"], "s2": voice["s2"]}
        files = [voice["reference"], *paths.values(), used.get("adapter"), *used.get("style", []), *used.get("timbre", [])]
        if voice["reference"] and all(p is None or (root / p).is_file() for p in files):
            names = {}
            for number, (slot, path) in enumerate(paths.items(), 1):
                names[slot] = f"previous_{lang}{number}" if path else f"base{number}"
                if path:
                    search.weights[names[slot]] = root / path
            search.references[f"previous_{lang}"] = {"path": root / voice["reference"], "text": voice["reference_text"], "language": voice["reference_language"]}
            anchors[lang] = {**names, "ref": f"previous_{lang}", "options": voice["options"], "habit": habit(voice.get("candidate") or voice)}
            if used:
                name = f"previous_{lang}"
                anchors[lang]["reader"] = name
                search.adapters[name] = root / used["adapter"] if used["adapter"] else None
                search.pace[f"{name}_{lang}"] = used["pace"]
                search.sets[name] = tuple([root / p for p in used[k]] for k in ("style", "timbre"))
            required.append(anchors[lang])
            first[lang].append(anchors[lang])

    # 読み方をIrodoriに任せる候補。手本にする録音が、その言語で30秒以上あるときだけ使う。
    readers = {lang: [] for lang in LANGUAGES}
    if irodori.available():
        for name, file in (("tuned", "reader.safetensors"), ("half", "half_reader.safetensors")):
            if (job.dir / file).is_file():
                search.adapters[name] = job.dir / file
        for lang in LANGUAGES:
            spoken = [c for c in train if c["language"] == lang and c["seconds"] >= 2]
            if sum(c["seconds"] for c in spoken) < 30:
                continue
            spoken = random.Random(1234).sample(spoken, min(8, len(spoken)))
            for name in [n for n in ("tuned", "half", "base") if n in search.adapters]:
                search.set_pace(name, lang, spoken, search.references[refs[0]]["path"])
                readers[lang].append(name)
            first[lang] += [{**make("base", "full"), "reader": name} for name in readers[lang]]

    search.round(first, anchors, tuple(required))
    vary = lambda change: {lang: change(search.best[lang], lang) for lang in LANGUAGES}  # noqa: E731
    if not search.expired():
        search.round(vary(lambda b, _: [{**b, "ref": r} for r in refs if r != b["ref"]]), anchors)

    def tune(best: dict, _: str) -> list[dict]:
        if best.get("reader"):
            return [{**best, "pace": 0.95}, {**best, "pace": 1.05}, {**best, "s2": "half2"}] if best["s2"] == "full2" else [{**best, "pace": p} for p in (0.95, 1.05)]
        return [{**best, "options": o} for o in ({"temperature": 0.8}, {"top_k": 5}, {"temperature": 0.8, "top_k": 5}, {"top_k": 30})]

    if not search.expired():
        search.round(vary(tune), anchors)
    chance, still, rounds = random.Random(1234), 0, 0
    while still < PATIENCE and not search.expired(SEARCH_SHARE):
        rounds += 1

        def shuffle(best: dict, lang: str) -> list[dict]:
            picks = []
            for _ in range(4):
                if best.get("reader"):
                    picks.append({**best, "reader": chance.choice(readers[lang] or [best["reader"]]), "ref": chance.choice(refs), "pace": round(chance.uniform(0.93, 1.07), 2)})
                    continue
                s1, s2 = chance.choice(pairs)
                options = {"temperature": round(chance.uniform(0.7, 1.1), 2), "top_k": chance.choice([5, 10, 15, 25])}
                picks.append(chance.choice([{**best, "options": options}, make(s1, s2, chance.choice(refs), **options)]))
            return picks

        still = 0 if search.round(vary(shuffle), anchors) else still + 1

    if not search.expired():
        search.confirm(anchors)

    # 選び終えたので、最終テスト文を一度だけ測る。聞き比べの相手もここで作る。
    from .metrics import Recognizer

    def opponent(lang: str) -> dict:
        """聞き比べの相手。声が変わるなら、いままでの声と比べてもらう。"""
        best = search.best[lang]
        if anchors[lang] not in (baseline, best):
            return anchors[lang]
        others = [c for c in first[lang] if habit(c) != habit(best) and c != baseline and search.complete(c, lang) and not search.unwanted(c, lang)]
        value = (lambda c: search.pitch(c, lang).mean()) if search.by_prosody(lang) else (lambda c: search.mean(c, lang, "similarity"))
        return max(others, key=value) if others else baseline

    rivals = {lang: opponent(lang) for lang in LANGUAGES}
    trio = {lang: list({_key(c): c for c in (baseline, anchors[lang], search.best[lang], rivals[lang])}.values()) for lang in LANGUAGES}
    for candidate, lang in sorted(((c, lang) for lang in LANGUAGES for c in trio[lang]), key=lambda x: (x[0]["s1"], x[0]["s2"])):
        search.generate(candidate, lang, "test")
    search.release()
    for lang in LANGUAGES:
        for candidate in trio[lang]:
            search.listen(candidate, lang, "test")
    search.overall = None
    recognizer = Recognizer()
    for lang in LANGUAGES:
        for candidate in trio[lang]:
            search.recognise(candidate, lang, recognizer, "test")
    recognizer, kept = None, []
    for lang in LANGUAGES:
        best, anchor = search.best[lang], anchors[lang]
        if best == anchor:
            continue
        worse = not search.acceptable(best, lang, anchor, "test") or search.mean(best, lang, "error", "test") > search.mean(anchor, lang, "error", "test") + 2 * ERROR_TOLERANCE
        if search.by_prosody(lang) and len(search.real[f"test_{lang}"]) >= PROSODY_PAIRS:
            worse = worse or search.pitch(best, lang, "test").mean() < search.pitch(anchor, lang, "test").mean() - PROSODY_MARGIN
        if worse:  # 選んだ文にだけ合っていた。いままでの声を残し、候補は聞き比べに回す。
            search.best[lang], rivals[lang] = anchor, best
            kept.append(lang)

    folder = root / "profiles" / job.id
    folder.mkdir(parents=True, exist_ok=True)
    keep = lambda source, name: (shutil.copy2(source, folder / name), f"profiles/{job.id}/{name}")[1]  # noqa: E731

    def voice(candidate: dict, lang: str) -> dict:
        reference = search.references[candidate["ref"]]
        tuned = {slot: None if candidate[slot].startswith("base") else keep(search.weights[candidate[slot]], candidate[slot] + (".ckpt" if slot == "s1" else ".pth"))
                 for slot in ("s1", "s2")}
        name, reader = candidate.get("reader"), None
        if name:
            settings = search.reader(candidate, lang)
            reader = {"adapter": settings["adapter"] and keep(settings["adapter"], f"{name}.safetensors"), "pace": round(settings["pace"], 3),
                      **{k: [keep(p, f"style_{p.stem.removeprefix('style_')}.wav") for p in settings[k]] for k in ("style", "timbre")}}
        return {"variant": "tuned" if any(tuned.values()) else "base", **tuned, "reader_files": reader, "reference": keep(reference["path"], f"reference_{candidate['ref'][:12]}.wav"),
                "reference_text": reference["text"], "reference_language": reference["language"], "options": candidate["options"], "candidate": candidate}

    def score(candidate: dict, lang: str, kind: str) -> dict:
        row = {k: round(search.mean(candidate, lang, k, kind), 4) for k in ("error", "similarity", "natural")}
        near = search.pitch(candidate, lang, kind)
        return {**row, "prosody": round(float(near.mean()), 4) if len(near) >= PROSODY_PAIRS else None}

    trait = lambda c, lang, index: {k: v for k, v in search.state["wavs"][search.names(c, lang, "test")[index]].items() if k != "asr"}  # noqa: E731
    metrics = {kind: {"base": {lang: score(baseline, lang, kind) for lang in LANGUAGES},
                      "chosen": {lang: score(search.best[lang], lang, kind) for lang in LANGUAGES}} for kind in ("validation", "test")}
    comparison = {}
    for lang in LANGUAGES:
        if _key(rivals[lang]) == _key(search.best[lang]):
            continue
        for index, text in enumerate(search.sentences["test"][lang][:COMPARED]):
            files = [keep(search.out / search.names(c, lang, "test")[index], f"compare_{lang}_{index}_{who}.wav")
                     for who, c in (("chosen", search.best[lang]), ("rival", rivals[lang]))]
            match_loudness([root / name for name in files])
            comparison[f"{lang}-{index}"] = {"text": text, "chosen": files[0], "rival": files[1],
                                             "traits": {"chosen": trait(search.best[lang], lang, index), "rival": trait(rivals[lang], lang, index)}}
    data_hash = hashlib.sha256(json.dumps(sorted(c["sha256"] for c in train)).encode()).hexdigest()
    profile = {"voices": {lang: voice(search.best[lang], lang) for lang in LANGUAGES}, "rivals": {lang: voice(rivals[lang], lang) for lang in LANGUAGES},
               "metrics": metrics, "comparison": comparison, "votes": {}, "clips": len(train), "seconds": round(sum(c["seconds"] for c in train), 1),
               "held_out": held_out, "engine": VERSION, "data_sha256": data_hash}
    profile["files_sha256"] = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in folder.iterdir() if p.suffix in (".ckpt", ".pth", ".safetensors")}
    job.store.save_profile(job.id, profile)
    tried = len({name.split("/")[0] for name in search.state["wavs"]})
    return {"tried": tried, "random_rounds": rounds, "kept_by_final_test": kept, "confirmed": search.confirmed, "disliked": search.disliked, "pace": search.pace, "elapsed": round(search.state["elapsed"]), "metrics": metrics,
            "chosen": search.best, "wavs": search.state["wavs"]}
