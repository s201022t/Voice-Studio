"""ロジックだけの単体テスト（モデルは動かさない）。音質や実生成の合格を示すものではない。
使い方: python scripts/test_logic.py
"""
import json, os, sys, tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
work = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
os.environ["VOICE_STUDIO_DATA"] = work.name
sys.path.insert(0, str(ROOT / "backend")); sys.stdout.reconfigure(encoding="utf-8")
import numpy as np
import soundfile as sf
from voice_studio import gsv_runtime, metrics, optimize as O, worker_train as W
from voice_studio.manager import Manager
from voice_studio.store import Store
from voice_studio.training import Stopped

QUALITY = {"base1base2": (.60, 0), "full1full2": (.80, .10), "base1full2": (.75, 0), "half1full2": (.72, 0), "half1half2": (.65, 0), "base1half2": (.62, 0), "quarter1full2": (.74, 0)}
calls = {"synth": 0, "asr": 0}
now = {}


class Synth:
    def __init__(self, device, s1, s2):
        self.pair, self.tts = [s1, s2], self
    def init_t2s_weights(self, p): self.pair[0] = Path(p)
    def init_vits_weights(self, p): self.pair[1] = Path(p)
    def synthesize(self, text, language, ref, ref_text, ref_language, **options):
        calls["synth"] += 1
        now["score"] = now["scores"][tuple(map(str, self.pair))] + (.03 if options.get("top_k") == 5 and "temperature" not in options else 0)
        return 16000, np.full(16000, .1, "float32") * np.sin(np.arange(16000) / 9).astype("float32"), 0.1


class Similarity:
    def embed(self, path):
        if "eval" in Path(path).parts:
            s = now["score"]; return np.array([s, np.sqrt(1 - s * s)])
        return np.array([1.0, 0.0])


class Recognizer:
    def score_many(self, paths, references, language, on_item):
        for i, p in enumerate(paths):
            calls["asr"] += 1
            on_item(i, "x", now["errors"][Path(p).parent.name])


gsv_runtime.Synthesizer, metrics.SpeakerSimilarity, metrics.Recognizer = Synth, Similarity, Recognizer
rows = []
store = Store()
wave = np.sin(np.arange(16000 * 5) / 9).astype("float32") * .2
for i in range(30):
    f = f"clips/c{i}.wav"; sf.write(store.root / f, wave, 16000)
    store.add_clip(id=f"c{i}", sentence=f"文{i}", language="ja", file=f, seconds=5.0, stats={}, issues=[], sha256=str(i))
    store.accept_clip(f"c{i}"); store.set_asr(f"c{i}", "", 0.0)
splits = [c["split"] for c in store.clips()]
assert (splits.count("train"), splits.count("validation"), splits.count("test")) == (24, 3, 3), splits


def prepare(minutes=30):
    record = store.create_job({"optimize_minutes": minutes})
    job = W.Job(record["id"])
    W.write_json(job.dir / "check.json", {"train": [c["id"] for c in store.clips() if c["split"] == "train"]})
    for n in ("quarter_s1.ckpt", "half_s1.ckpt", "half_s2.pth", "s1.ckpt", "s2.pth"): (job.dir / n).write_bytes(n.encode())
    names = {"base1": gsv_runtime.S1_BASE, "base2": gsv_runtime.S2G_BASE, "half1": job.dir / "half_s1.ckpt", "half2": job.dir / "half_s2.pth", "full1": job.dir / "s1.ckpt", "full2": job.dir / "s2.pth"}
    names["quarter1"] = job.dir / "quarter_s1.ckpt"
    now["scores"] = {(str(names[k[:-5]]), str(names[k[-5:]])): v[0] for k, v in QUALITY.items()}
    class Errors(dict):
        def __missing__(self, key): return 0.0
    now["errors"] = Errors()
    bad = {"s1": "full1", "s2": "full2", "options": {}}
    original = O._key
    def key(c):
        k = original(c)
        if c["s1"] == bad["s1"] and c["s2"] == bad["s2"]: now["errors"][k] = .10
        return k
    O._key = key
    return job


job = prepare()
# 途中で止めても、測定済みの分をやり直さずに再開する
count = {"n": 0}
def stop_later():
    count["n"] += 1
    if count["n"] == 60: raise Stopped()
job.check_stop = stop_later
try: O.optimize(job, rows.append, W.write_json); raise SystemExit("FAIL: 止まらなかった")
except Stopped: pass
partial = calls["synth"]; job.check_stop = lambda: None
result = O.optimize(job, rows.append, W.write_json)
assert calls["synth"] == len(result["wavs"]), "再開時に同じ音声を作り直した"
print("停止時", partial, "合計", calls["synth"], "聞き取り", calls["asr"], "試した数", result["tried"])
profile = store.active_profile()
for lang in ("ja", "en"):
    best = result["chosen"][lang]
    assert (best["s1"], best["s2"]) == ("base1", "full2"), best  # 最も似ていても誤りが増えた full/full は選ばない
    assert best["options"] == {"top_k": 5}, best
    assert profile["voices"][lang]["variant"] == "tuned" and profile["rivals"][lang]["candidate"]["s1"] == "full1"
    assert (store.root / profile["voices"][lang]["s2"]).is_file() and profile["voices"][lang]["s1"] is None
tested = {n.split("/")[0] for n in result["wavs"] if "/test_" in n}
reported = [*result["chosen"].values(), *(profile["rivals"][lang]["candidate"] for lang in ("ja", "en"))]
reported.append({"s1": "base1", "s2": "base2", "ref": result["chosen"]["ja"]["ref"], "options": {}})  # 比較の基準
assert tested == {O._key(c) for c in reported}, "最終テスト文を探索に使った"

manager = Manager(store)
assert sum("rival" in manager.trial_audio(f"en-{i}", "a").name for i in range(6)) == 3, "AとBの割り振りが偏っている"
for i in range(6):
    name = f"ja-{i}"
    a = manager.trial_audio(name, "a"); assert a != manager.trial_audio(name, "b")
    manager.vote(name, "a" if "rival" in a.name else "b")
assert set(store.active_profile()["votes"].values()) == {"rival"}
manager.swap_voice("ja"); swapped = store.active_profile()
assert swapped["voices"]["ja"]["candidate"]["s1"] == "full1" and swapped["voices"]["en"]["candidate"]["s1"] == "base1" and set(swapped["votes"].values()) == {"chosen"}

# 時間切れでも、基準の声と今の声は必ず測る。始めてすぐ仕上げても、今の良い声を失わない
job = prepare(minutes=0.000001)
place = lambda v, k, base: str(store.root / v[k]) if v[k] else str(base)
for voice, score in ((swapped["voices"]["ja"], .80), (swapped["voices"]["en"], .75)):
    now["scores"][(place(voice, "s1", gsv_runtime.S1_BASE), place(voice, "s2", gsv_runtime.S2G_BASE))] = score
result = O.optimize(job, rows.append, W.write_json)
assert result["random_rounds"] == 0 and store.active_profile()["id"] == job.id
assert result["tried"] <= 3 and all(c["ref"].startswith("previous_") for c in result["chosen"].values()), result["chosen"]
# 文の分割と、声が出ていない生成結果の検出
from voice_studio import speech_check as C
assert C.split_sentences("「はい。」と彼は言った。そうですか！？では行きましょう。", "ja")[-1].endswith("では行きましょう。")
assert C.split_sentences('He paid 3.5 dollars. "Is that really so?" she asked.', "en")[0] == "He paid 3.5 dollars."
long = "朝早く起きて、" * 20 + "出かけました。"
assert "".join(C.split_sentences(long, "ja")) == long and max(map(len, C.split_sentences(long, "ja"))) <= 100
sentence, tone = "来週の日曜日は、久しぶりに一緒に出かける予定です。", np.sin(np.arange(16000 * 3) / 9).astype("float32") * .2
assert C.badness(C.measure(tone, 16000, sentence, "ja"), "ja") == 0
assert C.badness(C.measure(tone * 1e-5, 16000, sentence, "ja"), "ja") > 0, "無音を見逃した"
assert C.badness(C.measure(np.where(np.arange(48000) < 14000, tone, tone * .01), 16000, sentence, "ja"), "ja") > 0, "途中で消える声を見逃した"
assert abs(np.abs(C.level(tone * .1, 16000)).max() - np.abs(C.level(tone, 16000)).max()) < 1e-4 and np.abs(C.level(tone * 5, 16000)).max() < .9
from voice_studio.metrics import _kana
from voice_studio.reading import fix_reading
for text, expected in {"昨日は一日中家で過ごした。": "ジューイエデ", "午前中家にいた。": "チューイエニ", "五分ほど待つ。": "ゴフンホド", "あと5分で着く。": "ゴフンデ", "二十五分で着く。": "ニジューゴフンデ", "勝負は五分五分だ。": "ゴブゴブ", "作家の家で会った。": "サッカノイエデ"}.items():
    assert expected in _kana(fix_reading(text, "ja")).replace("・", ""), (text, _kana(fix_reading(text, "ja")))
print("PASS")
