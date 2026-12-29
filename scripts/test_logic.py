"""ロジックだけの単体テスト（モデルは動かさない）。音質や実生成の合格を示すものではない。
使い方: python scripts/test_logic.py （4つの部分を同時に動かす。番号を付けるとその部分だけ）
"""
import json, os, subprocess, sys, tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if len(sys.argv) < 2:
    parts = [subprocess.Popen([sys.executable, __file__, str(n)]) for n in range(1, 5)]
    failed = [n for n, part in enumerate(parts, 1) if part.wait()]
    print("FAIL" if failed else "PASS", *failed)
    raise SystemExit(bool(failed))
work = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
os.environ["VOICE_STUDIO_DATA"] = work.name
sys.path.insert(0, str(ROOT / "backend")); sys.stdout.reconfigure(encoding="utf-8")
import numpy as np
import soundfile as sf
from voice_studio import gsv_runtime, irodori, metrics, naturalness, prosody, optimize as O, worker_train as W
from voice_studio.manager import Manager
from voice_studio.store import Store
from voice_studio.training import Stopped

QUALITY = {"base1base2": (.60, 0), "full1full2": (.80, .10), "base1full2": (.75, 0), "half1full2": (.72, 0), "half1half2": (.65, 0), "base1half2": (.62, 0), "quarter1full2": (.74, 0)}
calls = {"synth": 0, "asr": 0}
now = {}


class Synth:
    def __init__(self, device, s1, s2):
        self.pair = [s1, s2]
    def use(self, s1, s2): self.pair = [Path(s1), Path(s2)]
    def synthesize(self, text, language, ref, ref_text, ref_language, reader=None, **options):
        calls["synth"] += 1
        if reader:  # 高さの動きの近さを音の大きさで表す（下のprosodyの代わりと対）
            now["score"] = now.get("reader_score", .80)
            near = now["pitch"]["tuned" if reader["adapter"] else "base"]
            if isinstance(near, tuple):  # 最初の種だけ運がよい候補
                near = near["seed" in options]
            return 16000, np.full(48000, .1 + .1 * near, "float32") * np.sin(np.arange(48000) / 9).astype("float32"), 0.1
        now["score"] = now["scores"][tuple(map(str, self.pair))] + (.03 if options.get("top_k") == 5 and "temperature" not in options else 0)
        return 16000, np.full(48000, .1, "float32") * np.sin(np.arange(48000) / 9).astype("float32"), 0.1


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


class Overall:
    def score(self, audio): return 3.0


irodori.available = lambda: now.get("irodori", False)
naturalness.Overall = Overall
prosody.track = lambda audio: {"near": (float(np.abs(audio).max()) - .1) / .1}
prosody.describe = lambda curve, text, language: {"spread": 2.0}
prosody.compare = lambda audio, curve, real, real_curve: {"pitch_fit": curve["near"]}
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
    for n in ("reader.safetensors", "quarter_s1.ckpt", "half_s1.ckpt", "half_s2.pth", "s1.ckpt", "s2.pth"): (job.dir / n).write_bytes(n.encode())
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


place = lambda v, k, base: str(store.root / v[k]) if v[k] else str(base)
place_now = lambda: [now["scores"].__setitem__((place(v, "s1", gsv_runtime.S1_BASE), place(v, "s2", gsv_runtime.S2G_BASE)), .80) for v in store.active_profile()["voices"].values()]


def first_voice():
    """比べる相手になる、いままでの声を作る。"""
    O.optimize(prepare(minutes=0.000001), rows.append, W.write_json)


def by_similarity():
    # ここからは、同じ文の本人の録音が足りず、類似度で選ぶ場合
    O.PROSODY_PAIRS = 99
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
    for voice, score in ((swapped["voices"]["ja"], .80), (swapped["voices"]["en"], .75)):
        now["scores"][(place(voice, "s1", gsv_runtime.S1_BASE), place(voice, "s2", gsv_runtime.S2G_BASE))] = score
    result = O.optimize(job, rows.append, W.write_json)
    assert result["random_rounds"] == 0 and store.active_profile()["id"] == job.id
    assert result["tried"] <= 3 and all(c["ref"].startswith("previous_") for c in result["chosen"].values()), result["chosen"]


def by_prosody():
    O.PROSODY_PAIRS = 99
    first_voice()
    # 同じ文の本人の録音が足りる言語では、類似度ではなく抑揚の近さで読み方を選び、いままでの声を聞き比べの相手にする
    O.PROSODY_PAIRS, now["irodori"], now["pitch"] = 3, True, {"tuned": .9, "base": .5}
    job = prepare()
    place_now(); before = store.active_profile()
    result = O.optimize(job, rows.append, W.write_json); profile = store.active_profile()
    assert result["chosen"]["ja"]["reader"] == "tuned" and "reader" not in result["chosen"]["en"], result["chosen"]
    files = profile["voices"]["ja"]["reader_files"]
    assert (store.root / files["adapter"]).is_file() and files["style"] and all((store.root / f).is_file() for f in files["style"] + files["timbre"])
    assert store.reader(profile["voices"]["ja"])["pace"] == files["pace"]
    assert profile["rivals"]["ja"]["candidate"]["ref"] == "previous_ja" and profile["comparison"]["ja-0"]["traits"]["chosen"]["similarity"] == .8
    # 組み込んだ声も、次の自動改善で「いままでの声」として引き継ぐ。声質が大きく悪い候補は、抑揚が近くても採らない
    now["pitch"], now["reader_score"] = {"tuned": .9, "base": .99}, .80
    job = prepare(minutes=0.000001); place_now()
    result = O.optimize(job, rows.append, W.write_json)
    assert result["chosen"]["ja"]["reader"] == "previous_ja" and store.active_profile()["voices"]["ja"]["reader_files"]["pace"] == files["pace"]
    store.save_profile("old", before); now["reader_score"] = .60
    job = prepare(); place_now()
    result = O.optimize(job, rows.append, W.write_json)
    assert not result["chosen"]["ja"].get("reader"), "声質が大きく下がった候補を採った"


def few_recordings():
    O.PROSODY_PAIRS = 99
    first_voice()
    now["irodori"] = True
    # 検証用の録音が足りないときは学習用の文で補い、その文を覚えた読み方の重みは候補にしない
    O.PROSODY_PAIRS, now["reader_score"], now["pitch"] = 8, .80, {"tuned": .9, "base": .5}
    job = prepare(); place_now()
    result = O.optimize(job, rows.append, W.write_json)
    assert result["chosen"]["ja"]["reader"] == "tuned" and result["wavs"], result["chosen"]
    keys = {n.split("/")[0] for n in result["wavs"] if "/validation_ja_" in n}
    assert O._key({"s1": "full1", "s2": "full2", "ref": "c0", "options": {}}) not in keys, "答えを覚えた重みを比べた"
    # 最初の種だけ点が高い候補は、種を変えて測り直した時点で落ちる
    before = store.profiles()[0]; store.save_profile("again", before)
    O.PROSODY_PAIRS, now["pitch"] = 3, {"tuned": .9, "base": (.99, .1)}
    job = prepare(); place_now()
    result = O.optimize(job, rows.append, W.write_json)
    assert result["chosen"]["ja"]["reader"] == "tuned" and len(result["confirmed"]["ja"]) >= 3, (result["chosen"], result["confirmed"])


def rules():
    # 本人の好みは、回答が5つ以上で8割以上そろったときだけ使う
    voice = lambda **c: {"candidate": {"s1": "base1", "s2": "full2", "ref": "r", "options": {}, **c}}
    rated = lambda n, other: {"voices": {"ja": voice(s1="quarter1")}, "rivals": {"ja": voice()}, "votes": {f"ja-{i}": "chosen" if i < n else other for i in range(6)}}
    assert O.preferences([rated(5, "rival")]) == [("ja", {"s1": "base"})]
    assert O.preferences([rated(4, "rival")]) == [] and O.preferences([rated(4, "same")]) == []
    # 学習の見張り: 熱ければ冷えるまで待ち、空き容量が少なければ止める
    from voice_studio import watch
    heats, naps = iter([90, 85, 77]), []
    assert watch.Watch(ROOT, 0, lambda: next(heats), naps.append).problem() is None and len(naps) == 2
    floor, watch.DISK_FLOOR = watch.DISK_FLOOR, 10**18
    assert "空き容量" in watch.Watch(ROOT, 0, lambda: None).problem()
    watch.DISK_FLOOR = floor
    # 生成の失敗を、対処の分かる言葉にする
    from voice_studio.worker_synth import explain
    assert "GPUメモリ" in explain(RuntimeError("CUDA out of memory. Tried")) and "壊れて" in explain(EOFError("Ran out of input"))
    assert "空き容量" in explain(OSError(28, "No space left on device")) and explain(ValueError("読み上げる文を入力してください。")).startswith("読み上げる")
    assert "もう一度" in explain(KeyError("x"))
    # 台帳の控えと、壊れたときの復元
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        first = Store(Path(folder), guard=True)
        first.save_profile("voice", {"voices": {}})
        for damage in (lambda b: b"x" * len(b), lambda b: b[:len(b) // 2], lambda b: b""):
            for extra in Path(folder).glob("studio.sqlite3-*"):
                extra.unlink()
            first.path.write_bytes(damage(first.path.read_bytes()))
            again = Store(Path(folder), guard=True)
            assert again.notice and [p["id"] for p in again.profiles()] == ["voice"], "控えから戻らない"
            assert Store(Path(folder), guard=True).notice is None
        assert len(list(Path(folder).glob("studio.broken-*"))) >= 1, "壊れた台帳を残していない"
    # 文の分割と、声が出ていない生成結果の検出
    from voice_studio import speech_check as C
    assert C.split_sentences("「はい。」と彼は言った。そうですか！？では行きましょう。", "ja")[-1].endswith("では行きましょう。")
    assert len(C.split_sentences("Yesterday evening I met Dr. Smith at the old station. The first train leaves at 7:05 a.m. tomorrow.", "en")) == 2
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
    for text, expected in {"昨日は一日中家で過ごした。": "ジューイエデ", "午前中家にいた。": "チューイエニ", "五分ほど待つ。": "ゴフンホド", "あと5分で着く。": "ゴフンデ", "二十五分で着く。": "ニジューゴフンデ", "勝負は五分五分だ。": "ゴブゴブ", "作家の家で会った。": "サッカノイエデ",
                           "朝の市場で野菜を買う。": "イチバデ", "市場の動向を見る。": "シジョーノ", "人気のない夜道。": "ヒトケノ", "人気のない商品。": "ニンキノ", "説明会を行った。": "ヲオコナッタ", "同じ道を行った。": "ミチヲイッタ", "辛いラーメンだ。": "カライ", "辛い別れ。": "ツライ",
                           "財布は空だった。": "ワカラダッタ", "空の瓶を捨てる。": "カラノ", "空が晴れた。": "ソラガ", "表に出て待つ。": "オモテニ", "結果を表にまとめる。": "ヒョーニ", "大きな木の下で休む。": "キノシタ", "お腹が空いた。": "ガスイタ", "一行ずつ読む。": "イチギョー", "一行は駅に着いた。": "イッコー"}.items():
        assert expected in _kana(fix_reading(text, "ja")).replace("・", ""), (text, _kana(fix_reading(text, "ja")))


[by_similarity, by_prosody, few_recordings, rules][int(sys.argv[1]) - 1]()
