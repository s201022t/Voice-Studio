"""新しい文を多数生成し、読み違いと途切れの頻度を測る（実モデル。GPUとCPUを使う）。

使い方: python scripts/test_speech.py 保存先フォルダ [--numbers] [--raw] [--profile ID] [--seeds 99,7]
  --numbers  数字、記号、型番を含む文を使う
  --mixed    日英が混ざる文と、数字の多い長い文章を使う
  --raw      検査と作り直しをせず、最初の生成結果をそのまま測る
  --profile  使用中の声ではなく、保存してある別の声を使う（版の比較用）
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

# 録音の台本にも自動評価にも使っていない文。
TEXTS = {
    "ja": """来週の日曜日は、久しぶりに一緒に出かける予定です。
夕方になると雲が切れて、窓の外に大きな虹が見えました。
写真を撮って友人に送ると、すぐに返事が来ました。
この資料は明日の会議で使うので、今日中に印刷しておいてください。
電車が遅れているため、到着は三十分ほど後になりそうです。
冷蔵庫に残っていた野菜で、温かいスープを作りました。
祖母は毎年春になると、庭に小さな花を植えています。
すみません、この近くに郵便局はありますか？
新しい机が届いたので、部屋の模様替えをすることにしました。
申し込みの締め切りは、今月の二十五日です。
子どもたちは公園で、暗くなるまで元気に遊んでいました。
その映画は最後まで結末が読めず、とても面白かったです。
山の上は風が強いので、上着を持っていったほうがいいですよ。
昨日買ったばかりの傘を、電車に忘れてきてしまいました。
お湯が沸いたら、火を弱めて五分ほど待ちます。
本日はお忙しい中、お集まりいただきありがとうございます。
駅前の古い喫茶店が、来月で閉店するそうです。
この問題は難しく見えますが、順番に考えれば必ず解けます。
彼は何も言わずに、静かに部屋を出ていきました。
健康のために、毎晩寝る前に軽い運動を続けています。
荷物が多いので、駅まで車で送ってもらえませんか？
空港に着いたら、まず両替を済ませておきましょう。
弟は大学で、海の生き物について研究しています。
やっと仕事が片付いたので、今夜はゆっくり休めそうです。""".split("\n"),
    "en": """We are planning to go out together next Sunday.
I took a picture and sent it to a friend, who replied right away.
Please turn off the lights before you leave the office.
The library closes at six, so we should hurry.
My sister bought a small house near the lake last spring.
How long does it take to walk to the station from here?
The soup was too hot, so she waited a few minutes.
He forgot his umbrella and got completely wet on the way home.
This recipe needs two eggs, some milk, and a little sugar.
I have never seen so many stars in the night sky.
The children were playing in the garden until it got dark.
Our flight was delayed by two hours because of the snow.
Could you speak a little more slowly, please?
She has been learning the piano since she was seven.
The new bridge will open to the public in October.
I would like to change my reservation to Friday evening.""".split("\n"),
}
# 何文も続く長い文章と、ごく短い文。
TEXTS["ja"] += """ありがとう。
本当ですか？
もう一度お願いします。
昔、ある町に小さな本屋がありました。店主は無口な人でしたが、本のことになると、いつまでも楽しそうに話してくれました。私は学校の帰りに毎日のように立ち寄り、日が暮れるまで本を読んでいました。あの店はもうありませんが、紙の匂いをかぐと、今でもあの頃を思い出します。""".split("\n")
TEXTS["en"] += """Thank you.
Are you sure?
Let me try again.
There used to be a small bookstore in my town. The owner was a quiet man, but he would talk happily for hours about the books he loved. I stopped by almost every day after school and read until it got dark. The store is gone now, but the smell of old paper still takes me back.""".split("\n")
# 数字、記号、型番を含む文（--numbers）。
NUMBERS = {
    "ja": """2026年12月29日は、火曜日です。
売り上げは前の年より20.5%増えました。
お会計は1,500円になります。
3人で1本ずつ、合計3本買いました。
電車は午前7時05分に出発します。
新しいVersion 2.5では、不具合が直りました。
このパソコンにはGTX 970が入っています。
今朝の気温は-3.5℃でした。
参加者のうち、3/4の人が賛成しました。
電話番号は03-1234-5678です。
10～20分ほどお待ちください。
令和8年4月1日から始まります。
1日に3回、8時間ごとに飲んでください。
荷物は2個で、重さは50kgです。
昨日は9時10分に着いて、4時間待ちました。
第3回の大会で、1位になりました。
人口はおよそ1億2000万人です。
ファイルの大きさは16GBもあります。
祖父は80歳で、毎朝6時に起きます。
会場は3階の305号室です。""".split("\n"),
    "en": """The meeting is on December 29, 2026.
Sales went up by 20.5% last year.
Your total comes to $1,500.
The train leaves at 7:05 a.m. tomorrow.
Version 2.5 fixed most of the problems.
My computer has a GTX 970 inside.
It was -3.5°C this morning.
About 3/4 of the people agreed.
Please call me at 555-123-4567.
It takes 10-20 minutes to get there.
She was born in 1999 and moved here in 2005.
We finished in 1st place out of 48 teams.
The bag weighs 12 kg and costs $3.50.
Room 305 is on the 3rd floor.
More than 2,000,000 people live here.
Dr. Smith will see you at 10:00.""".split("\n"),
}

# 日英が混ざる文と、数字の多い長い文章（--mixed）。
MIXED = {
    "ja": """GitHubにPushする前に、READMEを読み直してください。
このアプリはWindows 11とPython 3.12で動きます。
昨日YouTubeで、とても面白い動画を見つけました。
Wi-Fiのパスワードは、受付で聞いてください。
AIを使うと、作業の時間が半分になりました。
Thank youと言われて、少しうれしくなりました。
USBメモリを1本持ってきてください。
打ち合わせは10月3日の14時からです。場所は本社の8階で、参加者は全部で15人です。前半の30分で去年の結果を振り返り、残りの1時間で来年の予算、およそ2,400万円の使い道を決めます。資料は3部ずつ印刷して、9時半までに届けてください。""".split("\n"),
    "en": """We visited Kyoto and Osaka for 5 days in April.
Ms. Tanaka will call you back at 4:45 p.m.
The CPU runs at 3.4 GHz and has 8 GB of memory.
Please read the README before you start.
The workshop starts at 9:30 a.m. on October 3rd. There will be 15 people, and it should take about 2.5 hours. The fee is $120, but students get 20% off. Please bring your own laptop, and come to room 802 on the 8th floor.""".split("\n"),
}


def group(text: str) -> str:
    return "疑問文" if text[-1] in "？?" else "短文" if len(text) < 18 else "長文" if len(text) > 100 else "ふつうの文"


def main() -> None:
    folder, raw = Path(sys.argv[1]).resolve(), "--raw" in sys.argv
    given = lambda name: sys.argv[sys.argv.index(name) + 1] if name in sys.argv else None  # noqa: E731
    seeds = [int(n) for n in given("--seeds").split(",")] if given("--seeds") else [1234, 7, 99] if raw else [99]  # 99は検査なしで失敗が最も多かった値
    folder.mkdir(parents=True, exist_ok=True)
    import gc

    import soundfile as sf
    import torch

    from voice_studio.gsv_runtime import Synthesizer
    from voice_studio.metrics import Recognizer
    from voice_studio.speech_check import measure
    from voice_studio.reading import fix_reading
    from voice_studio.store import Store

    store = Store()
    profile, synth, items = store.active_profile(), None, []
    if given("--profile"):
        profile = next(p for p in store.profiles() if p["id"] == given("--profile"))
    path = lambda value: store.root / value if value else None  # noqa: E731
    chosen = MIXED if "--mixed" in sys.argv else NUMBERS if "--numbers" in sys.argv else TEXTS
    for language, texts in chosen.items():
        voice = profile["voices"][language]
        pair = (path(voice["s1"]), path(voice["s2"]))
        if synth is None:  # アプリと同じ読み込み方をする
            synth = Synthesizer(s1=pair[0], s2=pair[1], reading=all(store.reader(v) for v in profile["voices"].values()))
        synth.use(*pair)
        reader = store.reader(voice)
        for seed in seeds:
            for index, text in enumerate(texts):
                target = folder / f"{language}_{index:02}_{seed}.wav"
                options = {**voice["options"], "seed": seed, **({"check": False} if raw else {})}
                rate, audio, seconds = synth.synthesize(text, language, store.root / voice["reference"], voice["reference_text"], voice["reference_language"], reader=reader, **options)
                sf.write(target, audio, rate)
                items.append({"file": target.name, "language": language, "group": group(text), "text": text, "synth": round(seconds, 2), "doubtful": bool(synth.doubtful), **measure(audio, rate, fix_reading(text, language), language)})
    del synth
    gc.collect()
    torch.cuda.empty_cache()
    recognizer = Recognizer()
    for language in chosen:
        rows = [r for r in items if r["language"] == language]
        recognizer.score_many([folder / r["file"] for r in rows], [r["text"] for r in rows], language,
                              lambda i, asr, error: rows[i].update(asr=asr, error=round(error, 4)))
        wrong = [r for r in rows if r["error"] > 0]
        print(language, len(rows), "件 平均誤り", round(sum(r["error"] for r in rows) / len(rows), 4), "1割以上の誤り", sum(r["error"] >= 0.1 for r in rows), "生成秒", round(sum(r["synth"] for r in rows), 1))
        for r in sorted(wrong, key=lambda r: -r["error"])[:12]:
            print("  ", r["file"], r["error"], "速さ", round(r["speed"], 1), r["asr"])
    (folder / "result.json").write_text(json.dumps(items, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
