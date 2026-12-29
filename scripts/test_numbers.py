"""数字、記号、型番の読みの単体テスト（音声は作らない。実際の音声での確認は test_speech.py --numbers）。

日本語は、辞書を通した最後の読み（カナ）で判定する。正しい読みが複数あるものは、どれでもよい。
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

JA = {
    "2026年": "ニセンニジューロクネン", "1999年": "センキューヒャクキュージューキューネン", "令和8年": "レーワハチネン", "平成元年": "ヘーセーガンネン", "昭和64年": "ショーワロクジューヨネン",
    "12月29日": "ジューニガツニジュークニチ", "4月1日": "シガツツイタチ", "9月20日": "クガツハツカ", "7月7日": "シチガツナノカ", "2026/01/05": "ニセンニジューロクネンイチガツイツカ", "2026-12-29": "ニセンニジューロクネンジューニガツニジュークニチ", "12/29(火)": "ジューニガツニジュークニチカ",
    "午前7時05分": "ゴゼンシチジゴフン", "9時30分": "クジサンジュップン|クジサンジップン", "7:05": "シチジゴフン", "19:30": "ジュークジサンジュップン", "4時10分": "ヨジジュップン|ヨジジップン", "15分後": "ジューゴフンゴ", "8分": "ハップン|ハチフン", "3分": "サンプン", "10～20分": "ジューカラニジュップン",
    "1,500円": "センゴヒャクエン", "¥980": "キューヒャクハチジューエン", "３６０円": "サンビャクロクジューエン", "8,800円": "ハッセンハッピャクエン", "1000万円": "イッセンマンエン", "3.5万円": "サンテンゴマンエン", "$3.50": "サンドルゴジュッセント", "2,000,000人": "ニヒャクマンニン", "1億2000万人": "イチオクニセンマンニン", "0円": "ゼロエン|レーエン",
    "20.5%": "ニジュッテンゴパーセント|ニジューテンゴパーセント", "0.05秒": "レイテンゼロゴビョー|レーテンゼロゴビョー", "100％": "ヒャクパーセント", "気温は-3.5℃": "キオンワマイナスサンテンゴド", "1/2": "ニブンノイチ", "3/4": "ヨンブンノサン", "10分の3": "ジューブンノサン", "5分の1": "ゴブンノイチ",
    "1人": "ヒトリ", "2人": "フタリ", "3人": "サンニン", "4人": "ヨニン", "7人": "シチニン|ナナニン", "10人": "ジューニン", "1本": "イッポン", "2本": "ニホン", "3本": "サンボン", "6本": "ロッポン", "10本": "ジュッポン|ジッポン", "3匹": "サンビキ", "1杯": "イッパイ", "3階": "サンガイ|サンカイ", "6個": "ロッコ", "1つ": "ヒトツ", "9つ": "ココノツ", "20歳": "ハタチ|ニジュッサイ", "8歳": "ハッサイ", "3泊4日": "サンパクヨッカ", "1冊": "イッサツ", "5台": "ゴダイ",
    "1日に3回": "イチニチニサンカイ", "第3回": "ダイサンカイ", "1位": "イチイ", "No.1": "ナンバーワン", "3年ぶり": "サンネンブリ", "24時間": "ニジューヨジカン", "2、3日": "ニサンニチ", "3-5日": "サンカライツカ", "3-2で勝った": "サンタイニデカッタ|サンツイニデカッタ",
    "03-1234-5678": "ゼロサンノイチニーサンヨンノゴーロクナナハチ", "0120-123-456": "ゼロイチニーゼロノイチニーサンノヨンゴーロク", "〒100-0001": "イチゼロゼロノゼロゼロゼロイチ", "暗証番号は0123": "アンショーバンゴーワゼロイチニーサン", "007": "ゼロゼロナナ",
    "GTX 970": "ジーティーエックスキューヒャクナナジュー", "Version 2.5": "バージョンニテンゴ", "ver.3.0.1": "バージョンサンテンゼロテンイチ", "A4": "エーヨン", "F-35": "エフサンジューゴ", "USB": "ユーエスビー", "3D": "スリーディー", "4K": "ヨンケー", "README": "リードミー", "PDF": "ピーディーエフ",
    "100km/h": "ジソクヒャッキロ|ジソクヒャクキロ", "50kg": "ゴジュッキログラム|ゴジューキログラム", "16GB": "ジューロクギガバイト", "1.5L": "イッテンゴリットル|イチテンゴリットル", "200m²": "ニヒャクヘーホーメートル", "1920×1080": "センキューヒャクニジューカケルセンハチジュー", "1+1=2": "イチタスイチワニ",
}
# 数字を含まない文や、もともと漢数字の文は、1文字も変えない。
UNCHANGED = ["十分に休んだ。", "一人で行く。", "三十分ほどかかる。", "五分五分だ。", "He said OK.", "I'm fine.", "NASAの写真。", "STOPと書いてある。"]
EN = {
    "December 29, 2026": "December twenty-ninth, twenty twenty-six", "In 1999 and 2005.": "In nineteen ninety-nine and two thousand five.", "the 1990s": "the nineteen nineties", "12/29/2026": "December twenty-ninth, twenty twenty-six",
    "at 7:05 a.m. today": "at seven oh five AM today", "at 10:00.": "at ten o'clock.", "Leave at 3 p.m.": "Leave at three PM.", "$1,500": "one thousand five hundred dollars", "$3.50": "three dollars and fifty cents", "$2.5 million": "two point five million dollars", "$1": "one dollar",
    "20.5%": "twenty point five percent", "1/2": "one half", "3/4": "three quarters", "2 1/2 miles": "two and a half miles", "the 1st, 22nd": "the first, twenty-second", "555-123-4567": "five five five, one two three, four five six seven", "555-0199": "five five five, oh one nine nine",
    "Version 2.5": "Version two point five", "v3.0.1": "version three point zero point one", "GTX 970": "GTX nine seventy", "RTX 4070": "RTX forty seventy", "Room 305": "Room three oh five", "No. 5": "number five", "-3.5°C": "minus three point five degrees Celsius", "60 mph": "sixty miles per hour", "1 kg": "one kilogram",
    "2,000,000 people": "two million people", "1500 people": "one thousand five hundred people", "10-20 minutes": "ten to twenty minutes", "007": "oh oh seven", "ZIP code 90210": "ZIP code nine oh two one oh", "Dr. Smith": "Doctor Smith", "I have 3 cats.": "I have three cats.",
}


def main() -> None:
    import pyopenjtalk
    from voice_studio.reading import fix_reading

    wrong = []
    for text, expected in JA.items():
        for sentence in (f"{text}です。", f"それは{text}と書いてある。" if not text.startswith("気温") else f"{text}。"):
            said = fix_reading(sentence, "ja")
            kana = re.sub(r"[^ァ-ヶー]", "", pyopenjtalk.g2p(said, kana=True))
            if not any(option in kana for option in expected.split("|")) or re.search(r"\d", said):
                wrong.append((sentence, said, kana))
    wrong += [(t, fix_reading(t, "en" if t.isascii() else "ja"), "変えてはいけない") for t in UNCHANGED if fix_reading(t, "en" if t.isascii() else "ja") != t]
    wrong += [(t, fix_reading(t, "en"), e) for t, e in EN.items() if fix_reading(t, "en") != e]
    total = len(JA) * 2 + len(UNCHANGED) + len(EN)
    print(f"{total - len(wrong)} / {total} 件が正しい読み")
    for row in wrong:
        print("  NG", *row)
    sys.exit(bool(wrong))


if __name__ == "__main__":
    main()
