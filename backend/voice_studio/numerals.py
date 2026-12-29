"""数字、記号、単位、型番を、文脈に合った読みが1つに決まる書き方へ直す。

読み方を決めるモデルと声質のモデルは、別々に数字を解釈する。先に言葉へ直して、両方に同じ読みを渡す。
日本語は、辞書が正しく読める漢数字を基本にし、読み違えるもの（五分など）だけをかなにする。
"""
from __future__ import annotations

import re
import unicodedata

# ---- 日本語 ----
_DIGITS = "〇一二三四五六七八九"
_SPOKEN = ("ゼロ", "イチ", "ニー", "サン", "ヨン", "ゴー", "ロク", "ナナ", "ハチ", "キュー")
_MINUTES = {5: "ごふん", 8: "はっぷん"}
_LETTERS = dict(zip("ABCDEFGHIJKLMNOPQRSTUVWXYZ", "エー ビー シー ディー イー エフ ジー エイチ アイ ジェー ケー エル エム エヌ オー ピー キュー アール エス ティー ユー ブイ ダブリュー エックス ワイ ゼット".split()))
# 母音を含んでいても、1文字ずつ読む略語。
_SPELLED = set("AI API ATM CEO CIA CPU DIY DNA EU FAQ FBI GPU IBM ICU ID IOC IT KO OK OS PDCA PTA SOS UFO UI UK URL US USA USB UV UX WHO".split())
_WORDS_JA = {"3D": "スリーディー", "2D": "ツーディー", "4K": "ヨンケー", "8K": "ハチケー", "4G": "フォージー", "5G": "ファイブジー", "OK": "オーケー", "README": "リードミー"}
_UNITS_JA = {
    "km/h": "キロ", "kWh": "キロワットアワー", "km²": "平方キロメートル", "km2": "平方キロメートル", "m²": "平方メートル", "m2": "平方メートル", "m³": "立方メートル", "m3": "立方メートル",
    "km": "キロメートル", "cm": "センチ", "mm": "ミリ", "kg": "キログラム", "mg": "ミリグラム", "ml": "ミリリットル", "mL": "ミリリットル", "dB": "デシベル",
    "TB": "テラバイト", "GB": "ギガバイト", "MB": "メガバイト", "KB": "キロバイト", "GHz": "ギガヘルツ", "MHz": "メガヘルツ", "kHz": "キロヘルツ", "Hz": "ヘルツ",
    "Mbps": "メガビーピーエス", "Gbps": "ギガビーピーエス", "fps": "エフピーエス", "kW": "キロワット", "mAh": "ミリアンペアアワー", "px": "ピクセル", "kcal": "キロカロリー", "ms": "ミリ秒",
    "℃": "度", "°C": "度", "°": "度", "%": "パーセント", "g": "グラム", "m": "メートル", "L": "リットル", "W": "ワット", "V": "ボルト",
}
_UNIT_JA = "|".join(re.escape(u) for u in sorted(_UNITS_JA, key=len, reverse=True))
_NUM = r"\d{1,3}(?:,\d{3})+(?!\d)|\d+"
_ID_WORDS = r"(?:番号|コード|パスワード|暗証|ID|型番|品番)[はがをのも:：、\s]*(?:は|が)?\s*"
_COUNTED = r"\s*(?:[万億兆年月日時分秒円人個本枚回階歳才台件名点度位倍割%℃]|[a-zA-Z]{1,4}\b)"


def kanji(value: int) -> str:
    if value == 0:
        return "ゼロ"
    if value >= 10**16:
        return spell(str(value))
    result = ""
    for unit, name in ((10**12, "兆"), (10**8, "億"), (10**4, "万")):
        if value >= unit:
            head, value = divmod(value, unit)
            result += ("一" if head == 1000 else "") + kanji(head) + name
    for unit, name in ((1000, "千"), (100, "百"), (10, "十")):
        head, value = divmod(value, unit)
        if head:
            result += ("" if head == 1 else _DIGITS[head]) + name
    return result + (_DIGITS[value] if value else "")


def spell(digits: str) -> str:
    return "".join(_SPOKEN[int(d)] for d in digits if d.isdigit())


def _number(text: str) -> str:
    """整数か小数（1,500 / 20.5 / 2.5.1）。小数点以下は1桁ずつ読む。"""
    head, *rest = text.replace(",", "").split(".")
    if not rest:
        return spell(head) if len(head) > 1 and head[0] == "0" else kanji(int(head))
    return "点".join([kanji(int(head)) if head != "0" else "零", *("".join(_DIGITS[int(d)] if d != "0" else "ゼロ" for d in part) for part in rest)])


def _minutes(value: int) -> str:
    if value and value % 10 in _MINUTES:
        return (kanji(value - value % 10) if value >= 10 else "") + _MINUTES[value % 10]
    return "じゅっぷん" if value == 10 else kanji(value) + "分"


def _clock(match: re.Match) -> str:
    hour, minute, second = int(match[1]), int(match[2]), match[3]
    if hour > 29 or minute > 59:
        return match[0]
    return f"{kanji(hour)}時" + (_minutes(minute) if minute or second else "") + (f"{kanji(int(second))}秒" if second else "")


def _slashes(match: re.Match) -> str:
    left, right, day = int(match[1]), int(match[2]), match[3]
    if not day and 0 < left < right <= 10:
        return f"{kanji(right)}分の{kanji(left)}"
    if 1 <= left <= 12 and 1 <= right <= 31:
        return f"{kanji(left)}月{kanji(right)}日" + (day or "")
    return f"{kanji(right)}分の{kanji(left)}{day or ''}"


def _letters_ja(match: re.Match) -> str:
    word = match[0]
    if word in _SPELLED or not re.search("[AEIOU]", word):
        return "".join(_LETTERS[c] for c in word)
    return word


def _range(match: re.Match) -> str:
    left, mark, right, after = match[1], match[2], match[3], match.string[match.end():][:4]
    if mark in "~〜～":
        return f"{left}から{right}"
    return f"{left}対{right}" if re.match("で(?:勝|負|敗|引)|の(?:勝|逆転|引き分け)", after) else f"{left}から{right}" if re.match(_COUNTED, after) else f"{left}の{right}"


_WEEKDAY = r"[(（][月火水木金土日祝・]+[)）]"
_JA = [
    (re.compile(r"(?:〒\s*|(?<=郵便番号)([はが、:\s]*))(\d{3})-(\d{4})(?!\d)"), lambda m: f"{m[1] or ''}{spell(m[2])}の{spell(m[3])}"),
    (re.compile(r"(?<![\d-])\(?(0\d{1,4})\)?[-\s](\d{1,4})-(\d{3,4})(?![\d-])"), lambda m: "の、".join(map(spell, m.groups()))),
    (re.compile(rf"({_ID_WORDS})(\d[\d-]{{2,}})(?!{_COUNTED})(?![\d.,])"), lambda m: m[1] + "の、".join(map(spell, m[2].strip("-").split("-")))),
    (re.compile(r"(?<!\d)(\d{4})[/\-.](\d{1,2})[/\-.](\d{1,2})(?![\d/])"), lambda m: f"{int(m[1])}年{int(m[2])}月{int(m[3])}日" if int(m[2]) <= 12 and int(m[3]) <= 31 else m[0]),
    (re.compile(r"(?<![\d:])(\d{1,2}):(\d{2})(?::(\d{2}))?(?![\d:])"), _clock),
    (re.compile(r"(?<![\d.])(\d{1,3}):(\d{1,3})(?![\d.])"), r"\1対\2"),
    (re.compile(rf"(?<![\d/.])(\d{{1,3}})/(\d{{1,3}})({_WEEKDAY})?(?![\d/])"), _slashes),
    (re.compile(r"(\d+)分の(\d+)"), lambda m: f"{kanji(int(m[1]))}分の{kanji(int(m[2]))}"),
    (re.compile(r"(?i)(?<![A-Za-z])(?:version|ver\.?|v)\s*(?=\d)"), "バージョン"),
    (re.compile(r"(?:No\.|№|#)\s*(?=\d)"), "ナンバー"),
    (re.compile(r"ナンバー1(?![\d.,])"), "ナンバーワン"),
    (re.compile(rf"[¥￥]\s*({_NUM})"), r"\1円"),
    (re.compile(rf"\$\s*({_NUM})\.(\d\d)(?!\d|\s*[万億兆])"), lambda m: f"{m[1]}ドル" + (f"{int(m[2])}セント" if int(m[2]) else "")),
    (re.compile(rf"\$\s*((?:{_NUM})(?:\.\d+)?)(\s*[万億兆])?"), r"\1\2ドル"),
    (re.compile(rf"€\s*((?:{_NUM})(?:\.\d+)?)(\s*[万億兆])?"), r"\1\2ユーロ"),
    (re.compile(r"(?<![A-Za-z0-9)）.])[-−▲](?=\d)"), "マイナス"),
    (re.compile(r"(?<![\d-])(\d+)-(\d+)-(\d+)(?![\d-])"), r"\1の\2の\3"),
    (re.compile(r"(?<![\dA-Za-z.-])(\d(?:[\d,.]*\d)?)\s*([-~〜～–])\s*(\d(?:[\d,.]*\d)?)"), _range),
    (re.compile(rf"(?<!時速)(?<![\d.,])((?:{_NUM})(?:\.\d+)?)\s*km/h"), r"時速\1キロ"),
    (re.compile(r"(?<=\d)\s*[×✕]\s*(?=\d)"), "かける"),
    (re.compile(r"(?<=\d)\s*\+\s*(?=\d)"), "たす"),
    (re.compile(r"(?<=\d)\s*=\s*(?=\d)"), "は"),
    (re.compile(r"(?<![A-Za-z0-9])(?:[23]D|[48]K|[45]G|OK|README)(?![A-Za-z0-9])"), lambda m: _WORDS_JA[m[0]]),
    (re.compile(rf"(?<=\d)\s*({_UNIT_JA})(?![A-Za-z])"), lambda m: _UNITS_JA[m[1]]),
    (re.compile(r"(?<![\d.,])0(\d)(?=[年月日時分秒])"), r"\1"),
    (re.compile(r"(?<![\d.,])(\d+)分(?!の[〇一二三四五六七八九十\d]|割|咲)"), lambda m: _minutes(int(m[1]))),
    (re.compile(r"(?<![\d.,])1000(?=[万億兆])"), "一千"),
    (re.compile(r"(?<![A-Za-z])[A-Z]{2,5}(?![A-Za-z])"), _letters_ja),
    (re.compile(r"(?<![A-Za-z])[A-Z](?=-?\d)"), lambda m: _LETTERS[m[0]]),
    (re.compile(r"(?<=[ァ-ヶーA-Za-z])[-\s]+(?=\d)"), ""),
    (re.compile(rf"(?:{_NUM})(?:\.\d+)*"), lambda m: _number(m[0])),
]


def _japanese(text: str) -> str:
    # 全角の数字と英字、数字に続く記号だけを半角にする。ほかの文字は変えない。
    text = re.sub(r"[０-９Ａ-Ｚａ-ｚ％]", lambda m: unicodedata.normalize("NFKC", m[0]), text)
    text = re.sub(r"(?<=\d)[，．：／－](?=\d)", lambda m: unicodedata.normalize("NFKC", m[0]), text)
    if not re.search(r"[0-9A-Z]", text):
        return text
    for pattern, replacement in _JA:
        text = pattern.sub(replacement, text)
    return text


# ---- 英語 ----
_MONTHS = "January February March April May June July August September October November December".split()
_MONTH = rf"(?:{'|'.join(_MONTHS)}|(?:Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sept?|Oct|Nov|Dec)\b\.?)"
_UNITS_EN = {
    "km/h": "kilometers per hour", "mph": "miles per hour", "km": "kilometers", "cm": "centimeters", "mm": "millimeters", "kg": "kilograms", "mg": "milligrams", "ml": "milliliters", "mL": "milliliters",
    "lbs": "pounds", "lb": "pounds", "oz": "ounces", "ft": "feet", "TB": "terabytes", "GB": "gigabytes", "MB": "megabytes", "KB": "kilobytes", "GHz": "gigahertz", "MHz": "megahertz", "kHz": "kilohertz", "Hz": "hertz",
    "kWh": "kilowatt hours", "kW": "kilowatts", "fps": "frames per second", "ms": "milliseconds", "°C": "degrees Celsius", "℃": "degrees Celsius", "°F": "degrees Fahrenheit", "%": "percent", "m": "meters", "g": "grams", "L": "liters", "W": "watts", "V": "volts",
}
_UNIT_EN = "|".join(re.escape(u) for u in sorted(_UNITS_EN, key=len, reverse=True))
_TITLES = {"Dr": "Doctor", "Mr": "Mister", "Mrs": "Missus", "Ms": "Miz", "Prof": "Professor", "vs": "versus", "approx": "approximately", "etc": "et cetera"}
_CURRENCY = {"$": ("dollar", "cent"), "£": ("pound", "penny"), "€": ("euro", "cent"), "¥": ("yen", "")}
_engine = None


def _words(value, **options) -> str:
    global _engine
    if _engine is None:
        import inflect

        _engine = inflect.engine()
    return _engine.number_to_words(value, andword="", **options).replace(",", "")


def _ordinal(value: int) -> str:
    words = _words(value)  # inflectは数字の並びに序数の語尾を付けられる
    return _engine.ordinal(words)


def _digits_en(text: str) -> str:
    return " ".join("oh" if d == "0" else _words(int(d)) for d in text if d.isdigit())


def _pairs(value: int) -> str:
    """年や型番の読み方（1999なら nineteen ninety-nine、970なら nine seventy）。"""
    head, tail = divmod(value, 100)
    if value < 100 or 2000 <= value < 2010 or (value % 1000 == 0):
        return _words(value)
    return f"{_words(head)} {'hundred' if tail == 0 else 'oh ' + _words(tail) if tail < 10 else _words(tail)}"


def _number_en(text: str) -> str:
    head, *rest = text.replace(",", "").split(".")
    if not rest:
        return _digits_en(head) if len(head) > 1 and head[0] == "0" else _words(int(head)) if len(head) < 16 else _digits_en(head)
    return " point ".join([_words(int(head)), *(" ".join(_words(int(d)) for d in part) for part in rest)])


def _money(match: re.Match) -> str:
    unit, cent = _CURRENCY[match[1]]
    amount, scale = match[2].replace(",", ""), match[3]
    plural = lambda n, word: word if n == 1 or word == "yen" else "pence" if word == "penny" else word + "s"  # noqa: E731
    if scale:
        return f"{_number_en(amount)} {scale} {plural(2, unit)}"
    whole, _, part = amount.partition(".")
    if len(part) == 2 and cent:
        dollars, cents = int(whole), int(part)
        spoken = [f"{_words(n)} {plural(n, word)}" for n, word in ((dollars, unit), (cents, cent)) if n]
        return " and ".join(spoken) or f"zero {plural(0, unit)}"
    return f"{_number_en(amount)} {plural(float(amount), unit)}"


def _half(match: re.Match, half: str) -> str:
    """a.m. の最後の点が文の終わりも兼ねているなら、点を残す。"""
    after = match.string[match.end():]
    return f" {half.upper()}M" + ("." if match[0].endswith(".") and (not after.strip() or re.match(r"\s+[A-Z]", after)) else "")


def _clock_en(match: re.Match) -> str:
    hour, minute, half = int(match[1]), int(match[2]), match[3]
    if hour > 24 or minute > 59:
        return match[0]
    spoken = _words(hour) + ("" if minute == 0 and half else " o'clock" if minute == 0 and hour <= 12 else " hundred" if minute == 0 else f" oh {_words(minute)}" if minute < 10 else f" {_words(minute)}")
    return spoken + (_half(match, half) if half else "")


def _fraction_en(match: re.Match) -> str:
    left, right = int(match[1]), int(match[2])
    if right == 0 or left >= right:
        return f"{_words(left)} over {_words(right)}"
    name = {2: "half", 4: "quarter"}.get(right) or _ordinal(right)
    return f"{_words(left)} {name}{'' if left == 1 else 's'}"


def _date_en(month: int, day: int, year: str | None, whole: str) -> str:
    if not (1 <= month <= 12 and 1 <= day <= 31):
        return whole
    return f"{_MONTHS[month - 1]} {_ordinal(day)}" + (f", {_pairs(int(year))}" if year else "")


def _month_name(text: str) -> str:
    return next(m for m in _MONTHS if m.startswith(text[:3]))


def _model_en(match: re.Match) -> str:
    digits = match[2]
    return f"{match[1]} " + (_digits_en(digits) if digits[0] == "0" or len(digits) > 4 else _pairs(int(digits)))


def _singular(match: re.Match) -> str:
    unit = _UNITS_EN[match[2]]
    single = {"feet": "foot", "gigahertz": unit, "hertz": unit}.get(unit) or (re.sub(r"^(\w+)s\b", r"\1", unit) if unit != "percent" and "hertz" not in unit else unit)
    return f"{match[1]} {single if match[1] == '1' else unit}"


_EN = [
    (re.compile(r"\b(Dr|Mr|Mrs|Ms|Prof|vs|approx|etc)\."), lambda m: _TITLES[m[1]]),
    (re.compile(r"\be\.g\.,?"), "for example,"),
    (re.compile(r"\bi\.e\.,?"), "that is,"),
    (re.compile(r"(?:\+1[-\s])?\(?(?<!\d)(\d{3})\)?[-\s.](\d{3})[-.](\d{4})(?!\d)"), lambda m: ", ".join(map(_digits_en, m.groups()))),
    (re.compile(r"(?<!\d)(\d{3})-(\d{4})(?![\d-])"), lambda m: ", ".join(map(_digits_en, m.groups()))),
    (re.compile(r"(?i)\b((?:zip(?: code)?|code|pin|password|id)(?: number)?(?: is|:)?\s+)(\d{3,})\b(?![.,]\d)"), lambda m: m[1] + _digits_en(m[2])),
    (re.compile(r"(?<!\d)(\d{4})[-/](\d{1,2})[-/](\d{1,2})(?!\d)"), lambda m: _date_en(int(m[2]), int(m[3]), m[1], m[0])),
    (re.compile(r"(?<!\d)(\d{1,2})/(\d{1,2})/(\d{4})(?!\d)"), lambda m: _date_en(int(m[1]), int(m[2]), m[3], m[0])),
    (re.compile(rf"\b({_MONTH})\s+(\d{{1,2}})(?:st|nd|rd|th)?(?:,?\s+(\d{{4}}))?\b(?![:\d])"), lambda m: f"{_month_name(m[1])} {_ordinal(int(m[2]))}" + (f", {_pairs(int(m[3]))}" if m[3] else "")),
    (re.compile(rf"\b(\d{{1,2}})(?:st|nd|rd|th)?\s+({_MONTH})(?:,?\s+(\d{{4}}))?\b"), lambda m: f"the {_ordinal(int(m[1]))} of {_month_name(m[2])}" + (f", {_pairs(int(m[3]))}" if m[3] else "")),
    (re.compile(r"(?<![\d:])(\d{1,2}):(\d{2})(?!\d)(?:\s*([aApP])\.?[mM]\b\.?)?"), _clock_en),
    (re.compile(r"\b(\d{1,2})\s*([aApP])\.?[mM]\b\.?"), lambda m: _words(int(m[1])) + _half(m, m[2])),
    (re.compile(rf"([$£€¥])\s*((?:{_NUM})(?:\.\d+)?)(?:\s*(hundred|thousand|million|billion|trillion)\b)?"), _money),
    (re.compile(r"\b(\d{2})(\d)0s\b"), lambda m: f"{_words(int(m[1]))} " + ("hundreds" if m[2] == "0" else _words(int(m[2]) * 10)[:-1] + "ies")),
    (re.compile(r"\b24/7\b"), "twenty-four seven"),
    (re.compile(r"(?<![\d/.])(\d+) (\d+)/(\d+)(?![\d/])"), lambda m: f"{_words(int(m[1]))} and {_fraction_en(re.match(r'(.+)/(.+)', m[2] + '/' + m[3])).replace('one ', 'a ', 1)}"),
    (re.compile(r"(?<![\d/.])(\d{1,3})/(\d{1,3})(?![\d/])"), _fraction_en),
    (re.compile(rf"\b({_NUM})(?:st|nd|rd|th)\b"), lambda m: _ordinal(int(m[1].replace(",", "")))),
    (re.compile(r"\b(?:No\.|№|#)\s*(?=\d)"), "number "),
    (re.compile(r"#(?=\d)"), "number "),
    (re.compile(r"(?i)\b(?:ver\.?|v)\s*(?=\d)"), "version "),
    (re.compile(r"(?i)\b(room|flight|route|highway|bus|suite|apartment|[A-Z]{2,5})[\s-]+(\d{3,})\b(?![.,]\d)(?!\s*(?:people|times|years|days))"), lambda m: _model_en(m) if m[1].isupper() or m[1].lower() in ("room", "flight", "route", "highway", "bus", "suite", "apartment") else m[0]),
    (re.compile(r"\b([A-Z]{1,5})(\d{1,4})\b(?![.,]\d)"), _model_en),
    (re.compile(r"(?<![\w)])[-−](?=\d)"), "minus "),
    (re.compile(r"(?<=\d)\s*[–~-]\s*(?=\d)"), " to "),
    (re.compile(r"(?<=\d)\s*[×✕]\s*(?=\d)"), " by "),
    (re.compile(rf"(?<![\w.,])((?:{_NUM})(?:\.\d+)?)\s*({_UNIT_EN})(?!\w)"), _singular),
    (re.compile(r"(?<![\w.,])(1[1-9]\d\d|20\d\d)(?![\w]|[.,]\d)(?!\s+(?:people|times|years|days|hours|minutes|miles|meters|kilometers|kilograms|grams|dollars|copies|words|steps|users|students|books|points|calories))"), lambda m: _pairs(int(m[1]))),
    (re.compile(rf"(?:{_NUM})(?:\.\d+)*"), lambda m: _number_en(m[0])),
    (re.compile(r"\s&\s"), " and "),
]


def _english(text: str) -> str:
    text = text.replace("％", "%")
    if not re.search(r"\d|\b(?:Dr|Mr|Mrs|Ms|Prof|vs|approx|etc|e\.g|i\.e)\.|&", text):
        return text
    for pattern, replacement in _EN:
        text = pattern.sub(replacement, text)
    return re.sub(r" {2,}", " ", text)


def spoken(text: str, language: str) -> str:
    return (_japanese if language == "ja" else _english)(text)
