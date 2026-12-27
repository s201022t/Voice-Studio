"""読み上げ前の文の手直し。辞書が日常の言い回しを読み違えるものだけを、かなに直す。"""
from __future__ import annotations

import re

_NUMBER = "[0-9０-９〇一二三四五六七八九十百]"
RULES = [
    # 一日中家で、午前中家に → 「中家」を一語と見て「ちゅうか」と読むのを防ぐ
    (re.compile(r"(?<=[日晩間前後]中)家(?=[でにへのをはもか])"), "いえ"),
    # 五分ほど → 「ごぶ」と読むのを防ぐ。五分五分、五分咲きなどはそのまま
    (re.compile(rf"(?<!{_NUMBER})(?:五|5|５)分(?=ほど|くらい|ぐらい|前|後|間|以内|以上|で|に|の|だけ|も|か)(?!の[一二三四五六七八九])"), "ごふん"),
]


def fix_reading(text: str, language: str) -> str:
    if language == "ja":
        for pattern, replacement in RULES:
            text = pattern.sub(replacement, text)
    return text
