"""上流のLangSegmenterの代替。

上流は言語判定モデルを実行時にダウンロードするため使わない。言語は利用者が選ぶので、
日本語文に混ざった英単語（ラテン文字の並び）だけを英語として切り出せば足りる。
"""
from __future__ import annotations

import re

_LATIN = re.compile(r"[A-Za-zＡ-Ｚａ-ｚ][A-Za-zＡ-Ｚａ-ｚ0-9'’&.\- ]*(?<=[A-Za-zＡ-Ｚａ-ｚ0-9])")


class LangSegmenter:
    @staticmethod
    def getTexts(text: str, default_lang: str = "ja") -> list[dict]:
        parts, position = [], 0
        for match in _LATIN.finditer(text):
            if match.start() > position:
                parts.append({"lang": "ja", "text": text[position : match.start()]})
            parts.append({"lang": "en", "text": match.group()})
            position = match.end()
        if position < len(text):
            parts.append({"lang": "ja", "text": text[position:]})
        return parts
