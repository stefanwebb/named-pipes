"""
© 2025–2026, Stefan Webb. Some Rights Reserved.

Except where otherwise noted, this work is licensed under a
Creative Commons Attribution-ShareAlike 4.0 International License
https://creativecommons.org/licenses/by-sa/4.0/deed.en

Light text normalisation for speech, tuned for LLM output.

Always applied (any language):
    Markdown markup, code fences, bullets and headings are removed, links
    keep their text, bare URLs become their domain, emoji are dropped.

English only (``expand_numbers=True``):
    numbers, decimals, years, ordinals, percentages, currency and a few
    symbols are written out as words.

No dependencies. Models that normalise text themselves (Phonon) skip the
English expansion step.
"""

from __future__ import annotations

import re

_ONES = [
    "zero",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
    "eleven",
    "twelve",
    "thirteen",
    "fourteen",
    "fifteen",
    "sixteen",
    "seventeen",
    "eighteen",
    "nineteen",
]
_TENS = [
    "_",
    "_",
    "twenty",
    "thirty",
    "forty",
    "fifty",
    "sixty",
    "seventy",
    "eighty",
    "ninety",
]
_SCALES = (
    (10**12, "trillion"),
    (10**9, "billion"),
    (10**6, "million"),
    (1000, "thousand"),
)
_ORDINAL_FIX = {
    "one": "first",
    "two": "second",
    "three": "third",
    "five": "fifth",
    "eight": "eighth",
    "nine": "ninth",
    "twelve": "twelfth",
}
_CURRENCY = {"$": ("dollar", "cent"), "£": ("pound", "penny"), "€": ("euro", "cent")}
_SYMBOLS = {
    "&": " and ",
    "+": " plus ",
    "=": " equals ",
    "~": " about ",
    "→": " to ",
    "×": " times ",
    "°C": " degrees Celsius",
    "°F": " degrees Fahrenheit",
    "°": " degrees",
}

_CODE_FENCE = re.compile(r"```[^\n]*\n?|```")
_INLINE_CODE = re.compile(r"`([^`]*)`")
_MD_LINK = re.compile(r"!?\[([^\]]*)\]\([^)]*\)")
_URL = re.compile(r"\bhttps?://(?:www\.)?([^/\s)]+)[^\s)]*")
_BOLD_ITALIC = re.compile(r"(\*{1,3}|_{2,3})(?=\S)|(?<=\S)(\*{1,3}|_{2,3})")
_HEADING = re.compile(r"(?m)^\s{0,3}#{1,6}\s*")
_BULLET = re.compile(r"(?m)^\s*(?:[-*•]|\d+[.)])\s+")
_EMOJI = re.compile("[\U0001f300-\U0001faff\U00002600-\U000027bf\U0001f000-\U0001f2ff️‍]")
_SPACES = re.compile(r"[ \t]{2,}")

_MONEY = re.compile(r"([$£€])\s?(\d[\d,]*)(?:\.(\d{1,2}))?\b")
_PERCENT = re.compile(r"(\d[\d,]*(?:\.\d+)?)\s?%")
_ORDINAL = re.compile(r"\b(\d+)(st|nd|rd|th)\b")
_DECIMAL = re.compile(r"(?<![\w.])(\d[\d,]*)\.(\d+)(?![\w.])")
_INTEGER = re.compile(r"(?<![\w.,])(\d{1,3}(?:,\d{3})+|\d+)(?![\w.,]?\w)")

_ENGLISH = {"en", "en-us", "en-gb", "a", "b", "english", "auto"}


def is_english(lang: str | None) -> bool:
    return (
        lang is None
        or lang.strip().lower() in _ENGLISH
        or lang.lower().startswith("en-")
    )


def number_to_words(n: int) -> str:
    """Cardinal words for a non-negative integer (``1234`` → ``one thousand
    two hundred thirty-four``)."""
    if n < 0:
        return "minus " + number_to_words(-n)
    if n < 20:
        return _ONES[n]
    if n < 100:
        tens, ones = divmod(n, 10)
        return _TENS[tens] + (f"-{_ONES[ones]}" if ones else "")
    if n < 1000:
        hundreds, rest = divmod(n, 100)
        return f"{_ONES[hundreds]} hundred" + (
            f" {number_to_words(rest)}" if rest else ""
        )
    for value, name in _SCALES:
        if n >= value:
            major, rest = divmod(n, value)
            words = f"{number_to_words(major)} {name}"
            return words + (f" {number_to_words(rest)}" if rest else "")
    return str(n)


def year_to_words(n: int) -> str:
    if 2000 <= n <= 2009:
        return number_to_words(n)
    hi, lo = divmod(n, 100)
    if lo == 0:
        return f"{number_to_words(hi)} hundred"
    tail = f"oh {_ONES[lo]}" if lo < 10 else number_to_words(lo)
    return f"{number_to_words(hi)} {tail}"


def ordinal_to_words(n: int) -> str:
    words = number_to_words(n)
    head, sep, last = words.rpartition(" ")
    if "-" in last:
        h2, _, last = last.rpartition("-")
        head, sep = (f"{head} {h2}".strip(), "-")
    if last in _ORDINAL_FIX:
        last = _ORDINAL_FIX[last]
    elif last.endswith("y"):
        last = last[:-1] + "ieth"
    else:
        last += "th"
    return f"{head}{sep}{last}" if head else last


def _int(s: str) -> int:
    return int(s.replace(",", ""))


def _expand_numbers(text: str) -> str:
    def money(m):
        major_name, minor_name = _CURRENCY[m.group(1)]
        major = _int(m.group(2))
        out = f"{number_to_words(major)} {major_name}{'' if major == 1 else 's'}"
        if m.group(3):
            minor = int(m.group(3).ljust(2, "0"))
            if minor:
                plural = minor_name + ("" if minor == 1 else "s")
                if minor_name == "penny" and minor != 1:
                    plural = "pence"
                out += f" and {number_to_words(minor)} {plural}"
        return out

    def percent(m):
        return f"{_say_number(m.group(1))} percent"

    def ordinal(m):
        return ordinal_to_words(int(m.group(1)))

    def decimal(m):
        digits = " ".join(_ONES[int(d)] for d in m.group(2))
        return f"{number_to_words(_int(m.group(1)))} point {digits}"

    def integer(m):
        raw = m.group(1)
        if "," not in raw and len(raw) > 9:
            return " ".join(_ONES[int(d)] for d in raw)  # IDs, phone numbers
        n = _int(raw)
        if (
            "," not in raw
            and len(raw) == 4
            and (1100 <= n <= 1999 or 2000 <= n <= 2099)
        ):
            return year_to_words(n)
        return number_to_words(n)

    text = _MONEY.sub(money, text)
    text = _PERCENT.sub(percent, text)
    text = _ORDINAL.sub(ordinal, text)
    text = _DECIMAL.sub(decimal, text)
    text = _INTEGER.sub(integer, text)
    return text


def _say_number(s: str) -> str:
    if "." in s:
        whole, frac = s.split(".", 1)
        return f"{number_to_words(_int(whole))} point " + " ".join(
            _ONES[int(d)] for d in frac
        )
    return number_to_words(_int(s))


def strip_markup(text: str) -> str:
    text = _CODE_FENCE.sub(" ", text)
    text = _INLINE_CODE.sub(r"\1", text)
    text = _MD_LINK.sub(r"\1", text)
    text = _URL.sub(r"\1", text)
    text = _HEADING.sub("", text)
    text = _BULLET.sub("", text)
    text = _BOLD_ITALIC.sub("", text)
    text = _EMOJI.sub("", text)
    return text


def normalize_for_speech(text: str, *, expand_numbers: bool = True) -> str:
    text = strip_markup(text)
    if expand_numbers:
        text = _expand_numbers(text)
        for sym, words in _SYMBOLS.items():
            text = text.replace(sym, words)
    text = _SPACES.sub(" ", text)
    return text.strip()
