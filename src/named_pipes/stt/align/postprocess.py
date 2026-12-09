"""© 2025–2026, Stefan Webb. Some Rights Reserved.

Except where otherwise noted, this work is licensed under a
Creative Commons Attribution-ShareAlike 4.0 International License
https://creativecommons.org/licenses/by-sa/4.0/deed.en
"""

"""Model-free clean-up shared by the forced aligners.

Three jobs, each usable on its own (see ``Open-weight forced aligners for
Apple Silicon (Metal CPU) streaming and batch.md``, "Gotchas"):

- **Text normalisation** (:func:`normalize_word`): numbers spelled out, symbols
  read out, punctuation stripped, optional romanisation (uroman) for MMS. It
  works one input word at a time, so every normalised piece keeps the index
  of the word it came from and timings map straight back to the input text.
- **Outlier repair** (:func:`repair_timings`): non-monotonic words, words
  with implausible durations and words the aligner itself flagged are
  re-placed between their good neighbours. Qwen3-ForcedAligner's documented
  failure mode is a rare word placed a second or more away from where it was
  said.
- **Offset calibration** (:func:`apply_offset`): a signed shift per boundary,
  since every aligner has a systematic bias.

Nothing here imports a model runtime; ``num2words`` and ``uroman`` are used
when installed and fall back to built-in English / accent stripping.
"""


import re
import unicodedata
from bisect import bisect_right
from collections.abc import Iterable, Sequence

import numpy as np

from named_pipes.stt.pipeline.base import SAMPLE_RATE, WordTiming

# ---------------------------------------------------------------------------
# Language codes
# ---------------------------------------------------------------------------

#: name / ISO 639-3 → ISO 639-1, for the languages the aligners care about.
_ISO1 = {
    "english": "en", "eng": "en", "chinese": "zh", "zho": "zh", "cmn": "zh",
    "cantonese": "yue", "french": "fr", "fra": "fr", "fre": "fr", "german": "de",
    "deu": "de", "ger": "de", "italian": "it", "ita": "it", "japanese": "ja",
    "jpn": "ja", "korean": "ko", "kor": "ko", "portuguese": "pt", "por": "pt",
    "russian": "ru", "rus": "ru", "spanish": "es", "spa": "es", "dutch": "nl",
    "nld": "nl", "polish": "pl", "pol": "pl", "ukrainian": "uk", "ukr": "uk",
    "arabic": "ar", "ara": "ar", "hindi": "hi", "hin": "hi", "turkish": "tr",
    "tur": "tr",
}  # fmt: skip
_ISO3: dict[str, str] = {}
for _k, _v in _ISO1.items():  # first 3-letter code wins ("fra", not "fre")
    if len(_k) == 3:
        _ISO3.setdefault(_v, _k)


def iso639_1(language: str | None) -> str | None:
    """``"English"`` / ``"eng"`` / ``"en-GB"`` → ``"en"`` (unknown: as given)."""
    if not language:
        return None
    key = str(language).strip().lower().replace("_", "-").split("-")[0]
    return _ISO1.get(key, key)


def iso639_3(language: str | None) -> str | None:
    """``"English"`` / ``"en"`` → ``"eng"``, the code uroman expects."""
    code = iso639_1(language)
    if code is None:
        return None
    return code if len(code) == 3 else _ISO3.get(code)


# ---------------------------------------------------------------------------
# Numbers → words
# ---------------------------------------------------------------------------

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
_SCALES = ["", "thousand", "million", "billion", "trillion"]
_ORD = {
    "one": "first", "two": "second", "three": "third", "five": "fifth",
    "eight": "eighth", "nine": "ninth", "twelve": "twelfth",
}  # fmt: skip


def _en_below_1000(n: int) -> list[str]:
    out = []
    if n >= 100:
        out += [_ONES[n // 100], "hundred"]
        n %= 100
    if n >= 20:
        out.append(_TENS[n // 10])
        n %= 10
        if n:
            out.append(_ONES[n])
    elif n or not out:
        out.append(_ONES[n])
    return out


def _en_cardinal(n: int) -> list[str]:
    if n == 0:
        return ["zero"]
    parts: list[str] = []
    for i, scale in enumerate(_SCALES):
        n, chunk = divmod(n, 1000)
        if chunk:
            parts = [*_en_below_1000(chunk), *([scale] if scale else []), *parts]
        if not n:
            break
    if n:  # beyond trillions: read digit by digit
        return [_ONES[int(d)] for d in str(n)] + parts
    return parts


def _en_number(digits: str, frac: str | None, ordinal: bool) -> list[str]:
    n = int(digits)
    if frac is None and not ordinal and len(digits) == 4 and 1100 <= n <= 1999:
        hi, lo = divmod(n, 100)  # years: "nineteen ninety nine"
        tail = (
            ["hundred"]
            if lo == 0
            else (["oh"] if lo < 10 else []) + (_en_below_1000(lo) if lo else [])
        )
        return _en_below_1000(hi) + tail
    words = _en_cardinal(n)
    if ordinal:
        last = words[-1]
        if last in _ORD:
            words[-1] = _ORD[last]
        elif last.endswith("y"):
            words[-1] = last[:-1] + "ieth"
        else:
            words[-1] = last + "th"
    if frac:
        words += ["point", *(_ONES[int(d)] for d in frac)]
    return words


def number_to_words(token: str, language: str | None = "en") -> str | None:
    """Spell out one number (``"25"``, ``"3.5"``, ``"2nd"``, ``"1,000"``).

    Uses ``num2words`` when installed (many languages), else built-in English.
    Returns ``None`` when the token is not a number or the language is
    unsupported.
    """
    m = re.fullmatch(r"(\d[\d,]*)(?:\.(\d+))?(st|nd|rd|th)?", token.lower())
    if not m:
        return None
    digits, frac, suffix = m.group(1).replace(",", ""), m.group(2), m.group(3)
    lang = iso639_1(language) or "en"
    try:
        from num2words import num2words

        if suffix:
            return num2words(int(digits), lang=lang, to="ordinal")
        if frac:
            return num2words(float(f"{digits}.{frac}"), lang=lang)
        if len(digits) == 4 and 1100 <= int(digits) <= 1999:
            return num2words(int(digits), lang=lang, to="year")
        return num2words(int(digits), lang=lang)
    except ImportError:
        pass
    except (NotImplementedError, OverflowError, ValueError):
        return None
    if lang != "en":
        return None
    return " ".join(_en_number(digits, frac, bool(suffix)))


# ---------------------------------------------------------------------------
# Word normalisation
# ---------------------------------------------------------------------------

_SYMBOLS_EN = {
    "%": " percent ",
    "&": " and ",
    "+": " plus ",
    "@": " at ",
    "=": " equals ",
}
_CURRENCY_EN = {"$": "dollars", "£": "pounds", "€": "euros", "¥": "yen"}
_NUM = re.compile(r"\d[\d,]*(?:\.\d+)?(?:st|nd|rd|th)?", re.IGNORECASE)


def romanize(text: str, language: str | None = None) -> str:
    """Latin-script transliteration: uroman if installed, else accent stripping."""
    try:
        import uroman

        r = _UROMAN.get("r")
        if r is None:
            r = _UROMAN["r"] = uroman.Uroman()
        return r.romanize_string(text, lcode=iso639_3(language))
    except ImportError:
        decomposed = unicodedata.normalize("NFKD", text)
        return "".join(c for c in decomposed if not unicodedata.combining(c))


_UROMAN: dict = {}


def normalize_word(
    word: str,
    *,
    language: str | None = "en",
    numbers: bool = True,
    romanize_text: bool = False,
    lowercase: bool = True,
) -> list[str]:
    """Normalise one input word into the spoken pieces an aligner should see.

    ``"25%"`` → ``["twenty", "five", "percent"]``; ``"Hello,"`` →
    ``["hello"]``; ``"—"`` → ``[]``. Pieces contain only letters and
    apostrophes (after optional romanisation); digits that cannot be spelled
    out are dropped. Hyphenated words split into pieces.
    """
    lang = iso639_1(language) or "en"
    text = unicodedata.normalize("NFKC", word)
    if numbers:
        if lang == "en":
            cur = next((c for c in text if c in _CURRENCY_EN), None)
            for sym, rep in _SYMBOLS_EN.items():
                text = text.replace(sym, rep)
            if cur and _NUM.search(text):
                text = text.replace(cur, " ") + " " + _CURRENCY_EN[cur]

        def spell(m: re.Match) -> str:
            spoken = number_to_words(m.group(0), lang)
            return f" {spoken} " if spoken else " "

        text = _NUM.sub(spell, text)
    if romanize_text:
        text = romanize(text, language)
    if lowercase:
        text = text.lower()
    text = text.replace("’", "'").replace("‘", "'")
    pieces = []
    for raw in re.split(r"[\s\-‐‑–—/]+", text):
        kept = "".join(c for c in raw if c == "'" or unicodedata.category(c)[0] == "L")
        kept = kept.strip("'")
        if kept:
            pieces.append(kept)
    return pieces


def normalize_text(text: str, **options) -> list[list[str]]:
    """:func:`normalize_word` for every whitespace-separated word of ``text``."""
    return [normalize_word(w, **options) for w in text.split()]


# ---------------------------------------------------------------------------
# Mapping aligner units back to input words
# ---------------------------------------------------------------------------


def assign_units(words: Sequence[str], units: Sequence[str]) -> list[int]:
    """Owner word index for each aligner unit, by walking the characters.

    ``units`` are the pieces an aligner produced, in order, each a substring
    (case-insensitive) of the concatenated ``words`` — e.g. Qwen3's cleaned
    tokens, where punctuation is dropped and CJK characters split out. Units
    that cannot be found inherit the owner of the current position.
    """
    joined = "".join(words).lower()
    owner = [i for i, w in enumerate(words) for _ in w]
    out, pos = [], 0
    for u in units:
        u = u.lower()
        j = joined.find(u, pos) if u else -1
        if j < 0 and u:
            j = joined.find(u[0], pos)
        if j < 0:
            out.append(owner[min(pos, len(owner) - 1)] if owner else 0)
            continue
        out.append(owner[j])
        pos = j + max(1, len(u))
    return out


def merge_units(
    words: Sequence[str],
    owners: Sequence[int],
    spans: Sequence[tuple[float, float]],
) -> tuple[list[WordTiming], list[int]]:
    """One ``WordTiming`` per input word from per-unit spans.

    A word's span runs from its first unit's start to its last unit's end.
    Words without any unit (punctuation-only, unspellable) get a zero-length
    span at the previous word's end and are returned in the second list.
    """
    lo: list[float | None] = [None] * len(words)
    hi: list[float | None] = [None] * len(words)
    for k, (s, e) in zip(owners, spans, strict=True):
        if 0 <= k < len(words):
            lo[k] = s if lo[k] is None else min(lo[k], s)
            hi[k] = e if hi[k] is None else max(hi[k], e)
    out, missing = [], []
    for i, w in enumerate(words):
        if lo[i] is None:
            missing.append(i)
            t = out[-1].end if out else next((x for x in lo if x is not None), 0.0)
            out.append(WordTiming(w, float(t), float(t)))
        else:
            out.append(WordTiming(w, float(lo[i]), float(hi[i])))
    return out, missing


# ---------------------------------------------------------------------------
# Outlier repair
# ---------------------------------------------------------------------------


def spoken_len(word: str) -> int:
    """Letters in the spoken form of ``word`` (``"9:30"`` → ``ninethirty``)."""
    n = sum(len(p) for p in normalize_word(word))
    return max(1, n or sum(1 for c in word if c.isalnum()))


def is_spoken(word: str) -> bool:
    """False for tokens nobody says (``"—"``, ``"..."``); ``"&"`` is spoken."""
    return bool(normalize_word(word)) or any(c.isalnum() for c in word)


def _non_decreasing_subset(values: Sequence[float], tol: float) -> set[int]:
    """Indices of a longest non-decreasing subsequence of ``values``.

    Values left out but within ``tol`` of the kept values on either side are
    let back in (jitter is not an outlier). O(n log n).
    """
    n = len(values)
    if n == 0:
        return set()
    tails_val: list[float] = []
    tails_idx: list[int] = []
    prev = [-1] * n
    for j, v in enumerate(values):
        k = bisect_right(tails_val, v)
        prev[j] = tails_idx[k - 1] if k else -1
        if k == len(tails_val):
            tails_val.append(v)
            tails_idx.append(j)
        else:
            tails_val[k], tails_idx[k] = v, j
    keep = set()
    j = tails_idx[-1]
    while j >= 0:
        keep.add(j)
        j = prev[j]
    kept = sorted(keep)
    for j in range(n):
        if j in keep:
            continue
        k = bisect_right(kept, j)
        lo = values[kept[k - 1]] if k else -np.inf
        hi = values[kept[k]] if k < len(kept) else np.inf
        if lo - tol <= values[j] <= hi + tol:
            keep.add(j)
    return keep


def max_word_duration(
    word: str, *, base_s: float = 0.4, per_char_s: float = 0.12
) -> float:
    """Longest plausible duration for ``word`` (allows some lengthening)."""
    return min(3.0, base_s + per_char_s * spoken_len(word))


#: Prior speaking rate in seconds per spoken letter (~13 letters/s).
PRIOR_RATE_S = 0.075


def speech_mask(audio: np.ndarray, hop: int = 160, margin_db: float = 2.5):
    """Frame-wise (``hop`` samples) energy-based speech mask, or ``None``.

    The noise floor is the 10th percentile of a smoothed RMS envelope; frames
    ``margin_db`` above it count as speech. Returns ``None`` when the result
    is implausible (almost all or almost nothing is speech), so callers fall
    back to timing priors — e.g. under non-stationary noise.
    """
    n = len(audio) // hop
    if n < 10:
        return None
    frames = np.asarray(audio[: n * hop], np.float32).reshape(n, hop)
    env = np.sqrt(np.mean(frames**2, axis=1) + 1e-12)
    k = 5
    env = np.convolve(np.pad(env, k // 2, mode="edge"), np.ones(k) / k, "valid")
    floor = float(np.percentile(env, 10))
    thr = max(floor * 10 ** (margin_db / 20), float(env.max()) * 1e-3)
    mask = env > thr
    if not 0.1 <= mask.mean() <= 0.95:
        return None
    return mask


def _layout(
    lo: float,
    hi: float,
    lens: list[int],
    rate: float,
    mask: np.ndarray | None,
    hop_s: float,
) -> list[tuple[float, float]]:
    """Spans for consecutive words of spoken lengths ``lens`` inside ``[lo, hi]``.

    Words go onto the speech frames of the gap when a mask is given and the
    gap holds enough speech; otherwise each gets a slot proportional to its
    length and occupies the start of it, up to 1.5x its expected duration.
    """
    total = float(sum(lens))
    need = rate * total
    if mask is not None and hi > lo:
        a, b = max(0, int(lo / hop_s)), min(len(mask), int(np.ceil(hi / hop_s)))
        idx = np.flatnonzero(mask[a:b]) + a
        if len(idx) * hop_s >= 0.3 * need:
            out, c = [], 0.0
            for ln in lens:
                f0 = idx[min(len(idx) - 1, int(c / total * len(idx)))]
                c += ln
                f1 = idx[
                    min(len(idx) - 1, max(0, int(np.ceil(c / total * len(idx))) - 1))
                ]
                out.append((max(lo, f0 * hop_s), min(hi, (f1 + 1) * hop_s)))
            return out
    out, t = [], lo
    for ln in lens:
        slot = (hi - lo) * ln / total
        out.append((t, t + min(slot, 1.5 * rate * ln)))
        t += slot
    return out


def repair_timings(
    words: Sequence[WordTiming],
    *,
    duration: float | None = None,
    suspects: Iterable[int] = (),
    audio: np.ndarray | None = None,
    outlier_s: float = 1.0,
    min_word_s: float = 0.03,
    overlap_tol_s: float = 0.05,
) -> tuple[list[WordTiming], list[int]]:
    """Repair outlier words using their trustworthy neighbours.

    Three kinds of fault, each with its own fix:

    - **Misplaced**: flagged by the aligner (``suspects``), outside the
      longest run of non-decreasing start times, or starting more than
      ``outlier_s`` before the previous word ends. Each run of misplaced
      words is laid out again in the gap between the surrounding good words
      — onto the gap's speech frames when ``audio`` is given and its energy
      envelope is usable, else in proportion to spoken length.
    - **Collapsed** (end before start or shorter than ``min_word_s`` —
      Qwen3 under noise often predicts end = start while the start is
      right): the start is kept and the end extended to the expected
      duration (local speaking rate x spoken length), stopping at the next
      word.
    - **Dragged to the clip edge** (starts at 0 or ends at ``duration`` and
      is over 1.5x its expected duration): the edge boundary is moved in to
      the expected duration.
    - **Too long** (over :func:`max_word_duration`): the boundary that abuts
      a neighbour is treated as the dragged one and the word is cut back to
      the plausible maximum from the other side.

    Small overlaps are split at the midpoint and times are clamped to
    ``[0, duration]``. Punctuation-only tokens are not timed: they get a
    zero-length span at the previous word's end. Returns the repaired words
    (same count, order and spelling) and the indices that were changed.
    """
    spoken = [i for i, w in enumerate(words) if is_spoken(w.word)]
    pos = {i: k for k, i in enumerate(spoken)}
    sub, moved = _repair_spoken(
        [words[i] for i in spoken],
        duration=duration,
        suspects=[pos[i] for i in suspects if i in pos],
        audio=audio,
        outlier_s=outlier_s,
        min_word_s=min_word_s,
        overlap_tol_s=overlap_tol_s,
    )
    out: list[WordTiming] = []
    for i, w in enumerate(words):
        if i in pos:
            out.append(sub[pos[i]])
        else:
            t = out[-1].end if out else (sub[0].start if sub else 0.0)
            out.append(WordTiming(w.word, t, t))
    return out, [spoken[k] for k in moved]


#: Hop of the speech mask used to place re-laid-out words, in samples.
_MASK_HOP = 160
#: A word this close to either end of the audio may have been dragged there.
_EDGE_S = 0.04


def _mark_misplaced(
    words: Sequence[WordTiming],
    s: np.ndarray,
    e: np.ndarray,
    suspects: Iterable[int],
    outlier_s: float,
    overlap_tol_s: float,
) -> np.ndarray:
    """Which words stand in the wrong place: a boolean mask over *words*.

    A word is misplaced if the aligner itself flagged it (*suspects*), if it
    breaks the order of the rest, or if it starts well before the word ahead
    of it ends; of such a pair the one stretched further beyond its plausible
    length takes the blame.
    """
    n = len(words)
    bad = np.zeros(n, bool)
    for i in suspects:
        if 0 <= i < n:
            bad[i] = True
    idx = [i for i in range(n) if not bad[i]]
    keep = _non_decreasing_subset([s[i] for i in idx], overlap_tol_s)
    for k, i in enumerate(idx):
        if k not in keep:
            bad[i] = True
    last = -1
    for i in range(n):
        if bad[i]:
            continue
        if last >= 0 and s[i] < e[last] - outlier_s:
            # Blame the longer of the two, relative to its plausible length.
            r_last = (e[last] - s[last]) / max_word_duration(words[last].word)
            r_cur = (e[i] - s[i]) / max_word_duration(words[i].word)
            if r_last >= r_cur:
                bad[last] = True
            else:
                bad[i] = True
                continue
        last = i
    return bad


def _speaking_rate(
    words: Sequence[WordTiming],
    s: np.ndarray,
    e: np.ndarray,
    lens: Sequence[float],
    good: Sequence[int],
    min_word_s: float,
) -> float:
    """Seconds per spoken unit, from the well-placed words of plausible length.

    The prior is used when fewer than five words can be trusted.
    """
    rates = [
        (e[i] - s[i]) / lens[i]
        for i in good
        if min_word_s <= e[i] - s[i] <= max_word_duration(words[i].word)
    ]
    rate = float(np.median(rates)) if len(rates) >= 5 else PRIOR_RATE_S
    return float(np.clip(rate, 0.05, 0.12))


def _make_room(
    s: np.ndarray,
    e: np.ndarray,
    left: int | None,
    right: int | None,
    need: float,
    dur: float,
) -> tuple[float, float]:
    """The span ``(lo, hi)`` in which to lay out a run of misplaced words.

    That is the gap between the run's neighbours *left* and *right* (``None``
    at either end of the audio). When the gap is under half of what the run
    needs, the neighbours abut and the words must be hiding inside them: room
    is taken from both, in place, but never past their midpoints.
    """
    lo = e[left] if left is not None else 0.0
    hi = s[right] if right is not None else dur
    if hi - lo >= 0.5 * need:
        return lo, hi
    mid_lo = (s[left] + e[left]) / 2 if left is not None else 0.0
    mid_hi = (s[right] + e[right]) / 2 if right is not None else dur
    a = max(mid_lo, (lo + hi) / 2 - need / 2)
    b = min(mid_hi, a + need)
    a = max(mid_lo, min(a, b - need))
    if left is not None:
        e[left] = min(e[left], a)
    if right is not None:
        s[right] = max(s[right], b)
    return a, b


def _relayout_misplaced(
    s: np.ndarray,
    e: np.ndarray,
    bad: np.ndarray,
    lens: Sequence[float],
    rate: float,
    dur: float,
    mask: np.ndarray | None,
    changed: np.ndarray,
) -> None:
    """Give every run of misplaced words new times between its neighbours."""
    n = len(bad)
    hop_s = _MASK_HOP / SAMPLE_RATE
    i = 0
    while i < n:
        if not bad[i]:
            i += 1
            continue
        j = i
        while j < n and bad[j]:
            j += 1
        run = lens[i:j]
        lo, hi = _make_room(
            s,
            e,
            left=i - 1 if i > 0 else None,
            right=j if j < n else None,
            need=rate * sum(run),
            dur=dur,
        )
        for k, (a, b) in zip(
            range(i, j), _layout(lo, hi, run, rate, mask, hop_s), strict=True
        ):
            s[k], e[k] = a, b
        changed[i:j] = True
        i = j


def _fix_durations(
    words: Sequence[WordTiming],
    s: np.ndarray,
    e: np.ndarray,
    good: Sequence[int],
    collapsed: np.ndarray,
    lens: Sequence[float],
    rate: float,
    dur: float,
    min_word_s: float,
    overlap_tol_s: float,
    changed: np.ndarray,
) -> None:
    """Fix well-placed words of the wrong length: collapsed, dragged to an
    edge of the audio, or longer than the word could be spoken."""
    n = len(words)
    for i in good:
        d = e[i] - s[i]
        expect = rate * lens[i]
        longest = max_word_duration(words[i].word)
        nxt = s[i + 1] if i + 1 < n else dur
        prv = e[i - 1] if i > 0 else 0.0
        at_start, at_end = s[i] <= _EDGE_S, e[i] >= dur - _EDGE_S
        if collapsed[i] or d < min_word_s:
            e[i] = max(e[i], min(s[i] + expect, max(nxt, s[i] + min_word_s)))
        elif d > 1.5 * expect and at_start and not at_end:
            s[i] = e[i] - expect
        elif d > 1.5 * expect and at_end and not at_start:
            e[i] = s[i] + expect
        elif d > longest:
            if s[i] - prv <= overlap_tol_s < nxt - e[i]:
                s[i] = e[i] - longest  # touching the word before: keep the end
            else:
                e[i] = s[i] + longest
        else:
            continue
        changed[i] = True


def _tidy(s: np.ndarray, e: np.ndarray) -> None:
    """Make the times non-decreasing; split each overlap at its midpoint."""
    for i in range(1, len(s)):
        s[i] = max(s[i], s[i - 1])
        if s[i] < e[i - 1]:
            e[i - 1] = max(s[i - 1], (s[i] + e[i - 1]) / 2)
            s[i] = e[i - 1]
        e[i] = max(e[i], s[i])


def _repair_spoken(
    words: Sequence[WordTiming],
    *,
    duration: float | None,
    suspects: Iterable[int],
    audio: np.ndarray | None,
    outlier_s: float,
    min_word_s: float,
    overlap_tol_s: float,
) -> tuple[list[WordTiming], list[int]]:
    """Repair the timings of *words* (spoken words only).

    Returns the repaired words and the indices of those that were moved.
    """
    n = len(words)
    if n == 0:
        return [], []
    dur = duration if duration is not None else max(max(w.end for w in words), 0.0)
    s = np.clip([float(w.start) for w in words], 0.0, dur)
    e = np.clip([float(w.end) for w in words], 0.0, dur)
    lens = [spoken_len(w.word) for w in words]
    changed = np.zeros(n, bool)
    collapsed = e < s
    e = np.maximum(e, s)

    # 1. Misplaced words: find them, then lay each run out afresh.
    bad = _mark_misplaced(words, s, e, suspects, outlier_s, overlap_tol_s)
    good = [i for i in range(n) if not bad[i]]
    rate = _speaking_rate(words, s, e, lens, good, min_word_s)
    mask = speech_mask(audio, _MASK_HOP) if audio is not None else None
    _relayout_misplaced(s, e, bad, lens, rate, dur, mask, changed)

    # 2. Collapsed, edge-dragged and over-long words (the good ones).
    _fix_durations(
        words,
        s,
        e,
        good,
        collapsed,
        lens,
        rate,
        dur,
        min_word_s,
        overlap_tol_s,
        changed,
    )

    # 3. Tidy: non-decreasing, overlaps split at their midpoint.
    _tidy(s, e)
    s, e = np.clip(s, 0.0, dur), np.clip(e, 0.0, dur)
    out = [
        WordTiming(w.word, round(float(a), 4), round(float(b), 4))
        for w, a, b in zip(words, s, e, strict=True)
    ]
    return out, [int(i) for i in np.flatnonzero(changed)]


# ---------------------------------------------------------------------------
# Calibration
# ---------------------------------------------------------------------------


def apply_offset(
    words: Sequence[WordTiming],
    start_ms: float = 0.0,
    end_ms: float | None = None,
    duration: float | None = None,
) -> list[WordTiming]:
    """Shift starts by ``start_ms`` and ends by ``end_ms`` (default: same).

    Positive values move times later. Results stay within ``[0, duration]``,
    keep ``start <= end`` and never overlap the next word's start.
    Punctuation-only tokens stay zero-length, at the previous word's end.
    """
    end_ms = start_ms if end_ms is None else end_ms
    if not words or (start_ms == 0 and end_ms == 0):
        return list(words)
    hi = float("inf") if duration is None else duration
    ds, de = start_ms / 1000.0, end_ms / 1000.0
    s = [min(max(0.0, w.start + ds), hi) for w in words]
    e = [min(max(0.0, w.end + de), hi) for w in words]
    silent = [not is_spoken(w.word) for w in words]
    for i in range(len(words)):
        if silent[i]:
            s[i] = e[i] = e[i - 1] if i else s[i]
            continue
        nxt = next((s[k] for k in range(i + 1, len(words)) if not silent[k]), None)
        if nxt is not None:
            e[i] = min(e[i], max(nxt, s[i]))
        e[i] = max(e[i], s[i])
    return [
        WordTiming(w.word, round(a, 4), round(b, 4))
        for w, a, b in zip(words, s, e, strict=True)
    ]


def finish(
    words: Sequence[WordTiming],
    *,
    duration: float | None,
    suspects: Iterable[int] = (),
    audio: np.ndarray | None = None,
    repair: bool = True,
    offset_ms: float = 0.0,
    end_offset_ms: float | None = None,
) -> tuple[list[WordTiming], list[int]]:
    """Repair (optional) then calibrate; what each aligner's ``align`` ends with."""
    flagged: list[int] = []
    out = list(words)
    if repair:
        out, flagged = repair_timings(
            out, duration=duration, suspects=suspects, audio=audio
        )
    out = apply_offset(out, offset_ms, end_offset_ms, duration)
    return out, flagged
