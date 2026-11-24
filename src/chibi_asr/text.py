"""The two forms the model writes, and how they are made from a transcript.

- Reading (kana CTC): the transcript read by Haqumei as chibi-yomi's spec v3 reading, without its pitch marks ' and
  phrase breaks /. Katakana as pronounced (particles ワ, エ, ヲ; long vowels as spelled), `_` for a pause at punctuation,
  `？` for a final question mark.
- Display (display CTC and decoder): the transcript after `display_target`.

Error rates compare `eval_form` of both sides, so that 三十分 and 30分 count as the same.
"""
import json
import re
import unicodedata
from pathlib import Path

KANA_TOKENS = (["<blank>", "_"] + list("ァアィイゥウェエォオカガキギクグケゲコゴサザシジスズセゼソゾタダチヂッツヅテデトドナニヌネノ"
                                      "ハバパヒビピフブプヘベペホボポマミムメモャヤュユョヨラリルレロヮワヱヲンヴー") + ["？"])
PUNCT = "、。？！"
OPEN_CLOSE_DROP = re.compile(r"[（(][^（）()]*[）)]")
BRACKETS = set("［］[]「」『』〈〉《》【】〔〕｛｝{}＜＞<>“”\"‘’'")
PUNCT_MAP = {",": "、", "、": "、", "，": "、", ".": "。", "。": "。", "．": "。", "?": "？", "？": "？", "!": "！", "！": "！"}


def display_target(text):
    """Transcript -> display form: NFKC; only 、。？！ kept as punctuation; digit-separating commas dropped and decimal
    points kept; % kept; brackets dropped with their content kept, except （） and () which go with their content
    (speaker names, notes); one space kept only between two Latin words; other symbols dropped."""
    text = unicodedata.normalize("NFKC", text)
    text = OPEN_CLOSE_DROP.sub("", text)
    out = []
    for i, c in enumerate(text):
        prev = text[i - 1] if i else ""
        nxt = text[i + 1] if i + 1 < len(text) else ""
        if c in ",." and prev.isdigit() and nxt.isdigit():
            if c == ".":
                out.append(".")
            continue
        if c in PUNCT_MAP:
            p = PUNCT_MAP[c]
            if out and out[-1] in PUNCT:
                if p in "。？！" or out[-1] == "、":
                    out[-1] = p
                continue
            if out:
                out.append(p)
            continue
        if c == "%":
            out.append("%")
            continue
        if c.isspace():
            if out and out[-1].isascii() and out[-1].isalpha() and nxt.isascii() and nxt.isalpha():
                out.append(" ")
            continue
        if c in BRACKETS or unicodedata.category(c)[0] not in "LN":
            continue
        out.append(c)
    return "".join(out).strip()


DIGITS = "〇一二三四五六七八九"


def _small(n):
    s = ""
    for unit, value in (("千", 1000), ("百", 100), ("十", 10)):
        d, n = divmod(n, value)
        if d:
            s += ("" if d == 1 else DIGITS[d]) + unit
    return s + (DIGITS[n] if n else "")


def kanji_number(digits):
    """"3500" -> 三千五百, "1.5" -> 一点五."""
    whole, _, frac = digits.partition(".")
    n = int(whole) if whole else 0
    if n == 0:
        s = "零"
    else:
        s, groups = "", []
        while n:
            n, g = divmod(n, 10000)
            groups.append(g)
        for g, unit in reversed(list(zip(groups, ["", "万", "億", "兆", "京", "垓"]))):
            if g:
                s += _small(g) + unit
    if frac:
        s += "点" + "".join(DIGITS[int(d)] for d in frac)
    return s


def eval_form(text):
    """Display form without punctuation and spaces, Latin in lower case, numbers as kanji numerals, % as パーセント."""
    text = display_target(text).lower().replace("%", "パーセント")
    text = re.sub(r"\d+(?:\.\d+)?", lambda m: kanji_number(m.group()), text)
    return "".join(c for c in text if unicodedata.category(c)[0] in "LN")


def kana_only(s):
    return s.replace("_", "").replace("？", "")


def load_vocab(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))["tokens"]


# ---------- readings with Haqumei ----------

PAUSE_READS = {"、", "？", "?", "！", "!"}
SMALL = set("ァィゥェォャュョヮ")
# Kana the mora splitter accepts; the consonants only need to be told apart from vowels.
ONE = set("アイウエオカガキギクグケゲコゴサザシジスズセゼソゾタダチヂッツヅテデトドナニヌネノハバパヒビピフブプヘベペホボポ"
          "マミムメモヤユヨラリルレロワヰヱヲンヴヷヸヹヺァィゥェォャュョヮ")
VOWEL = {**{c: "a" for c in "アカガサザタダナハバパマヤラワァャヮヷ"}, **{c: "i" for c in "イキギシジチヂニヒビピミリヰィヸ"},
         **{c: "u" for c in "ウクグスズツヅヌフブプムユルヴゥュ"}, **{c: "e" for c in "エケゲセゼテデネヘベペメレヱェヹ"},
         **{c: "o" for c in "オコゴソゾトドノホボポモヨロヲォョヺ"}}
TWO = {h + s for h in "キギシジチニヒビピミリヂ" for s in "ャュョェ"} | {
    "ファ", "フィ", "フェ", "フォ", "フュ", "フャ", "フョ", "ティ", "ディ", "トゥ", "ドゥ", "テュ", "デュ", "テャ", "テョ", "デャ",
    "デョ", "ウィ", "ウェ", "ウォ", "ヴァ", "ヴィ", "ヴェ", "ヴォ", "ツァ", "ツィ", "ツェ", "ツォ", "スィ", "ズィ", "イェ",
    "クァ", "クィ", "クェ", "クォ", "クヮ", "グァ", "グィ", "グェ", "グォ", "グヮ"}


def mora_starts(kana):
    """Index in `kana` where each mora begins. ValueError for a character that is not kana, or ー that follows
    neither a vowel nor ン."""
    starts, last, after_n, i = [], None, False, 0
    while i < len(kana):
        starts.append(i)
        pair = kana[i:i + 2]
        if len(pair) == 2 and pair[1] in SMALL and pair in TWO:
            last, after_n = VOWEL[pair[1]], False
            i += 2
            continue
        c = kana[i]
        if c == "ー":
            if not after_n and last is None:
                raise ValueError("ー with no vowel before it")
        elif c in ONE:
            last, after_n = VOWEL.get(c, last), c == "ン"
        else:
            raise ValueError(f"not a kana: {c}")
        i += 1
    return starts


def haqumei_engine():
    import haqumei
    return haqumei.Haqumei(predict_nani=True, predict_kana_english=True, revert_long_vowels=True,
                           revert_yotsugana=True, normalize_iu=haqumei.IuPronunciation.Iu)


def reading_of(h, text):
    """Sentence -> chibi-yomi's spec v3 reading (phrases split by / or _, each with ' after its accent nucleus, or at
    its end when flat or odaka), or None when Haqumei cannot read it."""
    phrases, separators = [], []
    pending_pause = False
    for f in h.run_frontend(text):
        reading = f.pron.replace("’", "").replace("'", "")
        if f.read in PAUSE_READS or f.pron in PAUSE_READS:
            pending_pause = True
            continue
        if not reading or f.mora_size == 0:
            continue
        if phrases and f.chain_flag == 1 and not pending_pause:
            phrases[-1][0] += reading
        else:
            if phrases:
                separators.append("_" if pending_pause else "/")
            phrases.append([reading, f.acc])
        pending_pause = False
    if not phrases:
        return None
    out = []
    for k, (reading, acc) in enumerate(phrases):
        try:
            starts = mora_starts(reading)
        except ValueError:
            return None
        out.append(reading[:starts[acc]] + "'" + reading[starts[acc]:] if 0 < acc < len(starts) else reading + "'")
        if k < len(separators):
            out.append(separators[k])
    return "".join(out)


def kana_target(reading, text):
    """Spec v3 reading of `text` -> the kana CTC target."""
    out = reading.replace("'", "").replace("/", "")
    if unicodedata.normalize("NFKC", text).rstrip().endswith("?"):
        out += "？"
    return out


class Labeler:
    """Transcript -> kana CTC target, or None when Haqumei cannot read it."""

    def __init__(self):
        self.h = haqumei_engine()

    def __call__(self, text):
        text = unicodedata.normalize("NFKC", text)
        try:
            r = reading_of(self.h, text)
        except Exception:  # Haqumei raises on some inputs (odd symbols); such transcripts are left out.
            return None
        return kana_target(r, text) if r else None
