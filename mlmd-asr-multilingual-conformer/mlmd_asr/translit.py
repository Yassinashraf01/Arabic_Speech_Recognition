"""Global Mapping File (GLM): Latin word -> Arabic script, for transliterated WER (Sec. 4.5).

The paper used QCRI's in-house transliterator. Here the mapping is learnt from the human
transliterations in the Mixat *train* split, with simple letter rules for unseen words.
As in the paper, words that mix both scripts are left untouched.
"""
import collections
import json
import re

from .text import normalize, script, strip_accents

_RULES = [("tion", "شن"), ("sch", "ش"), ("ch", "تش"), ("sh", "ش"), ("th", "ث"), ("ph", "ف"), ("gh", "غ"),
          ("kh", "خ"), ("ck", "ك"), ("qu", "كو"), ("oo", "و"), ("ee", "ي"), ("ea", "ي"), ("ou", "او"),
          ("ai", "اي"), ("ay", "اي"), ("a", "ا"), ("b", "ب"), ("c", "ك"), ("d", "د"), ("e", "ي"),
          ("f", "ف"), ("g", "ج"), ("h", "ه"), ("i", "ي"), ("j", "ج"), ("k", "ك"), ("l", "ل"), ("m", "م"),
          ("n", "ن"), ("o", "و"), ("p", "ب"), ("q", "ك"), ("r", "ر"), ("s", "س"), ("t", "ت"), ("u", "و"),
          ("v", "ف"), ("w", "و"), ("x", "كس"), ("y", "ي"), ("z", "ز")]
_SPAN = re.compile(r"\[([^\]]*)\]")


def rule_transliterate(word: str) -> str:
    word = re.sub(r"([bcdfgklmnprstvz])\1", r"\1", strip_accents(word))
    if len(word) > 3 and word.endswith("e"):
        word = word[:-1]
    out, i = "", 0
    while i < len(word):
        for src, dst in _RULES:
            if word.startswith(src, i):
                out += dst
                i += len(src)
                break
        else:
            out += word[i]
            i += 1
    return out


def build_glm(pairs) -> dict:
    """pairs: (transcript with [English] spans, same text with the spans written in Arabic)."""
    counts = collections.defaultdict(collections.Counter)
    for original, arabic in pairs:
        a, b = _SPAN.findall(original or ""), _SPAN.findall(arabic or "")
        if len(a) != len(b):
            continue
        for sa, sb in zip(a, b):
            wa, wb = normalize(sa).split(), normalize(sb).split()
            if len(wa) == len(wb):
                for x, y in zip(wa, wb):
                    if script(x) == "latin" and script(y) == "arabic":
                        counts[x][y] += 1
    return {w: c.most_common(1)[0][0] for w, c in counts.items()}


class Transliterator:
    def __init__(self, glm: dict):
        self.glm = glm

    @classmethod
    def load(cls, path):
        with open(path, encoding="utf8") as f:
            return cls(json.load(f))

    def __call__(self, text: str) -> str:
        return " ".join((self.glm.get(w) or rule_transliterate(w)) if script(w) == "latin" else w
                        for w in text.split())
