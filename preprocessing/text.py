"""Arabic text normalization used before computing WER/CER.

Mirrors the kind of preprocessing the Casablanca paper reports: removing
diacritics and unifying hamza/madda forms. Punctuation is also removed so
that Whisper's punctuation does not count as word errors.
"""
import re

_DIACRITICS = re.compile(r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED]")
_PUNCT = re.compile(r"[\u060C\u061B\u061F\u066A-\u066D\u06D4!\"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~\u00AB\u00BB\u2018\u2019\u201C\u201D\u2026]")
_SPACES = re.compile(r"\s+")
_TAGS = re.compile(r"\[[^\]]*\]")  # non-speech annotations such as [Music], [noise]


def raw_text(text) -> str:
    """Minimal cleaning: drop [tags] and trim whitespace. Nothing else is changed."""
    return _SPACES.sub(" ", _TAGS.sub(" ", str(text))).strip()


def normalize_arabic(text) -> str:
    """Normalized text: no diacritics, tatweel, punctuation; unified hamza forms."""
    t = _TAGS.sub(" ", str(text))
    t = _DIACRITICS.sub("", t)
    t = t.replace("\u0640", "")                      # tatweel
    t = re.sub("[\u0622\u0623\u0625\u0671]", "\u0627", t)  # آ أ إ ٱ -> ا
    t = t.replace("\u0624", "\u0648")                # ؤ -> و
    t = t.replace("\u0626", "\u064A")                # ئ -> ي
    t = t.replace("\u0621", "")                      # standalone hamza
    t = _PUNCT.sub(" ", t)
    t = t.lower()
    return _SPACES.sub(" ", t).strip()
