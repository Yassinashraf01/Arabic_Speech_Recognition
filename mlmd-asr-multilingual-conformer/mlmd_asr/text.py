"""Transcript normalisation and the three character spaces of the paper (Sec. 4.1, 4.4)."""
import re
import unicodedata

_DIACRITICS = re.compile(r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED\u0640]")  # + tatweel
_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")
_VARIANTS = str.maketrans({"ٱ": "ا", "ک": "ك", "ی": "ي", "ۀ": "ه", "ہ": "ه", "’": "'", "‘": "'", "`": "'"})
_EN_APOSTROPHE = re.compile(r"(?<=[a-z])'(?=(?:t|s|re|ve|ll|d|m)\b)")
_KEEP = re.compile(r"[^\u0621-\u063A\u0641-\u064Aپچڤگa-z\u00E0-\u00F6\u00F8-\u00FFœ0-9%@ ]")
_LATIN = re.compile(r"[a-z\u00E0-\u00F6\u00F8-\u00FFœ]")
_ARABIC = re.compile(r"[\u0621-\u064Aپچڤگ]")


def normalize(text: str) -> str:
    """Remove punctuation except % and @, remove diacritics, map digits to 0-9, lowercase Latin."""
    text = unicodedata.normalize("NFKC", text or "").lower().translate(_DIGITS).translate(_VARIANTS)
    text = _DIACRITICS.sub("", text)
    text = _EN_APOSTROPHE.sub("", text)          # don't -> dont, but l'homme -> l homme
    return " ".join(_KEEP.sub(" ", text).split())


def ortho_normalize(text: str) -> str:
    """Collapse spelling variants that dialect writers use interchangeably (secondary metric).

    Alif forms -> bare alif, alif maqsura -> ya, ta marbuta -> ha, hamza carriers -> carrier.
    """
    text = re.sub("[أإآ]", "ا", text)
    return text.replace("ى", "ي").replace("ة", "ه").replace("ؤ", "و").replace("ئ", "ي")


def script(word: str) -> str:
    """Return 'latin', 'arabic', 'mixed' or 'other' for one word."""
    lat, ara = bool(_LATIN.search(word)), bool(_ARABIC.search(word))
    return "mixed" if lat and ara else "latin" if lat else "arabic" if ara else "other"


def strip_accents(text: str) -> str:
    """e-acute -> e for Latin letters only; Arabic letters such as alif-hamza stay intact."""
    out = []
    for ch in text.replace("œ", "oe").replace("æ", "ae"):
        out.append(unicodedata.normalize("NFD", ch)[0] if "\u00E0" <= ch <= "\u00FF" else ch)
    return "".join(out)


_PUA = 0xE000  # private-use block that holds the French copies of Latin letters


def to_charspace(text: str, lang: str, space: str) -> str:
    """Map normalised text into a character space: natural (N), distinct (D) or forced (F)."""
    if space == "natural":
        return text
    if space == "forced":
        return strip_accents(text)
    if space == "distinct":
        if lang != "fr":
            return text
        return "".join(chr(_PUA + ord(c)) if _LATIN.match(c) else c for c in text)
    raise ValueError(f"unknown character space: {space}")


def from_charspace(text: str) -> str:
    """Undo the 'distinct' mapping (the other two spaces need no inverse)."""
    return "".join(chr(ord(c) - _PUA) if _PUA <= ord(c) < _PUA + 0x200 else c for c in text)
