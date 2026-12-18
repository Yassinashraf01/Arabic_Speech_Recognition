"""WER / CER computation, with and without text normalization."""
import jiwer

from preprocessing.text import normalize_arabic, raw_text


def compute_wer_cer(refs, hyps, normalize: bool):
    """Return (WER %, CER %, n_used). Pairs whose reference is empty are skipped."""
    prep = normalize_arabic if normalize else raw_text
    pairs = [(prep(r), prep(h)) for r, h in zip(refs, hyps)]
    pairs = [(r, h) for r, h in pairs if r]
    if not pairs:
        return float("nan"), float("nan"), 0
    r, h = zip(*pairs)
    return 100 * jiwer.wer(list(r), list(h)), 100 * jiwer.cer(list(r), list(h)), len(pairs)
