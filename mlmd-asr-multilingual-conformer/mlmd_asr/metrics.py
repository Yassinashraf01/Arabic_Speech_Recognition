"""WER, CER, multi-reference WER, Code-Mixing Index and word alignments."""
from .text import script


def edit_distance(ref, hyp) -> int:
    prev = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        cur = [i]
        for j, h in enumerate(hyp, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (r != h)))
        prev = cur
    return prev[-1]


def align(ref, hyp):
    """Return [(op, ref_word, hyp_word)], op in {'ok', 'sub', 'del', 'ins'}."""
    n, m = len(ref), len(hyp)
    d = [[i + j if i * j == 0 else 0 for j in range(m + 1)] for i in range(n + 1)]
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d[i][j] = min(d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]))
    ops, i, j = [], n, m
    while i or j:
        if i and j and d[i][j] == d[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]):
            ops.append(("ok" if ref[i - 1] == hyp[j - 1] else "sub", ref[i - 1], hyp[j - 1]))
            i, j = i - 1, j - 1
        elif i and d[i][j] == d[i - 1][j] + 1:
            ops.append(("del", ref[i - 1], ""))
            i -= 1
        else:
            ops.append(("ins", "", hyp[j - 1]))
            j -= 1
    return ops[::-1]


def error_rate(refs, hyps, unit="word") -> float:
    """Corpus-level error rate in percent."""
    split = str.split if unit == "word" else list
    errors = total = 0
    for r, h in zip(refs, hyps):
        r, h = split(r), split(h)
        errors += edit_distance(r, h)
        total += len(r)
    return 100.0 * errors / max(total, 1)


def wer(refs, hyps):
    return error_rate(refs, hyps, "word")


def cer(refs, hyps):
    return error_rate(refs, hyps, "char")


def multi_ref_wer(ref_lists, hyps):
    """Return (average WER over annotators, WER against the closest annotator per utterance)."""
    errors = total = best_e = best_n = 0
    for refs, hyp in zip(ref_lists, hyps):
        scored = [(edit_distance(r.split(), hyp.split()), len(r.split())) for r in refs if r]
        if not scored:
            continue
        errors += sum(e for e, _ in scored)
        total += sum(n for _, n in scored)
        e, n = min(scored, key=lambda x: x[0] / x[1])
        best_e, best_n = best_e + e, best_n + n
    return 100.0 * errors / max(total, 1), 100.0 * best_e / max(best_n, 1)


def cmi(text: str) -> float:
    """Utterance Code-Mixing Index: 100 * (1 - dominant-language words / language words)."""
    tags = [script(w) for w in text.split()]
    tags = [t for t in tags if t in ("latin", "arabic")]
    return 100.0 * (1 - max(tags.count("latin"), tags.count("arabic")) / len(tags)) if tags else 0.0
