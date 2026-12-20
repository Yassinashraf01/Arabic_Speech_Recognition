"""Tests for everything that does not need PyTorch: pytest -q"""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from mlmd_asr import beam, lm, metrics, text, translit  # noqa: E402


def test_normalize_follows_paper():
    assert text.normalize("أَهْلاً، وسهلاً!") == "أهلا وسهلا"
    assert text.normalize("نسبة ٢٥% @Home") == "نسبة 25% @home"
    assert text.normalize("Don't stop") == "dont stop"
    assert text.normalize("L'économie d’accord") == "l économie d accord"
    assert text.normalize("ال (uncertainty) ل#") == "ال uncertainty ل"


def test_charspaces():
    fr = "élève déjà 25"
    d = text.to_charspace(fr, "fr", "distinct")
    assert d != fr and text.from_charspace(d) == fr
    assert text.to_charspace("hello", "en", "distinct") == "hello"
    assert text.to_charspace("élève أهلا آه", "fr", "forced") == "eleve أهلا آه"


def test_metrics():
    assert metrics.edit_distance("a b c".split(), "a x c d".split()) == 2
    assert metrics.wer(["a b c d"], ["a b x d"]) == 25.0
    ops = [o for o, _, _ in metrics.align("a b c".split(), "a c d".split())]
    assert sum(o != "ok" for o in ops) == metrics.edit_distance("a b c".split(), "a c d".split())
    av, best = metrics.multi_ref_wer([["a b", "a c"]], ["a c"])
    assert av == 25.0 and best == 0.0
    assert metrics.cmi("انا عايز coffee") == 100 * (1 - 2 / 3) and metrics.cmi("hello") == 0


def test_align_random():
    rng = np.random.default_rng(0)
    for _ in range(200):
        a, b = (list(map(str, rng.integers(0, 4, rng.integers(0, 8)))) for _ in range(2))
        ops = metrics.align(a, b)
        assert sum(o != "ok" for o, _, _ in ops) == metrics.edit_distance(a, b)
        assert [r for _, r, _ in ops if r] == a and [h for _, _, h in ops if h] == b


def test_transliterated_wer():
    glm = translit.build_glm([("انا [Senior director]", "انا [سينيور ديريكتور]"), ("[ok so] لا", "[اوكي] لا")])
    assert glm == {"senior": "سينيور", "director": "ديريكتور"}
    t = translit.Transliterator(glm)
    assert metrics.wer(["هو senior هنا"], ["هو سينيور هنا"]) > 0
    assert metrics.wer([t("هو senior هنا")], [t("هو سينيور هنا")]) == 0
    assert text.script(t("بردcold")) == "mixed"


def test_lm_is_a_distribution():
    model = lm.NGramLM(3, 10).fit([[4, 5, 6], [4, 5, 7], [4, 5, 6]] * 2)
    for hist in ([2], [2, 4], [2, 4, 5], [2, 9, 9]):
        assert abs(sum(math.exp(model.logp(hist, t)) for t in range(10)) - 1) < 1e-9
    assert model.logp([2, 4, 5], 6) > model.logp([2, 4, 5], 7)


def brute_force(logp):
    """Sum over all CTC paths."""
    import itertools
    t, v = logp.shape
    scores = {}
    for path in itertools.product(range(v), repeat=t):
        out = tuple(k for i, k in enumerate(path) if k and (i == 0 or path[i - 1] != k))
        scores[out] = np.logaddexp(scores.get(out, -np.inf), sum(logp[i, k] for i, k in enumerate(path)))
    return scores


def test_prefix_beam_matches_brute_force():
    rng = np.random.default_rng(1)
    for _ in range(20):
        x = rng.normal(size=(5, 4)) * 1.5
        logp = x - np.log(np.exp(x).sum(1, keepdims=True))
        truth = brute_force(logp)
        hyps = beam.ctc_prefix_beam(logp, beam=1000, lm_weight=0, length_bonus=0, topk=4, prune=-99)
        best = max(truth, key=truth.get)
        assert tuple(hyps[0][0]) == best
        for ids, score, _ in hyps:
            assert abs(score - truth[tuple(ids)]) < 1e-6


def test_greedy():
    logp = np.log(np.full((5, 5), 0.01) + np.eye(5)[[4, 4, 0, 4, 3]])
    assert beam.ctc_greedy(logp)[0] == [4, 4, 3]
