"""CTC greedy decoding and CTC prefix beam search with n-gram LM fusion (numpy/Python only)."""
import math

import numpy as np

NEG = -1e30
BLANK, BOS, EOS = 0, 2, 3


def _add(a, b):
    if a < b:
        a, b = b, a
    return a if b <= NEG else a + math.log1p(math.exp(b - a))


def ctc_greedy(logp):
    """Return (token ids, mean posterior of the emitted frames)."""
    best = logp.argmax(-1)
    ids, conf, prev = [], [], BLANK
    for t, k in enumerate(best):
        if k != BLANK and k != prev:
            ids.append(int(k))
            conf.append(math.exp(float(logp[t, k])))
        prev = k
    return ids, (sum(conf) / len(conf) if conf else 0.0)


def ctc_prefix_beam(logp, beam=10, lm=None, lm_weight=0.2, length_bonus=0.5, topk=12, prune=-7.0):
    """Return up to `beam` hypotheses as (token ids, CTC log prob, LM log prob), best first."""
    beams = {(): (0.0, NEG)}           # prefix -> (log p ending in blank, log p ending in a token)
    lm_score = {(): 0.0}

    def rank(item):
        prefix, (pb, pnb) = item
        return _add(pb, pnb) + lm_weight * lm_score[prefix] + length_bonus * len(prefix)

    for row in logp:
        if row[BLANK] > -5e-4:         # almost certain blank: no new token can start here
            p = float(row[BLANK])
            beams = {k: (_add(pb, pnb) + p, NEG) for k, (pb, pnb) in beams.items()}
            continue
        cand = np.argpartition(-row, min(topk, len(row) - 1))[:topk]
        cand = [(int(c), float(row[c])) for c in cand if c != BLANK and row[c] > prune]
        p_blank = float(row[BLANK])
        new = {}
        for prefix, (pb, pnb) in beams.items():
            total, last = _add(pb, pnb), prefix[-1] if prefix else -1
            b, nb = new.get(prefix, (NEG, NEG))
            b = _add(b, total + p_blank)
            if last >= 0 and pnb > NEG:
                nb = _add(nb, pnb + float(row[last]))       # repeated frame of the same token
            new[prefix] = (b, nb)
            for c, p in cand:
                score = (pb if c == last else total) + p    # a doubled token needs a blank between
                if score <= NEG:
                    continue
                ext = prefix + (c,)
                eb, enb = new.get(ext, (NEG, NEG))
                new[ext] = (eb, _add(enb, score))
                if ext not in lm_score:
                    lm_score[ext] = lm_score[prefix] + (lm.logp((BOS,) + prefix, c) if lm else 0.0)
        beams = dict(sorted(new.items(), key=rank, reverse=True)[:beam])
    out = []
    for prefix, (pb, pnb) in sorted(beams.items(), key=rank, reverse=True):
        end = lm.logp((BOS,) + prefix, EOS) if lm else 0.0
        out.append((list(prefix), _add(pb, pnb), lm_score[prefix] + end))
    return out
